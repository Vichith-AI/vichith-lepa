"""Layer compiler: evaluates layered materials with mesh masks and bakes 4K PBR maps + MaterialX."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from scipy.ndimage import zoom

from lepa.diagnostics import Diagnostic, make_response
from lepa.document import save_material_document, validate_material_spec
from lepa.io_utils import elapsed_ms, linear_to_srgb, read_image_float, srgb_to_linear, write_png_deterministic
from lepa.ledger import classify_map_role, load_ledger, sha256_file
from lepa.masks import bake_mesh_masks


def _value_noise_tile(size: int, scale: float, octaves: int, seed: int) -> np.ndarray:
    """Generate a deterministic periodic multi-octave value noise field in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    for oct_i in range(max(1, octaves)):
        freq = max(2, int(round(scale * (2**oct_i))))
        grid = rng.random((freq, freq), dtype=np.float32)
        gx = xx * freq
        gy = yy * freq
        x0 = np.floor(gx).astype(np.int32) % freq
        y0 = np.floor(gy).astype(np.int32) % freq
        x1 = (x0 + 1) % freq
        y1 = (y0 + 1) % freq
        tx = gx - np.floor(gx)
        ty = gy - np.floor(gy)
        sx = tx * tx * (3.0 - 2.0 * tx)
        sy = ty * ty * (3.0 - 2.0 * ty)
        c00 = grid[y0, x0]
        c10 = grid[y0, x1]
        c01 = grid[y1, x0]
        c11 = grid[y1, x1]
        val = (1 - sy) * ((1 - sx) * c00 + sx * c10) + sy * ((1 - sx) * c01 + sx * c11)
        acc += amp * val
        norm += amp
        amp *= 0.5
    return np.clip(acc / max(norm, 1e-6), 0.0, 1.0)


def _compute_bilinear_grid(sh: int, sw: int, uu: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute periodic bilinear indices and weights for texture dimensions (sh, sw)."""
    fx = np.mod(uu, 1.0) * sw
    fy = np.mod(vv, 1.0) * sh
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)
    x0 %= sw
    y0 %= sh
    x1 = (x0 + 1) % sw
    y1 = (y0 + 1) % sh
    return x0, y0, x1, y1, tx, ty


def _bilinear_gather(
    tex: np.ndarray,
    grid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    x0, y0, x1, y1, tx, ty = grid
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    if tex.ndim == 2:
        return (1.0 - ty) * ((1.0 - tx) * c00 + tx * c10) + ty * ((1.0 - tx) * c01 + tx * c11)
    tx3 = tx[..., None]
    ty3 = ty[..., None]
    return (1.0 - ty3) * ((1.0 - tx3) * c00 + tx3 * c10) + ty3 * ((1.0 - tx3) * c01 + tx3 * c11)


def _sample_maps_at_uv(
    src_maps: dict[str, np.ndarray],
    uu: np.ndarray,
    vv: np.ndarray,
) -> dict[str, np.ndarray]:
    """Sample all source maps at (uu, vv), sharing bilinear index computation across matching shapes."""
    grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    # Stack maps sharing the most common shape for a single vectorized gather
    shape_groups: dict[tuple[int, int], list[str]] = {}
    for k, tex in src_maps.items():
        shape_groups.setdefault(tex.shape[:2], []).append(k)

    out: dict[str, np.ndarray] = {}
    for shape, keys in shape_groups.items():
        if shape not in grids:
            grids[shape] = _compute_bilinear_grid(shape[0], shape[1], uu, vv)
        g = grids[shape]
        if len(keys) > 1:
            slices: list[tuple[str, int, int]] = []
            parts: list[np.ndarray] = []
            ch_off = 0
            for k in keys:
                arr = src_maps[k]
                if arr.ndim == 2:
                    parts.append(arr[:, :, None])
                    slices.append((k, ch_off, ch_off + 1))
                    ch_off += 1
                else:
                    parts.append(arr)
                    slices.append((k, ch_off, ch_off + arr.shape[2]))
                    ch_off += arr.shape[2]
            stacked = np.concatenate(parts, axis=2)
            sampled = _bilinear_gather(stacked, g)
            for k, s0, s1 in slices:
                out[k] = sampled[:, :, s0] if (s1 - s0) == 1 else sampled[:, :, s0:s1]
        else:
            k = keys[0]
            out[k] = _bilinear_gather(src_maps[k], g)
    return out


def _hash_cell(ix: np.ndarray, iy: np.ndarray, seed: int = 17) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic integer lattice hash returning offsets (ox, oy) in [0, 1) and angle in [0, 2pi)."""
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    ox = ((h & 0xFFFF) / 65536.0).astype(np.float32)
    oy = (((h >> 16) & 0xFFFF) / 65536.0).astype(np.float32)
    h2 = ((h * 2246822519) & 0xFFFFFFFF)
    ang = ((h2 & 0xFFFF) / 65536.0 * (2.0 * math.pi)).astype(np.float32)
    return ox, oy, ang


def _rotate_uv(u: np.ndarray, v: np.ndarray, angle_rad: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    return u * c - v * s, u * s + v * c


def _sample_layer_maps_chunk(
    src_maps: dict[str, np.ndarray],
    u_chunk: np.ndarray,
    v_chunk: np.ndarray,
    repeats: float,
    rot_rad: float,
    hex_tiling: bool,
) -> dict[str, np.ndarray]:
    """Sample all channels for a UV chunk with optional hex-tiling and normal vector rotation."""
    ur, vr = _rotate_uv(u_chunk * repeats, v_chunk * repeats, rot_rad)
    if not hex_tiling:
        out = _sample_maps_at_uv(src_maps, ur, vr)
        if "normal" in out and abs(rot_rad) > 1e-6:
            c, s = math.cos(-rot_rad), math.sin(-rot_rad)
            nrm = out["normal"]
            nx, ny, nz = nrm[..., 0], nrm[..., 1], nrm[..., 2]
            nrm_r = np.stack([nx * c - ny * s, nx * s + ny * c, nz], axis=-1)
            nlen = np.maximum(np.linalg.norm(nrm_r, axis=-1, keepdims=True), 1e-6)
            out["normal"] = nrm_r / nlen
        return out

    # Clean-room triangle-simplex hex-tiling blend (strict float32 for 4K speed)
    s3 = np.float32(math.sqrt(3.0))
    sx = ur * np.float32(2.0) / s3
    sy = vr - ur / s3
    ix = np.floor(sx).astype(np.int32)
    iy = np.floor(sy).astype(np.int32)
    fx = (sx - ix).astype(np.float32)
    fy = (sy - iy).astype(np.float32)

    upper = fx > fy
    v1x, v1y = ix, iy
    v2x = np.where(upper, ix + 1, ix)
    v2y = np.where(upper, iy, iy + 1)
    v3x, v3y = ix + 1, iy + 1

    w1 = np.where(upper, np.float32(1.0) - fx, np.float32(1.0) - fy)
    w2 = np.where(upper, fx - fy, fy - fx)
    w3 = np.where(upper, fy, fx)

    # Smooth contrast-preserving blend weights (w^4)
    pw1 = np.maximum(w1, np.float32(0.0)) ** 2
    pw1 = pw1 * pw1
    pw2 = np.maximum(w2, np.float32(0.0)) ** 2
    pw2 = pw2 * pw2
    pw3 = np.maximum(w3, np.float32(0.0)) ** 2
    pw3 = pw3 * pw3
    psum = np.maximum(pw1 + pw2 + pw3, np.float32(1e-6))
    pw1 /= psum
    pw2 /= psum
    pw3 /= psum

    vertices = ((v1x, v1y, pw1), (v2x, v2y, pw2), (v3x, v3y, pw3))
    accum: dict[str, np.ndarray] = {}
    for vx, vy, w in vertices:
        ox, oy, ang = _hash_cell(vx, vy)
        cu, cv = _rotate_uv(ur, vr, ang)
        cu = cu + ox
        cv = cv + oy
        w3d = w[..., None]
        sampled_v = _sample_maps_at_uv(src_maps, cu, cv)
        for k, s_val in sampled_v.items():
            if k == "normal":
                tot_ang = -(rot_rad + ang)
                ca, sa = np.cos(tot_ang), np.sin(tot_ang)
                nx, ny, nz = s_val[..., 0], s_val[..., 1], s_val[..., 2]
                s_val = np.stack([nx * ca - ny * sa, nx * sa + ny * ca, nz], axis=-1)
            contrib = s_val * (w3d if s_val.ndim == 3 else w)
            accum[k] = contrib if k not in accum else (accum[k] + contrib)

    if "normal" in accum:
        nlen = np.maximum(np.linalg.norm(accum["normal"], axis=-1, keepdims=True), 1e-6)
        accum["normal"] = accum["normal"] / nlen
    return accum


def _resolve_and_verify_source_files(
    entry: dict[str, Any],
    spec_source: dict[str, Any] | None,
    package_dir: Path | None,
) -> tuple[dict[str, Path] | None, dict[str, Path] | None, Diagnostic | None]:
    """Resolve source role->Path and relpath->Path, verifying sha256 against the ledger."""
    sid = entry["id"]
    expected_sha = entry.get("sha256", {})
    if spec_source is not None and spec_source.get("sha256") != expected_sha:
        return None, None, Diagnostic(
            code="PROVENANCE_SHA256_MISMATCH",
            path=f"sources.{sid}.sha256",
            message=f"Source '{sid}' sha256 in spec does not match ledger.",
            expected=str(expected_sha),
            got=str(spec_source.get("sha256")),
            fix="Update spec sources from the authoritative ledger.",
        )

    src_root: Path | None = None
    if package_dir is not None and (package_dir / "sources" / sid).is_dir():
        src_root = package_dir / "sources" / sid
    elif entry.get("folder") and Path(entry["folder"]).is_dir():
        src_root = Path(entry["folder"])

    if src_root is None:
        return None, None, Diagnostic(
            code="MISSING_FOLDER",
            path=f"sources.{sid}",
            message=f"Source folder for '{sid}' was not found in ledger path or package directory.",
            expected="existing source directory",
            got="<missing>",
            fix="Restore the source folder or compile from a portable package containing sources/.",
        )

    rel_paths: dict[str, Path] = {}
    role_paths: dict[str, Path] = {}
    for rel, digest in sorted(expected_sha.items()):
        fp = src_root / rel
        if not fp.exists():
            return None, None, Diagnostic(
                code="MISSING_FILE",
                path=str(fp),
                message=f"Source file '{rel}' for '{sid}' is missing from '{src_root}'.",
                expected="existing source file",
                got="<missing>",
                fix="Restore the missing file or re-ingest the asset.",
            )
        actual = sha256_file(fp)
        if actual != digest:
            return None, None, Diagnostic(
                code="PROVENANCE_SHA256_MISMATCH",
                path=str(fp),
                message=f"SHA-256 mismatch for '{rel}' in source '{sid}'.",
                expected=digest,
                got=actual,
                fix="Restore the unmodified source file or re-ingest.",
            )
        rel_paths[rel] = fp
        role = classify_map_role(fp.name)
        if role and role not in role_paths:
            role_paths[role] = fp

    return role_paths, rel_paths, None


def _load_source_pbr_maps(sid: str, role_paths: dict[str, Path]) -> tuple[dict[str, np.ndarray] | None, Diagnostic | None]:
    if "base_color" not in role_paths:
        return None, Diagnostic(
            code="MISSING_SOURCE_MAP",
            path=f"sources.{sid}.files.base_color",
            message=f"Source asset '{sid}' is missing 'base_color' map.",
            expected="base_color texture file",
            got="<missing>",
            fix="Ensure the asset folder contains a base_color/albedo texture and re-ingest.",
        )

    bc_path = role_paths["base_color"]
    bc_srgb, _ = read_image_float(bc_path)
    bc_lin = srgb_to_linear(bc_srgb[:, :, :3])
    h, w, _ = bc_lin.shape

    def _read_scalar(role: str, default_val: float) -> tuple[np.ndarray | None, Diagnostic | None]:
        if role not in role_paths:
            return np.full((h, w), default_val, dtype=np.float32), None
        arr, _ = read_image_float(role_paths[role])
        return arr[:, :, 0].astype(np.float32), None

    if "normal" in role_paths:
        nrm_raw, _ = read_image_float(role_paths["normal"])
        nrm = nrm_raw[:, :, :3] * 2.0 - 1.0
        nlen = np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
        nrm = (nrm / nlen).astype(np.float32)
    else:
        nrm = np.zeros((h, w, 3), dtype=np.float32)
        nrm[..., 2] = 1.0

    rgh, err = _read_scalar("roughness", 0.6)
    if err:
        return None, err
    if "roughness" not in role_paths and "specular" in role_paths:
        spec, err2 = _read_scalar("specular", 0.04)
        if err2:
            return None, err2
        rgh = np.clip(1.0 - spec * 1.5, 0.15, 0.95).astype(np.float32)

    met, err = _read_scalar("metalness", 0.0)
    if err:
        return None, err
    hgt, err = _read_scalar("height", 0.5)
    if err:
        return None, err
    ao, err = _read_scalar("ao", 1.0)
    if err:
        return None, err

    return {
        "base_color": bc_lin,
        "normal": nrm,
        "roughness": rgh,
        "metalness": met,
        "height": hgt,
        "ao": ao,
    }, None


def _evaluate_layer_mask(
    mask_cfg: dict[str, Any] | None,
    mesh_masks: dict[str, np.ndarray],
    res: int,
) -> np.ndarray:
    if mask_cfg is None:
        return np.ones((res, res), dtype=np.float32)
    prim = mask_cfg.get("primitive", "constant")
    if prim == "constant" or prim not in mesh_masks:
        base = np.full((res, res), 0.5, dtype=np.float32)
    else:
        m = mesh_masks[prim]
        if m.shape != (res, res):
            base = zoom(m, (res / m.shape[0], res / m.shape[1]), order=1).astype(np.float32)
        else:
            base = m.astype(np.float32)

    lvl = mask_cfg.get("levels") or {}
    in_low = float(lvl.get("in_low", 0.0))
    in_high = float(lvl.get("in_high", 1.0))
    gamma = max(float(lvl.get("gamma", 1.0)), 1e-4)
    out_low = float(lvl.get("out_low", 0.0))
    out_high = float(lvl.get("out_high", 1.0))

    m_lvl = np.clip((base - in_low) / max(in_high - in_low, 1e-6), 0.0, 1.0)
    if abs(gamma - 1.0) > 1e-5:
        m_lvl = np.power(m_lvl, 1.0 / gamma)
    m_lvl = out_low + m_lvl * (out_high - out_low)

    nb = mask_cfg.get("noise_breakup")
    if nb and float(nb.get("amount", 0.0)) > 0.0:
        nsize = min(res, 512)
        noise = _value_noise_tile(
            nsize,
            scale=float(nb.get("scale", 4.0)),
            octaves=int(nb.get("octaves", 3)),
            seed=int(nb.get("seed", 42)),
        )
        if nsize != res:
            noise = zoom(noise, (res / nsize, res / nsize), order=1).astype(np.float32)
        m_lvl = m_lvl + float(nb["amount"]) * (noise - 0.5)

    if mask_cfg.get("invert", False):
        m_lvl = 1.0 - m_lvl

    return np.clip(m_lvl, 0.0, 1.0).astype(np.float32)


def compile_material(
    spec: dict[str, Any],
    out_dir: str | Path,
    ledger_path: str | Path,
    mesh_path: str | Path | None = None,
    resolution_override: int | None = None,
    package_dir: str | Path | None = None,
    maps_only: bool = False,
) -> dict[str, Any]:
    """Validate spec, resolve ledger assets, bake mesh masks + layered 4K PBR maps, and write portable package."""
    t0 = time.perf_counter()
    spec_copy = json_clone(spec)
    if resolution_override is not None:
        spec_copy.setdefault("parameters", {})["resolution"] = int(resolution_override)

    val = validate_material_spec(spec_copy)
    if not val["ok"]:
        return val

    ledger_res = load_ledger(ledger_path)
    if not ledger_res["ok"]:
        return ledger_res
    assets = ledger_res["data"]["assets"]

    pkg_in = Path(package_dir) if package_dir is not None else None
    out_path = Path(out_dir)
    if pkg_in is not None:
        # Portable packages are independent of the machine-specific ledger folder.
        # The ledger remains authoritative for hashes and licence metadata; package
        # bytes are verified against those hashes before use.
        assets = json_clone(assets)
        for sid, entry in assets.items():
            packaged = pkg_in / "sources" / sid
            if packaged.is_dir():
                entry["folder"] = str(packaged)

    resolved_sources: dict[str, dict[str, Any]] = {}
    staged_copies: list[tuple[Path, Path]] = []
    layer_src_maps: list[dict[str, np.ndarray]] = []

    for idx, layer in enumerate(spec_copy["layers"]):
        sid = layer["source"]
        if sid not in assets:
            return make_response(
                ok=False,
                data=None,
                diagnostics=[
                    Diagnostic(
                        code="MISSING_ASSET",
                        path=f"layers[{idx}].source",
                        message=f"Asset '{sid}' referenced by layer {idx} was not found in ledger.",
                        expected="registered asset id in ledger",
                        got=sid,
                        fix=f"Run `lepa ingest <folder> --source ... --id {sid}` first.",
                    )
                ],
                cost={"ms": elapsed_ms(t0)},
            )
        entry = assets[sid]
        spec_src = spec_copy["sources"].get(sid)
        role_paths, rel_paths, err = _resolve_and_verify_source_files(entry, spec_src, pkg_in)
        if err:
            return make_response(ok=False, data=None, diagnostics=[err], cost={"ms": elapsed_ms(t0)})
        assert role_paths is not None and rel_paths is not None

        # Relative packaged paths for portable MaterialX
        rel_role_map: dict[str, str] = {}
        for rel, src_file in rel_paths.items():
            dst_file = out_path / "sources" / sid / rel
            if not maps_only:
                staged_copies.append((src_file, dst_file))
            role = classify_map_role(src_file.name)
            if role and role not in rel_role_map:
                rel_role_map[role] = f"sources/{sid}/{rel}"

        resolved_sources[sid] = {"files": rel_role_map}
        # R3: lepa.json stores ONLY asset id + sha256 per source
        spec_copy["sources"][sid] = {"id": sid, "sha256": entry["sha256"]}

        src_maps, err2 = _load_source_pbr_maps(sid, role_paths)
        if err2:
            return make_response(ok=False, data=None, diagnostics=[err2], cost={"ms": elapsed_ms(t0)})
        assert src_maps is not None
        layer_src_maps.append(src_maps)

    params = spec_copy["parameters"]
    res = int(params.get("resolution", 4096))
    padding_px = int(params.get("uv_padding_px", 16))

    eff_mesh_path: Path | None = None
    if mesh_path is not None:
        eff_mesh_path = Path(mesh_path)
    elif params.get("mesh_path"):
        mp = Path(params["mesh_path"])
        eff_mesh_path = (pkg_in / mp) if (pkg_in is not None and not mp.is_absolute() and (pkg_in / mp).exists()) else mp

    mesh_masks: dict[str, np.ndarray] = {}
    if eff_mesh_path is not None:
        mask_res = min(res, 192)
        m_out = bake_mesh_masks(eff_mesh_path, resolution=mask_res, padding_px=min(padding_px, 16), ao_samples=16)
        if not m_out["ok"]:
            return m_out

        mesh_rel = f"mesh/{eff_mesh_path.name}"
        spec_copy["parameters"]["mesh_path"] = mesh_rel
        staged_copies.append((eff_mesh_path, out_path / mesh_rel))
        if eff_mesh_path.suffix.lower() == ".gltf":
            for bin_f in eff_mesh_path.parent.glob("*.bin"):
                staged_copies.append((bin_f, out_path / "mesh" / bin_f.name))

        # Copy staged source/mesh files before saving document
        for src_f, dst_f in staged_copies:
            if src_f.resolve() != dst_f.resolve():
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)

        if not m_out["data"]["has_uvs"]:
            spec_copy["parameters"]["has_uvs"] = False
            return save_material_document(spec_copy, out_path, maps=None, resolved_sources=resolved_sources)
        spec_copy["parameters"]["has_uvs"] = True
        mesh_masks = m_out["data"]["masks"]
    else:
        for src_f, dst_f in staged_copies:
            if src_f.resolve() != dst_f.resolve():
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)

    phys_scale = float(spec_copy["physical_scale_m"])
    u_row = (np.arange(res, dtype=np.float32) + 0.5) / float(res)

    out_bc = np.zeros((res, res, 3), dtype=np.float32)
    out_nrm = np.zeros((res, res, 3), dtype=np.float32)
    out_rgh = np.zeros((res, res), dtype=np.float32)
    out_met = np.zeros((res, res), dtype=np.float32)
    out_hgt = np.zeros((res, res), dtype=np.float32)
    out_ao = np.ones((res, res), dtype=np.float32)

    # Pre-compute layer masks
    layer_masks = [
        _evaluate_layer_mask(layer.get("mask") if idx > 0 else None, mesh_masks, res)
        for idx, layer in enumerate(spec_copy["layers"])
    ]

    chunk_rows = 256 if res >= 1024 else res
    for y0 in range(0, res, chunk_rows):
        y1 = min(res, y0 + chunk_rows)
        ch = y1 - y0
        v_col = (np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5) / float(res)
        uu = np.broadcast_to(u_row[None, :], (ch, res))
        vv = np.broadcast_to(v_col, (ch, res))

        cur_bc = None
        cur_nrm = None
        cur_rgh = None
        cur_met = None
        cur_hgt = None
        cur_ao = None

        for idx, layer in enumerate(spec_copy["layers"]):
            repeats = phys_scale / float(layer["scale_m"])
            rot_rad = math.radians(float(layer.get("rotation_deg", 0.0)))
            hex_on = bool(layer.get("hex_tiling", False))
            tint = np.array(layer.get("tint") or [1.0, 1.0, 1.0], dtype=np.float32)

            sampled = _sample_layer_maps_chunk(layer_src_maps[idx], uu, vv, repeats, rot_rad, hex_on)
            s_bc = np.clip(sampled["base_color"] * tint[None, None, :], 0.0, 1.0)
            s_nrm = sampled["normal"]
            s_rgh = sampled["roughness"]
            s_met = sampled["metalness"]
            s_hgt = sampled["height"]
            s_ao = sampled["ao"]

            if idx == 0:
                cur_bc, cur_nrm, cur_rgh, cur_met, cur_hgt, cur_ao = s_bc, s_nrm, s_rgh, s_met, s_hgt, s_ao
            else:
                m = layer_masks[idx][y0:y1, :]
                m3 = m[:, :, None]
                cur_bc = (1.0 - m3) * cur_bc + m3 * s_bc
                cur_rgh = (1.0 - m) * cur_rgh + m * s_rgh
                cur_met = (1.0 - m) * cur_met + m * s_met
                cur_hgt = (1.0 - m) * cur_hgt + m * s_hgt
                cur_ao = (1.0 - m) * cur_ao + m * s_ao
                n_mix = (1.0 - m3) * cur_nrm + m3 * s_nrm
                n_len = np.maximum(np.linalg.norm(n_mix, axis=-1, keepdims=True), 1e-6)
                cur_nrm = n_mix / n_len

        out_bc[y0:y1] = cur_bc
        out_nrm[y0:y1] = cur_nrm
        out_rgh[y0:y1] = cur_rgh
        out_met[y0:y1] = cur_met
        out_hgt[y0:y1] = cur_hgt
        out_ao[y0:y1] = cur_ao

    if "ao" in mesh_masks:
        m_ao = mesh_masks["ao"]
        if m_ao.shape != (res, res):
            m_ao = zoom(m_ao, (res / m_ao.shape[0], res / m_ao.shape[1]), order=1).astype(np.float32)
        out_ao = np.clip(out_ao * m_ao, 0.0, 1.0)

    baked_maps = {
        "base_color": linear_to_srgb(out_bc),
        "normal": np.clip(out_nrm * 0.5 + 0.5, 0.0, 1.0),
        "roughness": np.clip(out_rgh, 0.0, 1.0),
        "metalness": np.clip(out_met, 0.0, 1.0),
        "height": np.clip(out_hgt, 0.0, 1.0),
        "ao": np.clip(out_ao, 0.0, 1.0),
    }

    if maps_only:
        return make_response(
            ok=True,
            data={"maps": baked_maps, "resolution": res},
            diagnostics=[],
            cost={"ms": elapsed_ms(t0)},
        )

    if mesh_masks:
        needed_masks = {
            layer["mask"]["primitive"]
            for idx, layer in enumerate(spec_copy["layers"])
            if idx > 0 and isinstance(layer.get("mask"), dict) and layer["mask"].get("primitive")
        }
        needed_masks.update(
            mdef["primitive"]
            for mdef in spec_copy.get("masks", {}).values()
            if isinstance(mdef, dict) and mdef.get("primitive")
        )
        for prim in sorted(needed_masks):
            if prim in mesh_masks:
                write_png_deterministic(out_path / "masks" / f"{prim}.png", mesh_masks[prim], bit_depth=8)

    saved = save_material_document(spec_copy, out_path, maps=baked_maps, resolved_sources=resolved_sources)
    if not saved["ok"]:
        return saved
    saved["cost"] = {"ms": elapsed_ms(t0)}
    saved["data"]["resolution"] = res
    return saved


def json_clone(obj: Any) -> Any:
    import json

    return json.loads(json.dumps(obj))
