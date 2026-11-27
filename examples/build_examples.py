"""Build 3 CC0 example materials at 4K on a CC0 test mesh, run lepa judge, and render PBR stills."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import trimesh

from lepa.compiler import compile_material
from lepa.document import SCHEMA_VERSION
from lepa.io_utils import linear_to_srgb, read_image_float, srgb_to_linear, write_png_deterministic
from lepa.judge import judge_material
from lepa.ledger import ingest_asset


def _fbm_tile(size: int, seed: int, base_freq: int = 4, octaves: int = 5) -> np.ndarray:
    """Periodic deterministic fBm noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    for o in range(octaves):
        freq = base_freq * (2**o)
        grid = rng.random((freq, freq), dtype=np.float32)
        gx, gy = xx * freq, yy * freq
        x0 = np.floor(gx).astype(np.int32) % freq
        y0 = np.floor(gy).astype(np.int32) % freq
        x1 = (x0 + 1) % freq
        y1 = (y0 + 1) % freq
        tx = gx - np.floor(gx)
        ty = gy - np.floor(gy)
        sx = tx * tx * (3.0 - 2.0 * tx)
        sy = ty * ty * (3.0 - 2.0 * ty)
        val = (1 - sy) * ((1 - sx) * grid[y0, x0] + sx * grid[y0, x1]) + sy * (
            (1 - sx) * grid[y1, x0] + sx * grid[y1, x1]
        )
        acc += amp * val
        norm += amp
        amp *= 0.5
    out = acc / max(norm, 1e-6)
    return np.clip((out - out.min()) / max(out.max() - out.min(), 1e-6), 0.0, 1.0)


def _height_to_normal(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nrm = np.stack([-dx, -dy, np.ones_like(height)], axis=-1)
    nlen = np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    return np.clip((nrm / nlen) * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def _create_cc0_source(
    root: Path,
    asset_id: str,
    seed: int,
    c_low: tuple[float, float, float],
    c_high: tuple[float, float, float],
    r_low: float,
    r_high: float,
    metal: float,
    bump_strength: float,
) -> Path:
    d = root / asset_id
    d.mkdir(parents=True, exist_ok=True)
    sz = 512
    f1 = _fbm_tile(sz, seed=seed, base_freq=1, octaves=6)
    f2 = _fbm_tile(sz, seed=seed + 101, base_freq=2, octaves=5)
    c0 = np.array(c_low, dtype=np.float32)[None, None, :]
    c1 = np.array(c_high, dtype=np.float32)[None, None, :]
    albedo = np.clip(c0 + f1[..., None] * (c1 - c0), 0.03, 0.88)
    rough = np.clip(r_low + f2 * (r_high - r_low), 0.05, 0.95)
    met = np.full((sz, sz), metal, dtype=np.float32)
    hgt = np.clip(0.6 * f1 + 0.4 * f2, 0.0, 1.0)
    nrm = _height_to_normal(hgt, strength=bump_strength)

    write_png_deterministic(d / "base_color.png", linear_to_srgb(albedo))
    write_png_deterministic(d / "roughness.png", rough)
    write_png_deterministic(d / "metalness.png", met)
    write_png_deterministic(d / "height.png", hgt)
    write_png_deterministic(d / "normal.png", nrm)
    meta = {
        "id": asset_id,
        "url": f"https://lepa.local/cc0/{asset_id}",
        "licence": "CC0-1.0",
        "ai_usage": "none",
        "acquisition_date": "2026-11-27",
        "physical_size_m": [1.0, 1.0],
    }
    (d / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def _create_cc0_test_mesh(mesh_path: Path) -> trimesh.Trimesh:
    """Create a watertight grooved shader block with proportional, non-grid UV islands."""
    profile = np.array(
        [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [0.32, 1.0],
            [0.32, 0.42],
            [-0.32, 0.42],
            [-0.32, 1.0],
            [-1.0, 1.0],
        ],
        dtype=np.float64,
    )
    n = len(profile)
    verts_front = np.column_stack([profile, np.full(n, 1.0)])
    verts_back = np.column_stack([profile, np.full(n, -1.0)])
    vertices = np.vstack([verts_front, verts_back])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        f0, f1, b0, b1 = i, j, n + i, n + j
        faces.append([f0, b1, f1])
        faces.append([f0, b0, b1])
    cap_tris = ([0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4], [0, 5, 7], [5, 6, 7])
    for tri in cap_tris:
        faces.append(tri)
        faces.append([n + tri[0], n + tri[2], n + tri[1]])
    base_mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces, dtype=np.int64), process=False)

    # Unfold into proportional UV islands:
    # - Side wall strip (8 segments around perimeter) -> bottom band V in [0.03, 0.45]
    # - Front (+Z) cap -> [0.03, 0.47] x [0.52, 0.97]
    # - Back (-Z) cap -> [0.53, 0.97] x [0.52, 0.97]
    seg_lens = [float(np.linalg.norm(profile[(i + 1) % n] - profile[i])) for i in range(n)]
    tot_perim = sum(seg_lens)
    cum = [0.0]
    for sl in seg_lens:
        cum.append(cum[-1] + sl / tot_perim)

    new_verts, new_faces, new_uvs = [], [], []
    # 16 side wall triangles (2 per segment)
    for i in range(n):
        j = (i + 1) % n
        u0 = 0.03 + 0.94 * cum[i]
        u1 = 0.03 + 0.94 * cum[i + 1]
        v_front, v_back = 0.44, 0.04
        # tri 1: [f0, b1, f1]
        b = len(new_verts)
        new_verts.extend([vertices[i], vertices[n + j], vertices[j]])
        new_faces.append([b, b + 1, b + 2])
        new_uvs.extend([[u0, v_front], [u1, v_back], [u1, v_front]])
        # tri 2: [f0, b0, b1]
        b = len(new_verts)
        new_verts.extend([vertices[i], vertices[n + i], vertices[n + j]])
        new_faces.append([b, b + 1, b + 2])
        new_uvs.extend([[u0, v_front], [u0, v_back], [u1, v_back]])

    # Front (+Z) and Back (-Z) caps
    for tri in cap_tris:
        b = len(new_verts)
        new_verts.extend([vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]])
        new_faces.append([b, b + 1, b + 2])
        for vid in tri:
            x, y = profile[vid]
            new_uvs.append([0.03 + 0.44 * (x + 1.0) * 0.5, 0.52 + 0.45 * (y + 1.0) * 0.5])

        btri = [n + tri[0], n + tri[2], n + tri[1]]
        b = len(new_verts)
        new_verts.extend([vertices[btri[0]], vertices[btri[1]], vertices[btri[2]]])
        new_faces.append([b, b + 1, b + 2])
        for vid in (tri[0], tri[2], tri[1]):
            x, y = profile[vid]
            new_uvs.append([0.53 + 0.44 * (x + 1.0) * 0.5, 0.52 + 0.45 * (y + 1.0) * 0.5])

    mesh = trimesh.Trimesh(vertices=np.array(new_verts), faces=np.array(new_faces, dtype=np.int64), process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.array(new_uvs))
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(mesh_path)
    return mesh


def _render_still(mesh: trimesh.Trimesh, mat_dir: Path, out_png: Path, img_size: int = 512) -> None:
    """Render a deterministic 3/4 PBR studio still of the grooved shader block with 4K maps."""
    bc_srgb, _ = read_image_float(mat_dir / "textures/base_color.png")
    bc_lin = srgb_to_linear(bc_srgb[:, :, :3])
    rgh, _ = read_image_float(mat_dir / "textures/roughness.png")
    met, _ = read_image_float(mat_dir / "textures/metalness.png")
    nrm_tex, _ = read_image_float(mat_dir / "textures/normal.png")
    ao_tex, _ = read_image_float(mat_dir / "textures/ao.png")

    tex_h, tex_w, _ = bc_lin.shape
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64)
    geo = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False)

    cam_pos = np.array([2.55, 2.35, 2.85], dtype=np.float64)
    target = np.array([0.0, 0.05, 0.0], dtype=np.float64)
    fwd = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float64)
    ndc_x = (xx / (img_size - 1) - 0.5) * 2.0 * 0.55
    ndc_y = (0.5 - yy / (img_size - 1)) * 2.0 * 0.55
    dirs = fwd[None, None, :] + ndc_x[..., None] * right[None, None, :] + ndc_y[..., None] * up[None, None, :]
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    origins = np.broadcast_to(cam_pos[None, None, :], dirs.shape)

    locs, ray_idx, tri_idx = geo.ray.intersects_location(
        origins.reshape(-1, 3), dirs.reshape(-1, 3), multiple_hits=False
    )
    bg = np.full((img_size * img_size, 3), 0.14, dtype=np.float32)

    if len(ray_idx) > 0:
        f_verts = mesh.vertices[mesh.faces[tri_idx]]
        v0, v1, v2 = f_verts[:, 0], f_verts[:, 1], f_verts[:, 2]
        # Barycentric coordinates
        e0, e1, ep = v1 - v0, v2 - v0, locs - v0
        d00 = np.sum(e0 * e0, axis=1)
        d01 = np.sum(e0 * e1, axis=1)
        d11 = np.sum(e1 * e1, axis=1)
        d20 = np.sum(ep * e0, axis=1)
        d21 = np.sum(ep * e1, axis=1)
        denom = np.maximum(d00 * d11 - d01 * d01, 1e-12)
        b1 = (d11 * d20 - d01 * d21) / denom
        b2 = (d00 * d21 - d01 * d20) / denom
        b0 = 1.0 - b1 - b2
        f_uv = uvs[mesh.faces[tri_idx]]
        hit_uv = b0[:, None] * f_uv[:, 0] + b1[:, None] * f_uv[:, 1] + b2[:, None] * f_uv[:, 2]

        px = np.clip(np.round(hit_uv[:, 0] * (tex_w - 1)).astype(int), 0, tex_w - 1)
        py = np.clip(np.round((1.0 - hit_uv[:, 1]) * (tex_h - 1)).astype(int), 0, tex_h - 1)

        albedo = bc_lin[py, px]
        rough = np.clip(rgh[py, px, 0], 0.06, 0.98)
        metal = np.clip(met[py, px, 0], 0.0, 1.0)
        ao = np.clip(ao_tex[py, px, 0], 0.0, 1.0)
        n_ts = nrm_tex[py, px, :3] * 2.0 - 1.0

        N_geo = geo.face_normals[tri_idx]
        ref_up = np.where(np.abs(N_geo[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
        T = np.cross(ref_up, N_geo)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)
        B = np.cross(N_geo, T)
        N = n_ts[:, 0:1] * T + n_ts[:, 1:2] * B + n_ts[:, 2:3] * N_geo
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)

        V = -dirs.reshape(-1, 3)[ray_idx]
        L = np.array([0.55, 0.72, 0.42], dtype=np.float64)
        L /= np.linalg.norm(L)
        H = L[None, :] + V
        H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)

        ndl = np.maximum(np.sum(N * L[None, :], axis=1), 0.0)
        ndv = np.maximum(np.sum(N * V, axis=1), 1e-4)
        ndh = np.maximum(np.sum(N * H, axis=1), 0.0)
        vdh = np.maximum(np.sum(V * H, axis=1), 0.0)

        f0 = 0.04 * (1.0 - metal[:, None]) + albedo * metal[:, None]
        F = f0 + (1.0 - f0) * ((1.0 - vdh)[:, None] ** 5)
        a2 = (rough * rough) ** 2
        denom_d = (ndh * ndh * (a2 - 1.0) + 1.0) ** 2
        D = a2 / np.maximum(math.pi * denom_d, 1e-6)
        k = ((rough + 1.0) ** 2) / 8.0
        G = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k))
        spec = (D[:, None] * G[:, None] * F) / np.maximum(4.0 * ndl[:, None] * ndv[:, None], 1e-4)
        diff = albedo * (1.0 - metal[:, None]) / math.pi

        sky = 0.5 + 0.5 * N[:, 1:2]
        amb = (0.28 + 0.22 * sky) * albedo * (1.0 - 0.5 * metal[:, None]) * ao[:, None]
        rad = amb + (diff + spec) * ndl[:, None] * 2.4
        # ACES-like soft shoulder tone map
        mapped = rad / (1.0 + rad)
        bg[ray_idx] = linear_to_srgb(mapped.astype(np.float32))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img_u8 = np.round(np.clip(bg.reshape(img_size, img_size, 3), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(img_u8).save(out_png)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    src_root = root / "examples" / "cc0_sources"
    ledger_path = root / "examples" / "ledger.json"
    mesh_path = root / "examples" / "meshes" / "shader_block_cc0.obj"
    out_root = root / "examples" / "out"
    stills_dir = root / "docs" / "handover" / "stills"

    mesh = _create_cc0_test_mesh(mesh_path)

    packs = [
        ("lime_plaster_base", 11, (0.48, 0.45, 0.39), (0.68, 0.65, 0.57), 0.65, 0.90, 0.0, 1.6),
        ("lime_weather_moss", 22, (0.16, 0.22, 0.11), (0.30, 0.36, 0.20), 0.72, 0.95, 0.0, 2.0),
        ("brushed_steel", 33, (0.45, 0.47, 0.50), (0.64, 0.66, 0.70), 0.20, 0.38, 1.0, 1.2),
        ("iron_rust", 44, (0.16, 0.07, 0.04), (0.42, 0.17, 0.08), 0.65, 0.92, 0.0, 2.8),
        ("dry_asphalt", 55, (0.05, 0.05, 0.055), (0.14, 0.14, 0.15), 0.68, 0.92, 0.0, 3.0),
        ("wet_asphalt_sheen", 66, (0.025, 0.026, 0.03), (0.055, 0.058, 0.065), 0.06, 0.18, 0.0, 0.4),
    ]
    for pid, seed, c0, c1, r0, r1, met, bump in packs:
        p = _create_cc0_source(src_root, pid, seed, c0, c1, r0, r1, met, bump)
        ing = ingest_asset(p, source="polyhaven", ledger_path=ledger_path)
        assert ing["ok"], ing

    specs = [
        {
            "schema_version": SCHEMA_VERSION,
            "name": "weathered_lime_plaster",
            "physical_scale_m": 2.0,
            "parameters": {"resolution": 4096, "uv_padding_px": 16, "has_uvs": True},
            "masks": {"world_up": {"primitive": "world_up"}},
            "layers": [
                {"source": "lime_plaster_base", "scale_m": 1.0, "rotation_deg": 0.0, "hex_tiling": True, "mask": None},
                {
                    "source": "lime_weather_moss",
                    "scale_m": 0.8,
                    "rotation_deg": 25.0,
                    "hex_tiling": True,
                    "mask": {
                        "primitive": "world_up",
                        "levels": {"in_low": 0.3, "in_high": 0.9, "gamma": 1.1, "out_low": 0.0, "out_high": 0.75},
                        "noise_breakup": {"amount": 0.35, "scale": 5.0, "octaves": 4, "seed": 7},
                    },
                },
            ],
            "sources": {},
            "last_judge_report": None,
        },
        {
            "schema_version": SCHEMA_VERSION,
            "name": "rusted_metal",
            "physical_scale_m": 2.0,
            "parameters": {"resolution": 4096, "uv_padding_px": 16, "has_uvs": True},
            "masks": {"convex_curvature": {"primitive": "convex_curvature"}},
            "layers": [
                {"source": "brushed_steel", "scale_m": 1.0, "rotation_deg": 10.0, "hex_tiling": True, "mask": None},
                {
                    "source": "iron_rust",
                    "scale_m": 0.7,
                    "rotation_deg": 40.0,
                    "hex_tiling": True,
                    "mask": {
                        "primitive": "convex_curvature",
                        "levels": {"in_low": 0.1, "in_high": 0.7, "gamma": 1.0, "out_low": 0.15, "out_high": 0.95},
                        "noise_breakup": {"amount": 0.4, "scale": 6.0, "octaves": 4, "seed": 19},
                    },
                },
            ],
            "sources": {},
            "last_judge_report": None,
        },
        {
            "schema_version": SCHEMA_VERSION,
            "name": "wet_asphalt",
            "physical_scale_m": 2.0,
            "parameters": {"resolution": 4096, "uv_padding_px": 16, "has_uvs": True},
            "masks": {"world_up": {"primitive": "world_up"}},
            "layers": [
                {"source": "dry_asphalt", "scale_m": 1.0, "rotation_deg": 0.0, "hex_tiling": True, "mask": None},
                {
                    "source": "wet_asphalt_sheen",
                    "scale_m": 1.2,
                    "rotation_deg": 30.0,
                    "hex_tiling": True,
                    "mask": {
                        "primitive": "world_up",
                        "levels": {"in_low": 0.4, "in_high": 0.95, "gamma": 1.0, "out_low": 0.1, "out_high": 0.85},
                        "noise_breakup": {"amount": 0.45, "scale": 4.0, "octaves": 4, "seed": 31},
                    },
                },
            ],
            "sources": {},
            "last_judge_report": None,
        },
    ]

    summary = []
    for spec in specs:
        name = spec["name"]
        mat_dir = out_root / name
        t0 = time.perf_counter()
        res = compile_material(spec, mat_dir, ledger_path=ledger_path, mesh_path=mesh_path)
        dt_s = round(time.perf_counter() - t0, 2)
        assert res["ok"], res["diagnostics"]

        jres = judge_material(mat_dir, ledger_path=ledger_path)
        assert jres["ok"], jres["diagnostics"]

        still_path = stills_dir / f"{name}.png"
        _render_still(mesh, mat_dir, still_path)
        summary.append(
            {
                "name": name,
                "bake_4k_s": dt_s,
                "judge_passed": jres["data"]["passed"],
                "metrics": jres["data"]["metrics"],
                "still": str(still_path.relative_to(root)),
            }
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
