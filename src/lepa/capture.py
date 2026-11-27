"""Polarised capture ingestion, chart CCM fitting, separation, scale, and graph-cut tiling."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import colour
colour.utilities.suppress_warnings(colour_usage_warnings=True)
import numpy as np
import rawpy
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from lepa.diagnostics import Diagnostic, make_response
from lepa.document import canonical_json
from lepa.io_utils import elapsed_ms, linear_to_srgb, read_image_float, srgb_to_linear, write_png_deterministic
from lepa.ledger import ingest_asset

_RAW_EXTS = {".dng"}
_JPEG_EXTS = {".jpg", ".jpeg"}


def _find_shot(cap_dir: Path, prefix: str) -> Path | None:
    for ext in sorted(_RAW_EXTS | _JPEG_EXTS):
        cand = cap_dir / f"{prefix}{ext}"
        if cand.exists():
            return cand
    matches = sorted(
        p for p in cap_dir.iterdir()
        if p.is_file() and prefix in p.stem.lower() and p.suffix.lower() in (_RAW_EXTS | _JPEG_EXTS)
    )
    return matches[0] if matches else None


def _load_capture_linear(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in _RAW_EXTS:
        with rawpy.imread(str(path)) as raw:
            rgb16 = raw.postprocess(
                gamma=(1, 1),
                no_auto_bright=True,
                output_bps=16,
                use_camera_wb=False,
                user_wb=[1.0, 1.0, 1.0, 1.0],
                output_color=rawpy.ColorSpace.raw,
            )
        return np.asarray(rgb16, dtype=np.float32) / 65535.0
    arr, _ = read_image_float(path)
    return srgb_to_linear(arr[:, :, :3])


def _colorchecker24_linear_srgb() -> np.ndarray:
    cc = colour.CCS_COLOURCHECKERS["ColorChecker24 - After November 2014"]
    xyy = np.array([list(v) for v in cc.data.values()], dtype=np.float64)
    xyz = colour.xyY_to_XYZ(xyy)
    xyz_d65 = colour.chromatic_adaptation(
        xyz,
        colour.xy_to_XYZ(cc.illuminant),
        colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]),
    )
    rgb_lin = colour.XYZ_to_sRGB(xyz_d65, apply_cctf_encoding=False)
    return np.clip(rgb_lin, 0.0, 1.0).astype(np.float64)


def _sample_chart_patches(img: np.ndarray, corners: list[list[float]], rows: int = 4, cols: int = 6) -> np.ndarray:
    """Sample 24 chart patches using bilinear interpolation of the 4 outer corners [TL, TR, BR, BL]."""
    tl, tr, br, bl = [np.array(pt, dtype=np.float64) for pt in corners]
    h, w, _ = img.shape
    samples = []
    for r in range(rows):
        for c in range(cols):
            u0, u1 = (c + 0.25) / cols, (c + 0.75) / cols
            v0, v1 = (r + 0.25) / rows, (r + 0.75) / rows
            us = np.linspace(u0, u1, 5)
            vs = np.linspace(v0, v1, 5)
            uu, vv = np.meshgrid(us, vs)
            pts = (
                (1 - uu)[..., None] * (1 - vv)[..., None] * tl
                + uu[..., None] * (1 - vv)[..., None] * tr
                + uu[..., None] * vv[..., None] * br
                + (1 - uu)[..., None] * vv[..., None] * bl
            )
            xs = np.clip(np.round(pts[..., 0]).astype(int), 0, w - 1)
            ys = np.clip(np.round(pts[..., 1]).astype(int), 0, h - 1)
            samples.append(img[ys, xs].mean(axis=(0, 1)))
    return np.array(samples, dtype=np.float64)


def _mincut_vertical_seam(left_strip: np.ndarray, right_strip: np.ndarray) -> np.ndarray:
    """Compute a soft blending mask M in [0, 1] across a (H, B, C) overlap using graph min-cut.

    M=0 selects left_strip (x=0 boundary), M=1 selects right_strip (x=B-1 boundary).
    """
    h, b, _ = left_strip.shape
    if b <= 2:
        return np.linspace(0.0, 1.0, b, dtype=np.float32)[None, :]

    diff = np.linalg.norm(left_strip - right_strip, axis=-1).astype(np.float64)
    n_pix = h * b
    src = n_pix
    snk = n_pix + 1
    scale = 1000.0

    rows: list[int] = []
    cols: list[int] = []
    caps: list[int] = []

    def add_undirected(u: int, v: int, cap: int) -> None:
        rows.extend((u, v))
        cols.extend((v, u))
        caps.extend((cap, cap))

    # Source -> col 0, col b-1 -> Sink with effectively infinite capacity
    inf_cap = 10**9
    y_idx = np.arange(h)
    u_left = (y_idx * b).tolist()
    u_right = (y_idx * b + (b - 1)).tolist()
    rows.extend([src] * h + u_right)
    cols.extend(u_left + [snk] * h)
    caps.extend([inf_cap] * (2 * h))

    # Horizontal neighbor edges
    yy, xx = np.mgrid[0:h, 0 : b - 1]
    u_h = (yy * b + xx).ravel()
    v_h = (yy * b + xx + 1).ravel()
    w_h = np.maximum(1, np.round((diff[:, :-1] + diff[:, 1:]) * scale).astype(np.int64)).ravel()
    rows.extend(u_h.tolist() + v_h.tolist())
    cols.extend(v_h.tolist() + u_h.tolist())
    caps.extend(w_h.tolist() + w_h.tolist())

    # Vertical neighbor edges
    yy2, xx2 = np.mgrid[0 : h - 1, 0:b]
    u_v = (yy2 * b + xx2).ravel()
    v_v = ((yy2 + 1) * b + xx2).ravel()
    w_v = np.maximum(1, np.round((diff[:-1, :] + diff[1:, :]) * scale).astype(np.int64)).ravel()
    rows.extend(u_v.tolist() + v_v.tolist())
    cols.extend(v_v.tolist() + u_v.tolist())
    caps.extend(w_v.tolist() + w_v.tolist())

    graph = csr_matrix((caps, (rows, cols)), shape=(n_pix + 2, n_pix + 2), dtype=np.int64)
    res = maximum_flow(graph, src, snk)
    residual = graph - res.flow

    # BFS on residual graph from src to partition nodes into S (0) and T (1)
    visited = np.zeros(n_pix + 2, dtype=bool)
    visited[src] = True
    queue = [src]
    indptr = residual.indptr
    indices = residual.indices
    data = residual.data
    head = 0
    while head < len(queue):
        curr = queue[head]
        head += 1
        start, end = indptr[curr], indptr[curr + 1]
        for idx in range(start, end):
            nxt = indices[idx]
            if not visited[nxt] and data[idx] > 0:
                visited[nxt] = True
                queue.append(nxt)

    mask = (~visited[:n_pix]).reshape(h, b).astype(np.float32)
    # Feather slightly while keeping exact boundary values 0 at x=0 and 1 at x=b-1
    soft = gaussian_filter(mask, sigma=(0.8, 0.8), mode="nearest")
    soft[:, 0] = 0.0
    soft[:, -1] = 1.0
    return soft


def graph_cut_make_tileable(
    albedo: np.ndarray,
    aux_maps: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Make an image (and aligned auxiliary maps) seamlessly tileable via 2D graph-cut seams."""
    h, w, _ = albedo.shape
    bw = max(6, min(48, w // 8))
    bh = max(6, min(48, h // 8))

    # Horizontal seam cut
    left_strip = albedo[:, w - bw : w, :]
    right_strip = albedo[:, :bw, :]
    h_mask = _mincut_vertical_seam(left_strip, right_strip)[:, :, None]

    def _apply_h(arr: np.ndarray) -> np.ndarray:
        is_2d = arr.ndim == 2
        a = arr[:, :, None] if is_2d else arr
        mid = a[:, bw : w - bw, :]
        seam = (1.0 - h_mask) * a[:, w - bw : w, :] + h_mask * a[:, :bw, :]
        out = np.concatenate([mid, seam], axis=1)
        return out[:, :, 0] if is_2d else out

    alb_h = _apply_h(albedo)
    aux_h = {k: _apply_h(v) for k, v in (aux_maps or {}).items()}

    # Vertical seam cut (transpose and reuse vertical min-cut)
    top_strip = np.transpose(alb_h[alb_h.shape[0] - bh :, :, :], (1, 0, 2))
    bot_strip = np.transpose(alb_h[:bh, :, :], (1, 0, 2))
    v_mask = np.transpose(_mincut_vertical_seam(top_strip, bot_strip), (1, 0))[:, :, None]

    def _apply_v(arr: np.ndarray) -> np.ndarray:
        is_2d = arr.ndim == 2
        a = arr[:, :, None] if is_2d else arr
        mid = a[bh : h - bh, :, :]
        seam = (1.0 - v_mask) * a[h - bh :, :, :] + v_mask * a[:bh, :, :]
        out = np.concatenate([mid, seam], axis=0)
        return out[:, :, 0] if is_2d else out

    alb_tiled = _apply_v(alb_h)
    aux_tiled = {k: _apply_v(v) for k, v in aux_h.items()}
    return alb_tiled, aux_tiled


def process_capture(
    folder: str | Path,
    out_dir: str | Path,
    ledger_path: str | Path | None = None,
    allow_jpeg: bool = False,
) -> dict[str, Any]:
    """Process cross- and parallel-polarised shots into calibrated, tileable PBR maps."""
    t0 = time.perf_counter()
    cap_dir = Path(folder)
    if not cap_dir.exists():
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="MISSING_CAPTURE_FOLDER",
                    path=str(cap_dir),
                    message=f"Capture folder '{cap_dir}' does not exist.",
                    expected="existing capture directory",
                    got="<missing>",
                    fix="Pass a valid capture folder path.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    meta_path = cap_dir / "capture.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    cross_key = "cross_file" if "cross_file" in meta else ("cross" if "cross" in meta else None)
    parallel_key = "parallel_file" if "parallel_file" in meta else ("parallel" if "parallel" in meta else None)
    cross_path = (cap_dir / meta[cross_key]) if cross_key else _find_shot(cap_dir, "cross")
    parallel_path = (cap_dir / meta[parallel_key]) if parallel_key else _find_shot(cap_dir, "parallel")

    diags: list[Diagnostic] = []
    if cross_path is None or not cross_path.exists():
        diags.append(
            Diagnostic(
                code="MISSING_CAPTURE_INPUT",
                path=str(cap_dir / "cross.dng"),
                message="Missing cross-polarised capture image ('cross.dng').",
                expected="cross-polarised DNG image",
                got="<missing>",
                fix="Place the cross-polarised shot (cross.dng) in the capture folder.",
            )
        )
    if parallel_path is None or not parallel_path.exists():
        diags.append(
            Diagnostic(
                code="MISSING_CAPTURE_INPUT",
                path=str(cap_dir / "parallel.dng"),
                message="Missing parallel-polarised capture image ('parallel.dng').",
                expected="parallel-polarised DNG image",
                got="<missing>",
                fix="Place the parallel-polarised shot (parallel.dng) in the capture folder.",
            )
        )
    if diags:
        return make_response(ok=False, data=None, diagnostics=diags, cost={"ms": elapsed_ms(t0)})

    is_jpeg = any(p.suffix.lower() in _JPEG_EXTS for p in (cross_path, parallel_path))
    if is_jpeg and not allow_jpeg:
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="JPEG_INPUT_REFUSED",
                    path=str(cross_path if cross_path.suffix.lower() in _JPEG_EXTS else parallel_path),
                    message="JPEG capture input is refused by default because RAW (DNG) is required.",
                    expected="RAW (.dng) capture files",
                    got="JPEG image",
                    fix="Provide RAW .dng shots or re-run with --allow-jpeg (marks output lower-grade).",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    if "scale_reference" not in meta:
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="MISSING_SCALE_REFERENCE",
                    path="capture.json:scale_reference",
                    message="Missing 'scale_reference' in capture.json.",
                    expected="{p1: [x,y], p2: [x,y], length_m: float}",
                    got="<missing>",
                    fix="Provide scale_reference pixel endpoints and physical length in metres.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    sr = meta["scale_reference"]
    px_dist = math.hypot(sr["p2"][0] - sr["p1"][0], sr["p2"][1] - sr["p1"][1])
    if px_dist <= 0 or float(sr["length_m"]) <= 0:
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="INVALID_SCALE_REFERENCE",
                    path="capture.json:scale_reference",
                    message="Scale reference pixel distance and length_m must be > 0.",
                    expected="positive pixel distance and length_m",
                    got=repr(sr),
                    fix="Check p1, p2, and length_m in capture.json.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )
    pixels_per_metre = px_dist / float(sr["length_m"])

    cross_lin = _load_capture_linear(cross_path)
    parallel_lin = _load_capture_linear(parallel_path)

    chart_obj = meta.get("chart") if isinstance(meta.get("chart"), dict) else {}
    grey_obj = meta.get("grey_card") if isinstance(meta.get("grey_card"), dict) else {}

    if "chart_corners" in meta or "corners" in chart_obj:
        corners = meta.get("chart_corners") or chart_obj["corners"]
        measured = _sample_chart_patches(cross_lin, corners)
        if "references" in chart_obj:
            reference = np.array(chart_obj["references"], dtype=np.float64)
        else:
            reference = _colorchecker24_linear_srgb()
        # Solve measured @ M = reference -> M is 3x3, so corr = raw @ M
        ccm, _, _, _ = np.linalg.lstsq(measured, reference, rcond=None)
    elif ("patch_corners" in meta and "patch_references" in meta) or ("patches" in chart_obj and "references" in chart_obj):
        boxes = meta.get("patch_corners") or chart_obj["patches"]
        refs = meta.get("patch_references") or chart_obj["references"]
        pts_list = []
        for box in boxes:
            x0, y0, x1, y1 = [int(v) for v in box]
            pts_list.append(cross_lin[y0:y1, x0:x1].mean(axis=(0, 1)))
        measured = np.array(pts_list, dtype=np.float64)
        reference = np.array(refs, dtype=np.float64)
        ccm, _, _, _ = np.linalg.lstsq(measured, reference, rcond=None)
    elif "grey_card_roi" in meta or "rect" in grey_obj:
        if "grey_card_roi" in meta:
            x0, y0, x1, y1 = [int(v) for v in meta["grey_card_roi"]]
        else:
            gx, gy, gw, gh = [int(v) for v in grey_obj["rect"]]
            x0, y0, x1, y1 = gx, gy, gx + gw, gy + gh
        refl = float(meta.get("grey_card_reflectance", grey_obj.get("reflectance", 0.18)))
        card_rgb = np.maximum(cross_lin[y0:y1, x0:x1].mean(axis=(0, 1)), 1e-6)
        ccm = np.diag(refl / card_rgb)
    else:
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="MISSING_COLOUR_CHART",
                    path="capture.json",
                    message="Missing colour chart corners or grey card ROI in capture.json.",
                    expected="chart_corners, patch_corners+patch_references, or grey_card_roi",
                    got="<missing>",
                    fix="Annotate chart_corners or grey_card_roi in capture.json.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    cross_cal = np.clip(cross_lin @ ccm.astype(np.float32), 0.0, 1.0)
    parallel_cal = np.clip(parallel_lin @ ccm.astype(np.float32), 0.0, 1.0)

    albedo_lin = np.clip(cross_cal, 0.0, 1.0)
    spec_diff = np.clip(parallel_cal - cross_cal, 0.0, 1.0)
    spec_intensity = np.clip(
        0.2126 * spec_diff[..., 0] + 0.7152 * spec_diff[..., 1] + 0.0722 * spec_diff[..., 2],
        0.0,
        1.0,
    ).astype(np.float32)

    if "material_roi" in meta:
        rx0, ry0, rx1, ry1 = [int(v) for v in meta["material_roi"]]
        albedo_lin = albedo_lin[ry0:ry1, rx0:rx1]
        spec_intensity = spec_intensity[ry0:ry1, rx0:rx1]
    elif "roi" in meta:
        rx, ry, rw, rh = [int(v) for v in meta["roi"]]
        albedo_lin = albedo_lin[ry : ry + rh, rx : rx + rw]
        spec_intensity = spec_intensity[ry : ry + rh, rx : rx + rw]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    write_png_deterministic(out_path / "albedo_untiled.png", linear_to_srgb(albedo_lin), bit_depth=8)

    albedo_tiled, aux_tiled = graph_cut_make_tileable(albedo_lin, {"specular_intensity": spec_intensity})
    spec_tiled = aux_tiled["specular_intensity"]
    th, tw, _ = albedo_tiled.shape

    write_png_deterministic(out_path / "base_color.png", linear_to_srgb(albedo_tiled), bit_depth=8)
    write_png_deterministic(out_path / "specular_intensity.png", spec_tiled, bit_depth=8)

    grade = "lower" if is_jpeg else "standard"
    phys_size = [round(tw / pixels_per_metre, 6), round(th / pixels_per_metre, 6)]
    asset_id = str(meta.get("id") or cap_dir.name)
    capture_meta = {
        "id": asset_id,
        "url": str(meta.get("url") or f"local://capture/{asset_id}"),
        "licence": str(meta.get("licence") or ""),
        "ai_usage": str(meta.get("ai_usage") or "none"),
        "physical_size_m": phys_size,
        "grade": grade,
    }
    if meta.get("acquisition_date"):
        capture_meta["acquisition_date"] = meta["acquisition_date"]

    if ledger_path is not None:
        if not capture_meta["licence"]:
            return make_response(
                ok=False,
                data=None,
                diagnostics=[
                    Diagnostic(
                        code="MISSING_LICENCE",
                        path="capture.json:licence",
                        message="Capture metadata is missing 'licence' required for ledger registration.",
                        expected="non-empty licence string",
                        got="<missing>",
                        fix="Add 'licence' to capture.json before ingesting into ledger.",
                    )
                ],
                cost={"ms": elapsed_ms(t0)},
            )
        (out_path / "metadata.json").write_text(canonical_json(capture_meta), encoding="utf-8", newline="\n")
        ing = ingest_asset(out_path, source="capture", ledger_path=ledger_path)
        if not ing["ok"]:
            return ing

    return make_response(
        ok=True,
        data={
            "id": asset_id,
            "out_dir": str(out_path),
            "pixels_per_metre": round(pixels_per_metre, 4),
            "physical_size_m": phys_size,
            "resolution": [tw, th],
            "grade": grade,
            "ccm": [[round(float(x), 6) for x in row] for row in ccm],
            "files": {
                "base_color": str(out_path / "base_color.png"),
                "specular_intensity": str(out_path / "specular_intensity.png"),
            },
        },
        diagnostics=[],
        cost={"ms": elapsed_ms(t0)},
    )
