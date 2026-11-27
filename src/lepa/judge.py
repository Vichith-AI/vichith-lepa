"""Deterministic material judge checking PBR physical bounds, seams, repetition, normals, and provenance."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.ndimage import zoom

from lepa.diagnostics import Diagnostic, make_response
from lepa.document import load_material_spec
from lepa.io_utils import elapsed_ms, read_image_float, srgb_to_linear
from lepa.ledger import load_ledger


def _luminance(rgb_lin: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]


def _periodic_nac_peak(gray: np.ndarray) -> float:
    """Compute peak periodic normalised autocorrelation outside the central lobe on a downsampled map."""
    target = min(256, gray.shape[0], gray.shape[1])
    if gray.shape[0] >= target * 2 and gray.shape[1] >= target * 2:
        step_y = gray.shape[0] // target
        step_x = gray.shape[1] // target
        gray = gray[::step_y, ::step_x]
    if gray.shape != (target, target):
        img = zoom(gray, (target / gray.shape[0], target / gray.shape[1]), order=1).astype(np.float64)
    else:
        img = gray.astype(np.float64)

    zm = img - np.mean(img)
    var = float(np.mean(zm * zm))
    if var < 1e-10:
        return 0.0

    f = np.fft.rfft2(zm)
    ac = np.fft.irfft2(f * np.conj(f), s=img.shape) / (img.size * var)

    h, w = img.shape
    dy = np.minimum(np.arange(h), h - np.arange(h))[:, None]
    dx = np.minimum(np.arange(w), w - np.arange(w))[None, :]
    r = np.sqrt(dx * dx + dy * dy)
    excl = max(8.0, min(h, w) / 10.0)
    ac_masked = np.where(r > excl, ac, -1.0)
    return float(np.max(ac_masked))


def judge_material(
    material_dir: str | Path,
    ledger_path: str | Path | None = None,
    export_mode: str = "standard",
    max_albedo_out_of_range: float = 0.01,
    baked_light_corr_threshold: float = 0.35,
    min_roughness_std: float = 0.03,
    repetition_nac_threshold: float = 0.30,
    seam_abs_threshold: float = 0.06,
    normal_len_tol: float = 0.05,
) -> dict[str, Any]:
    """Run deterministic quality and provenance checks on a compiled material directory."""
    t0 = time.perf_counter()
    mdir = Path(material_dir)
    spec_res = load_material_spec(mdir / "lepa.json")
    if not spec_res["ok"]:
        return spec_res
    spec = spec_res["data"]

    diags: list[Diagnostic] = []
    metrics: dict[str, Any] = {}

    tex_dir = mdir / "textures"
    required_maps = ("base_color", "roughness", "normal")
    loaded_maps: dict[str, np.ndarray] = {}
    for mname in required_maps:
        mp = tex_dir / f"{mname}.png"
        if not mp.exists():
            diags.append(
                Diagnostic(
                    code="MISSING_BAKED_MAP",
                    path=str(mp),
                    message=f"Required baked map '{mp}' is missing.",
                    expected="existing PNG map",
                    got="<missing>",
                    fix="Compile the material before judging.",
                )
            )
        else:
            arr, _ = read_image_float(mp)
            loaded_maps[mname] = arr

    for opt in ("ao", "height", "metalness"):
        mp = tex_dir / f"{opt}.png"
        if mp.exists():
            arr, _ = read_image_float(mp)
            loaded_maps[opt] = arr

    if "base_color" in loaded_maps:
        bc_lin = srgb_to_linear(loaded_maps["base_color"][:, :, :3])
        lum = _luminance(bc_lin)

        # 1. Albedo out-of-range check
        out_mask = (lum < 0.02) | (lum > 0.90)
        out_frac = float(np.mean(out_mask))
        metrics["albedo_out_of_range_fraction"] = round(out_frac, 6)
        if out_frac > max_albedo_out_of_range:
            diags.append(
                Diagnostic(
                    code="ALBEDO_OUT_OF_RANGE",
                    path="textures/base_color.png",
                    message=f"Linear albedo luminance outside [0.02, 0.90] for {out_frac:.3%} of pixels.",
                    expected=f"<= {max_albedo_out_of_range:.1%} pixels outside [0.02, 0.90]",
                    got=f"{out_frac:.3%}",
                    fix="Adjust layer albedo tint or capture exposure so linear luminance stays in [0.02, 0.90].",
                )
            )

        # 2. Baked light check (luminance correlated with AO/cavity)
        if "ao" in loaded_maps:
            ao_gray = loaded_maps["ao"][:, :, 0]
            if float(np.std(ao_gray)) > 1e-4 and float(np.std(lum)) > 1e-5:
                r = float(np.corrcoef(lum.ravel(), ao_gray.ravel())[0, 1])
            else:
                r = 0.0
            metrics["baked_light_ao_correlation"] = round(r, 6)
            if r > baked_light_corr_threshold:
                diags.append(
                    Diagnostic(
                        code="BAKED_LIGHT",
                        path="textures/base_color.png",
                        message=f"Albedo luminance correlates with AO (r={r:.3f} > {baked_light_corr_threshold}).",
                        expected=f"correlation <= {baked_light_corr_threshold}",
                        got=f"{r:.3f}",
                        fix="Remove baked ambient occlusion or shadows from the diffuse albedo map.",
                    )
                )

        # 3. Tiling seam discontinuity at U/V borders (applicable to tileable maps, not UV-atlas mesh bakes)
        is_uv_atlas = bool(spec.get("parameters", {}).get("mesh_path"))
        metrics["uv_atlas_baked"] = is_uv_atlas
        u_border = float(np.mean(np.abs(lum[:, 0] - lum[:, -1])))
        v_border = float(np.mean(np.abs(lum[0, :] - lum[-1, :])))
        u_int = float(np.median(np.abs(lum[:, 1:] - lum[:, :-1])))
        v_int = float(np.median(np.abs(lum[1:, :] - lum[:-1, :])))
        u_lim = max(seam_abs_threshold, 3.0 * u_int)
        v_lim = max(seam_abs_threshold, 3.0 * v_int)
        metrics["u_border_diff"] = round(u_border, 6)
        metrics["v_border_diff"] = round(v_border, 6)
        if not is_uv_atlas and (u_border > u_lim or v_border > v_lim):
            diags.append(
                Diagnostic(
                    code="TILING_SEAM",
                    path="textures/base_color.png",
                    message=f"Tiling border discontinuity detected (U={u_border:.4f}, V={v_border:.4f}).",
                    expected=f"U <= {u_lim:.4f}, V <= {v_lim:.4f}",
                    got=f"U={u_border:.4f}, V={v_border:.4f}",
                    fix="Run graph-cut seam optimisation or enable hex-tiling.",
                )
            )

        # 4. Repetition check (normalised autocorrelation peak on tileable maps or non-hex sources)
        if not is_uv_atlas:
            nac_peak = _periodic_nac_peak(lum)
        else:
            # For UV-atlas mesh bakes, UV island layout dominates UV-space NAC; check source tiles when hex_tiling is off.
            nac_peak = 0.0
            for layer in spec.get("layers", []):
                if layer.get("hex_tiling", False):
                    continue
                sid = layer["source"]
                src_files = spec.get("sources", {}).get(sid, {}).get("files", {})
                bc_src = src_files.get("base_color")
                if bc_src and Path(bc_src).exists():
                    s_arr, _ = read_image_float(bc_src)
                    s_lum = _luminance(srgb_to_linear(s_arr[:, :, :3]))
                    s_small = zoom(s_lum, (64 / s_lum.shape[0], 64 / s_lum.shape[1]), order=1)
                    nac_peak = max(nac_peak, _periodic_nac_peak(np.tile(s_small, (4, 4))))
        metrics["repetition_nac_peak"] = round(nac_peak, 6)
        if nac_peak > repetition_nac_threshold:
            diags.append(
                Diagnostic(
                    code="REPETITION_DETECTED",
                    path="textures/base_color.png",
                    message=f"Periodic repetition detected (NAC peak={nac_peak:.3f} > {repetition_nac_threshold}).",
                    expected=f"NAC peak <= {repetition_nac_threshold}",
                    got=f"{nac_peak:.3f}",
                    fix="Enable hex_tiling=true or increase source physical tile size.",
                )
            )

    if "roughness" in loaded_maps:
        rgh = loaded_maps["roughness"][:, :, 0]
        rgh_std = float(np.std(rgh))
        metrics["roughness_std"] = round(rgh_std, 6)
        if rgh_std < min_roughness_std:
            diags.append(
                Diagnostic(
                    code="FLAT_ROUGHNESS",
                    path="textures/roughness.png",
                    message=f"Roughness map is clamped/flat (std={rgh_std:.4f} < {min_roughness_std}).",
                    expected=f"std >= {min_roughness_std}",
                    got=f"{rgh_std:.4f}",
                    fix="Restore microsurface roughness variation across the material.",
                )
            )

    if "normal" in loaded_maps:
        nrm = loaded_maps["normal"][:, :, :3] * 2.0 - 1.0
        lengths = np.linalg.norm(nrm, axis=-1)
        bad_frac = float(np.mean(np.abs(lengths - 1.0) > normal_len_tol))
        metrics["non_unit_normal_fraction"] = round(bad_frac, 6)
        if bad_frac > 0.005:
            diags.append(
                Diagnostic(
                    code="NON_UNIT_NORMAL",
                    path="textures/normal.png",
                    message=f"Normal map vectors deviate from unit length for {bad_frac:.2%} of pixels.",
                    expected="<= 0.5% pixels outside unit length tolerance",
                    got=f"{bad_frac:.2%}",
                    fix="Renormalize tangent-space normal vectors to unit length before saving.",
                )
            )

    # 5. Provenance & export checks
    sources = spec.get("sources", {})
    ledger_assets: dict[str, Any] = {}
    if ledger_path is not None:
        lres = load_ledger(ledger_path)
        if not lres["ok"]:
            diags.extend(Diagnostic(**d) for d in lres["diagnostics"])
        else:
            ledger_assets = lres["data"]["assets"]

    for idx, layer in enumerate(spec.get("layers", [])):
        sid = layer["source"]
        if sid not in sources:
            diags.append(
                Diagnostic(
                    code="PROVENANCE_GAP",
                    path=f"layers[{idx}].source",
                    message=f"Source '{sid}' has no provenance entry in lepa.json sources.",
                    expected="source entry in lepa.json",
                    got="<missing>",
                    fix="Rebuild material from the ledger to populate provenance.",
                )
            )

    for sid, srec in sorted(sources.items()):
        if not srec.get("licence"):
            diags.append(
                Diagnostic(
                    code="MISSING_LICENCE",
                    path=f"sources.{sid}.licence",
                    message=f"Source '{sid}' is missing 'licence' in lepa.json.",
                    expected="non-empty licence string",
                    got="<missing>",
                    fix="Ingest the asset with a valid licence and rebuild.",
                )
            )
        if ledger_path is not None and ledger_assets is not None:
            if sid not in ledger_assets:
                diags.append(
                    Diagnostic(
                        code="PROVENANCE_GAP",
                        path=f"sources.{sid}",
                        message=f"Source '{sid}' is not registered in ledger '{ledger_path}'.",
                        expected="registered asset in ledger",
                        got="<missing>",
                        fix=f"Ingest '{sid}' into the ledger.",
                    )
                )
        if export_mode == "training":
            if srec.get("no_ai", False):
                diags.append(
                    Diagnostic(
                        code="NO_AI_IN_TRAINING_EXPORT",
                        path=f"sources.{sid}.no_ai",
                        message=f"Source '{sid}' is marked NoAI and cannot be included in a training export.",
                        expected="no_ai=false",
                        got="true",
                        fix="Remove NoAI sources before exporting for training.",
                    )
                )
            if not srec.get("redistribute", False):
                diags.append(
                    Diagnostic(
                        code="NON_REDISTRIBUTABLE_EXPORT",
                        path=f"sources.{sid}.redistribute",
                        message=f"Source '{sid}' has redistribute=false and cannot be included in a training export.",
                        expected="redistribute=true",
                        got="false",
                        fix="Replace non-redistributable sources with CC0 assets.",
                    )
                )

    passed = len(diags) == 0
    return make_response(
        ok=passed,
        data={"passed": passed, "export_mode": export_mode, "metrics": metrics},
        diagnostics=diags,
        cost={"ms": elapsed_ms(t0)},
    )
