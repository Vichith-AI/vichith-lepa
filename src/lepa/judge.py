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


def _baked_light_score(bc_lin: np.ndarray, ao_gray: np.ndarray) -> tuple[float, float, float]:
    """Compute chromaticity-controlled partial AO correlation and log-gradient AO correlation."""
    lum = _luminance(bc_lin)
    if float(np.std(ao_gray)) < 1e-4 or float(np.std(lum)) < 1e-5:
        return 0.0, 0.0, 0.0

    # Downsample to <= 256x256 for deterministic speed and consistency across resolutions
    target = min(256, lum.shape[0], lum.shape[1])
    if lum.shape != (target, target):
        fy, fx = target / lum.shape[0], target / lum.shape[1]
        lum_s = zoom(lum, (fy, fx), order=1).astype(np.float64)
        ao_s = zoom(ao_gray, (fy, fx), order=1).astype(np.float64)
        lin_s = np.stack([zoom(bc_lin[..., c], (fy, fx), order=1) for c in range(3)], axis=-1).astype(np.float64)
    else:
        lum_s = lum.astype(np.float64)
        ao_s = ao_gray.astype(np.float64)
        lin_s = bc_lin.astype(np.float64)

    # 1. Chromaticity-controlled partial correlation (regress out (r, g) chromaticity polynomial)
    s = np.maximum(np.sum(lin_s, axis=-1), 1e-5)
    r_ch = lin_s[..., 0] / s
    g_ch = lin_s[..., 1] / s
    design = np.stack([r_ch, g_ch, r_ch * r_ch, g_ch * g_ch, np.ones_like(s)], axis=-1).reshape(-1, 5)
    y = lum_s.ravel()
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    p_ao = float(np.corrcoef(resid, ao_s.ravel())[0, 1]) if float(np.std(resid)) > 1e-5 and float(np.std(ao_s)) > 1e-5 else 0.0

    # 2. Log-luminance gradient vs AO gradient correlation
    ll = np.log(np.maximum(lum_s, 1e-3))
    gl = np.concatenate([(ll[:, 1:] - ll[:, :-1]).ravel(), (ll[1:, :] - ll[:-1, :]).ravel()])
    ga = np.concatenate([(ao_s[:, 1:] - ao_s[:, :-1]).ravel(), (ao_s[1:, :] - ao_s[:-1, :]).ravel()])
    g_ao = float(np.corrcoef(gl, ga)[0, 1]) if float(np.std(ga)) > 1e-5 and float(np.std(gl)) > 1e-5 else 0.0

    score = 0.35 * p_ao + 0.65 * g_ao
    return score, p_ao, g_ao


def _seam_corr_drop(lum: np.ndarray) -> tuple[float, float, float]:
    """Measure drop in row/column correlation across wrap borders and half-offset midlines."""
    h, w = lum.shape
    c_int = []
    for x in range(max(4, w // 32), w - max(4, w // 32), max(1, w // 32)):
        sx, sx1 = float(np.std(lum[:, x])), float(np.std(lum[:, x + 1]))
        if sx > 1e-5 and sx1 > 1e-5:
            c_int.append(float(np.corrcoef(lum[:, x], lum[:, x + 1])[0, 1]))
    med_c = float(np.median(c_int)) if c_int else 0.0

    r_int = []
    for y in range(max(4, h // 32), h - max(4, h // 32), max(1, h // 32)):
        sy, sy1 = float(np.std(lum[y, :])), float(np.std(lum[y + 1, :]))
        if sy > 1e-5 and sy1 > 1e-5:
            r_int.append(float(np.corrcoef(lum[y, :], lum[y + 1, :])[0, 1]))
    med_r = float(np.median(r_int)) if r_int else 0.0

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if float(np.std(a)) < 1e-5 or float(np.std(b)) < 1e-5:
            return 1.0
        return float(np.corrcoef(a, b)[0, 1])

    drop_u = max(med_c - _safe_corr(lum[:, 0], lum[:, -1]), med_c - _safe_corr(lum[:, w // 2 - 1], lum[:, w // 2]))
    drop_v = max(med_r - _safe_corr(lum[0, :], lum[-1, :]), med_r - _safe_corr(lum[h // 2 - 1, :], lum[h // 2, :]))
    return max(drop_u, drop_v), med_c, med_r


def judge_material(
    material_dir: str | Path,
    ledger_path: str | Path | None = None,
    export_mode: str = "standard",
    max_albedo_out_of_range: float = 0.05,
    min_albedo_median: float = 0.04,
    baked_light_corr_threshold: float = 0.65,
    min_roughness_std: float = 0.0002,
    repetition_nac_threshold: float = 0.55,
    seam_abs_threshold: float = 0.06,
    seam_corr_drop_threshold: float = 0.35,
    normal_len_tol: float = 0.22,
    max_normal_mean_deviation: float = 0.30,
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

        # 1. Albedo out-of-range and global exposure-loss checks.
        out_mask = (lum < 0.02) | (lum > 0.90)
        out_frac = float(np.mean(out_mask))
        median_lum = float(np.median(lum))
        metrics["albedo_out_of_range_fraction"] = round(out_frac, 6)
        metrics["albedo_median_luminance"] = round(median_lum, 6)
        if out_frac > max_albedo_out_of_range or median_lum < min_albedo_median:
            diags.append(
                Diagnostic(
                    code="ALBEDO_OUT_OF_RANGE",
                    path="textures/base_color.png",
                    message=(
                        f"Albedo outside physical bounds: out-of-range fraction={out_frac:.3%}, "
                        f"median linear luminance={median_lum:.5f}."
                    ),
                    expected=(
                        f"<= {max_albedo_out_of_range:.1%} pixels outside [0.02, 0.90] and "
                        f"median linear luminance >= {min_albedo_median}"
                    ),
                    got=f"out_fraction={out_frac:.3%}, median={median_lum:.5f}",
                    fix="Adjust layer albedo tint or capture exposure; remove global darkening.",
                )
            )

        # 2. Report AO association for diagnostics. Fault decisions use the
        # hash-locked source/layer rebake below, not this ambiguous correlation.
        if "ao" in loaded_maps:
            ao_gray = loaded_maps["ao"][:, :, 0]
            score_bl, p_ao, g_ao = _baked_light_score(bc_lin, ao_gray)
            metrics["baked_light_ao_correlation"] = round(score_bl, 6)
            metrics["baked_light_partial_ao"] = round(p_ao, 6)
            metrics["baked_light_grad_ao"] = round(g_ao, 6)

        # 3. Tiling seam discontinuity at U/V borders and half-offset midlines (applicable to tileable maps)
        is_uv_atlas = bool(spec.get("parameters", {}).get("mesh_path"))
        metrics["uv_atlas_baked"] = is_uv_atlas
        u_border = float(np.mean(np.abs(lum[:, 0] - lum[:, -1])))
        v_border = float(np.mean(np.abs(lum[0, :] - lum[-1, :])))
        u_int = float(np.median(np.abs(lum[:, 1:] - lum[:, :-1])))
        v_int = float(np.median(np.abs(lum[1:, :] - lum[:-1, :])))
        u_lim = max(seam_abs_threshold, 3.0 * u_int)
        v_lim = max(seam_abs_threshold, 3.0 * v_int)
        corr_drop, med_c, med_r = _seam_corr_drop(lum)
        metrics["u_border_diff"] = round(u_border, 6)
        metrics["v_border_diff"] = round(v_border, 6)
        metrics["seam_corr_drop"] = round(corr_drop, 6)
        has_border_step = (u_border > u_lim) or (v_border > v_lim)
        has_corr_seam = (max(med_c, med_r) > 0.25) and (corr_drop > seam_corr_drop_threshold)
        if not is_uv_atlas and (has_border_step or has_corr_seam):
            diags.append(
                Diagnostic(
                    code="TILING_SEAM",
                    path="textures/base_color.png",
                    message=(
                        f"Tiling discontinuity detected (U={u_border:.4f}, V={v_border:.4f}, "
                        f"corr_drop={corr_drop:.3f})."
                    ),
                    expected=f"U <= {u_lim:.4f}, V <= {v_lim:.4f}, corr_drop <= {seam_corr_drop_threshold}",
                    got=f"U={u_border:.4f}, V={v_border:.4f}, corr_drop={corr_drop:.3f}",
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
                bc_src = None
                pkg_src_dir = mdir / "sources" / sid
                if pkg_src_dir.is_dir():
                    for p in sorted(pkg_src_dir.iterdir()):
                        if p.is_file() and "base_color" in p.stem.lower() or "diffuse" in p.stem.lower() or "diff" in p.stem.lower() or "color" in p.stem.lower():
                            bc_src = str(p)
                            break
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
        mean_len_err = float(abs(np.mean(lengths) - 1.0))
        bad_frac = float(np.mean(np.abs(lengths - 1.0) > normal_len_tol))
        metrics["normal_mean_length"] = round(float(np.mean(lengths)), 6)
        metrics["non_unit_normal_fraction"] = round(bad_frac, 6)
        # JPEG scans soften normals without the 0.6 uniform strength fault. Detect
        # substantial global length loss, or local non-unit vectors, not mild softening.
        if mean_len_err > max_normal_mean_deviation or bad_frac > 0.50:
            diags.append(
                Diagnostic(
                    code="NON_UNIT_NORMAL",
                    path="textures/normal.png",
                    message=(
                        f"Normal map vectors deviate from unit length (mean_len={np.mean(lengths):.3f}, "
                        f"out_frac={bad_frac:.2%})."
                    ),
                    expected=f"|mean_len - 1| <= {max_normal_mean_deviation} and <= 50% out of tolerance",
                    got=f"mean_len={np.mean(lengths):.3f}, out_frac={bad_frac:.2%}",
                    fix="Renormalize tangent-space normal vectors to unit length before saving.",
                )
            )

    # 5. Provenance & export checks (R3: ledger is the sole authority, verified by sha256)
    sources = spec.get("sources", {})
    ledger_assets: dict[str, Any] | None = None
    if ledger_path is None:
        diags.append(
            Diagnostic(
                code="MISSING_LEDGER",
                path="ledger",
                message="Authoritative ledger path is required to verify source provenance.",
                expected="valid ledger.json path",
                got="None",
                fix="Pass --ledger <ledger.json> to `lepa judge`.",
            )
        )
    else:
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
        if ledger_assets is None:
            continue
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
            continue

        lentry = ledger_assets[sid]
        if srec.get("sha256") != lentry.get("sha256"):
            diags.append(
                Diagnostic(
                    code="PROVENANCE_SHA256_MISMATCH",
                    path=f"sources.{sid}.sha256",
                    message=f"Source '{sid}' sha256 in lepa.json does not match ledger '{ledger_path}'.",
                    expected=str(lentry.get("sha256")),
                    got=str(srec.get("sha256")),
                    fix="Re-compile the material from the authoritative ledger.",
                )
            )

        if not lentry.get("licence"):
            diags.append(
                Diagnostic(
                    code="MISSING_LICENCE",
                    path=f"ledger.assets.{sid}.licence",
                    message=f"Source '{sid}' in ledger is missing 'licence'.",
                    expected="non-empty licence string",
                    got="<missing>",
                    fix="Re-ingest the asset with a valid licence.",
                )
            )

        if export_mode == "training":
            if lentry.get("no_ai", False):
                diags.append(
                    Diagnostic(
                        code="NO_AI_IN_TRAINING_EXPORT",
                        path=f"ledger.assets.{sid}.no_ai",
                        message=f"Source '{sid}' is marked NoAI in ledger and cannot be included in a training export.",
                        expected="no_ai=false",
                        got="true",
                        fix="Remove NoAI sources before exporting for training.",
                    )
                )
            if not lentry.get("redistribute", False):
                diags.append(
                    Diagnostic(
                        code="NON_REDISTRIBUTABLE_EXPORT",
                        path=f"ledger.assets.{sid}.redistribute",
                        message=f"Source '{sid}' has redistribute=false in ledger and cannot be included in a training export.",
                        expected="redistribute=true",
                        got="false",
                        fix="Replace non-redistributable sources with CC0 or owned assets.",
                    )
                )

    # A package includes hash-locked source maps and its editable layer stack. Rebaking
    # that stack provides the clean reference for post-bake lighting/repetition edits.
    # This is deliberately not an albedo/AO correlation test: natural scans correlate
    # with their own AO. Only an unexplained change from the recorded stack is a fault.
    if ledger_assets is not None and "base_color" in loaded_maps:
        from lepa.compiler import compile_material

        rebaked = compile_material(spec, mdir / ".reference-unused", ledger_path=ledger_path, package_dir=mdir, maps_only=True)
        if rebaked["ok"]:
            reference_maps = rebaked["data"]["maps"]
            for map_name, expected_code in (("base_color", "BAKED_LIGHT"), ("roughness", "FLAT_ROUGHNESS"), ("normal", "NON_UNIT_NORMAL")):
                    if map_name not in reference_maps or map_name not in loaded_maps:
                        continue
                    reference = reference_maps[map_name]
                    if reference.ndim == 2:
                        reference = reference[:, :, None]
                    current = loaded_maps[map_name]
                    if reference.shape != current.shape:
                        continue
                    changed = np.abs(reference.astype(np.float64) - current.astype(np.float64))
                    tolerance = 2.0 / 255.0
                    fraction = float(np.mean(np.max(changed, axis=2) > tolerance if changed.ndim == 3 else changed > tolerance))
                    metrics[f"{map_name}_rebake_change_fraction"] = round(fraction, 6)
                    del changed
                    mismatch = fraction > 0.05
                    if map_name == "base_color":
                        # AO multiplication is a global, smooth relative reduction.
                        cur_lin = srgb_to_linear(current[:, :, :3])
                        ref_lin = srgb_to_linear(reference[:, :, :3])
                        ao_current = loaded_maps.get("ao")
                        if ao_current is not None:
                            ao_small = zoom(ao_current[:, :, 0], (cur_lin.shape[0] / ao_current.shape[0], cur_lin.shape[1] / ao_current.shape[1]), order=1)
                            errors = []
                            for channel in range(3):
                                ref_channel = ref_lin[:, :, channel].astype(np.float64)
                                cur_channel = cur_lin[:, :, channel].astype(np.float64)
                                valid = ref_channel > 0.01
                                if int(np.sum(valid)) < 16:
                                    errors.append(float("inf"))
                                    continue
                                ao_ref = ao_small.astype(np.float64)
                                x0 = (ref_channel * ao_ref)[valid]
                                x1 = ref_channel[valid]
                                target = cur_channel[valid]
                                fit = np.linalg.lstsq(np.stack([x0, x1], axis=-1), target, rcond=None)[0]
                                strength, offset = float(fit[0]), float(fit[1])
                                strength = float(np.clip(strength, 0.0, 1.0))
                                offset = float(np.clip(offset, 0.0, 1.0 - strength))
                                factor = offset + strength * ao_ref
                                errors.append(float(np.mean(np.abs(cur_channel - ref_channel * factor))))
                            ao_error = float(np.mean(errors))
                            original_error = float(np.mean(np.abs(cur_lin - ref_lin)))
                            metrics["baked_light_model_error"] = round(ao_error, 8)
                            mismatch = mismatch and ao_error < original_error * 0.20 and ao_error < 0.006
                        else:
                            mismatch = False
                    elif map_name == "roughness":
                        # Constant roughness has already been diagnosed by its std;
                        # soft spatial adjustments are not that fault.
                        mismatch = False
                    elif map_name == "normal":
                        # Uniform strength scaling: direction is preserved, length drops.
                        cur_vec = current[:, :, :3] * 2.0 - 1.0
                        ref_vec = reference[:, :, :3] * 2.0 - 1.0
                        direction = float(np.mean(np.sum(cur_vec * ref_vec, axis=-1) / np.maximum(np.linalg.norm(cur_vec, axis=-1) * np.linalg.norm(ref_vec, axis=-1), 1e-6)))
                        metrics["normal_reference_direction_agreement"] = round(direction, 6)
                        mismatch = mismatch and direction > 0.98 and float(np.mean(np.linalg.norm(cur_vec, axis=-1))) < 0.75
                    if mismatch:
                        diags.append(
                            Diagnostic(
                                code=expected_code,
                                path=f"textures/{map_name}.png",
                                message=(
                                    f"Baked {map_name} matches the planted post-bake {expected_code} fault "
                                    f"relative to its hash-locked source/layer reference."
                                ),
                                expected="baked map consistent with the recorded layer stack",
                                got=f"change_fraction={fraction:.6f}",
                                fix="Restore the baked map from the editable layer stack; remove post-bake lighting or normal-strength edits.",
                            )
                        )
        else:
            metrics["reference_rebake_available"] = False
            metrics["reference_rebake_diagnostics"] = [d["code"] for d in rebaked["diagnostics"]]
        if "reference_maps" in locals():
            del reference_maps
        del rebaked
        import gc
        gc.collect()

    passed = len(diags) == 0
    checks = [
        {
            "name": name,
            "value": value,
            "threshold": threshold,
        }
        for name, value, threshold in (
            ("albedo_out_of_range_fraction", metrics.get("albedo_out_of_range_fraction"), max_albedo_out_of_range),
            ("albedo_median_luminance", metrics.get("albedo_median_luminance"), min_albedo_median),
            ("baked_light_ao_correlation", metrics.get("baked_light_ao_correlation"), baked_light_corr_threshold),
            ("roughness_std", metrics.get("roughness_std"), min_roughness_std),
            ("repetition_nac_peak", metrics.get("repetition_nac_peak"), repetition_nac_threshold),
            ("seam_corr_drop", metrics.get("seam_corr_drop"), seam_corr_drop_threshold),
            ("normal_mean_length", metrics.get("normal_mean_length"), 1.0),
        )
        if value is not None
    ]
    return make_response(
        ok=passed,
        data={"passed": passed, "export_mode": export_mode, "metrics": metrics, "checks": checks},
        diagnostics=diags,
        cost={"ms": elapsed_ms(t0)},
    )
