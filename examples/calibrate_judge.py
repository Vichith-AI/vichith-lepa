"""Pre-registered judge calibration & evaluation on 20 real CC0 materials (10 Tune / 10 Test)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from lepa.compiler import compile_material
from lepa.document import SCHEMA_VERSION, save_material_document
from lepa.io_utils import linear_to_srgb, read_image_float, srgb_to_linear, write_png_deterministic
from lepa.judge import judge_material
from lepa.ledger import load_ledger

TUNE_IDS = [
    "blue_plaster_weathered",
    "rust_coarse_01",
    "asphalt_02",
    "red_brick_03",
    "wood_planks_grey",
    "Concrete049",
    "PavingStones152",
    "Asphalt033",
    "Bricks113A",
    "Bricks106A",
]

TEST_IDS = [
    "concrete_wall_008",
    "cobblestone_floor_04",
    "bark_willow",
    "corrugated_iron_02",
    "mossy_rock",
    "PavingStones153",
    "Bark016",
    "Ground111",
    "Planks040",
    "Bricks105",
]

FAULTS = [
    "clean",
    "baked_light",
    "tile_8x8",
    "tile_4x4",
    "half_offset_seam",
    "flat_roughness",
    "darkened_90",
    "normals_scaled_06",
    "no_ai_training",
]


def _load_calib_maps(entry: dict) -> dict[str, np.ndarray]:
    files = entry["files"]
    bc_srgb, _ = read_image_float(files["base_color"])
    h, w = bc_srgb.shape[:2]
    rgh_arr, _ = read_image_float(files["roughness"])
    nrm_arr, _ = read_image_float(files["normal"])
    ao_arr, _ = read_image_float(files["ao"]) if "ao" in files else (np.ones((h, w, 1), dtype=np.float32), {})
    met_arr, _ = read_image_float(files["metalness"]) if "metalness" in files else (np.zeros((h, w, 1), dtype=np.float32), {})
    hgt_arr, _ = read_image_float(files["height"]) if "height" in files else (np.full((h, w, 1), 0.5, dtype=np.float32), {})

    return {
        "base_color": bc_srgb[:, :, :3].astype(np.float32),
        "roughness": rgh_arr[:, :, 0].astype(np.float32),
        "normal": nrm_arr[:, :, :3].astype(np.float32),
        "ao": ao_arr[:, :, 0].astype(np.float32),
        "metalness": met_arr[:, :, 0].astype(np.float32),
        "height": hgt_arr[:, :, 0].astype(np.float32),
    }


def _apply_fault(maps: dict[str, np.ndarray], fault: str) -> dict[str, np.ndarray]:
    out = {k: v.copy() for k, v in maps.items()}
    h, w = out["base_color"].shape[:2]
    if fault == "clean":
        return out
    if fault == "baked_light":
        bc_lin = srgb_to_linear(out["base_color"])
        bc_baked = np.clip(bc_lin * (0.5 + 0.5 * out["ao"][..., None]), 0.0, 1.0)
        out["base_color"] = linear_to_srgb(bc_baked)
        return out
    if fault == "tile_8x8":
        sh, sw = max(1, h // 8), max(1, w // 8)
        sub = out["base_color"][::8, ::8, :][:sh, :sw, :]
        out["base_color"] = np.tile(sub, (8, 8, 1))[:h, :w, :]
        return out
    if fault == "tile_4x4":
        sh, sw = max(1, h // 4), max(1, w // 4)
        sub = out["base_color"][::4, ::4, :][:sh, :sw, :]
        out["base_color"] = np.tile(sub, (4, 4, 1))[:h, :w, :]
        return out
    if fault == "half_offset_seam":
        # Shift the right half vertically by H//2 -> plants a half-offset seam at x=W//2 and x=0
        bc = out["base_color"].copy()
        bc[:, w // 2 :, :] = np.roll(bc[:, w // 2 :, :], h // 2, axis=0)
        out["base_color"] = bc
        return out
    if fault == "flat_roughness":
        out["roughness"] = np.full_like(out["roughness"], float(np.mean(out["roughness"])))
        return out
    if fault == "darkened_90":
        bc_lin = srgb_to_linear(out["base_color"]) * 0.10
        out["base_color"] = linear_to_srgb(bc_lin)
        return out
    if fault == "normals_scaled_06":
        n_vec = (out["normal"] * 2.0 - 1.0) * 0.6
        out["normal"] = np.clip(n_vec * 0.5 + 0.5, 0.0, 1.0)
        return out
    if fault == "no_ai_training":
        return out
    raise ValueError(f"Unknown fault: {fault}")


EXPECTED_CODE = {
    "clean": None,
    "baked_light": "BAKED_LIGHT",
    "tile_8x8": "REPETITION_DETECTED",
    "tile_4x4": "REPETITION_DETECTED",
    "half_offset_seam": "TILING_SEAM",
    "flat_roughness": "FLAT_ROUGHNESS",
    "darkened_90": "ALBEDO_OUT_OF_RANGE",
    "normals_scaled_06": "NON_UNIT_NORMAL",
    "no_ai_training": "NO_AI_IN_TRAINING_EXPORT",
}


def eval_split(split_ids: list[str], ledger_path: Path, verbose: bool = False) -> dict:
    lres = load_ledger(ledger_path)
    assert lres["ok"], lres["diagnostics"]
    ledger_data = lres["data"]
    assets = ledger_data["assets"]

    results = {f: {"flagged": 0, "matched": 0, "total": len(split_ids), "details": []} for f in FAULTS}
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        noai_ledger = td_path / "ledger_noai.json"
        noai_data = json.loads(json.dumps(ledger_data))
        for sid in split_ids:
            noai_data["assets"][sid]["no_ai"] = True
        noai_ledger.write_text(json.dumps(noai_data), encoding="utf-8")

        for sid in split_ids:
            entry = assets[sid]
            base_maps = _load_calib_maps(entry)
            for fault in FAULTS:
                f_maps = _apply_fault(base_maps, fault)
                mdir = td_path / f"{sid}_{fault}"
                spec = {
                    "schema_version": SCHEMA_VERSION,
                    "name": f"{sid}_{fault}",
                    "physical_scale_m": float(entry["physical_size_m"][0]),
                    "parameters": {"resolution": int(base_maps["base_color"].shape[0]), "has_uvs": True},
                    "masks": {},
                    "layers": [{"source": sid, "scale_m": float(entry["physical_size_m"][0]), "mask": None}],
                    "sources": {sid: {"id": sid, "sha256": entry["sha256"]}},
                    "last_judge_report": None,
                }
                built = compile_material(spec, mdir, ledger_path=ledger_path)
                assert built["ok"], (sid, fault, built["diagnostics"])
                # Plant only the post-bake fault. The source bake (including source
                # colour decoding, normal normalization and PNG quantization) remains
                # the deterministic clean reference, not a second hand-written PNG.
                if fault != "clean":
                    from lepa.io_utils import write_png_deterministic
                    if fault in ("baked_light", "darkened_90"):
                        # Apply the specified linear-light operation to the actual clean
                        # bake, not to source-space sRGB pixels with different sampling.
                        clean_bc, _ = read_image_float(mdir / "textures/base_color.png")
                        clean_lin = srgb_to_linear(clean_bc[:, :, :3])
                        clean_ao, _ = read_image_float(mdir / "textures/ao.png")
                        if fault == "baked_light":
                            altered = clean_lin * (0.5 + 0.5 * clean_ao[:, :, :1])
                        else:
                            altered = clean_lin * 0.10
                        write_png_deterministic(mdir / "textures/base_color.png", linear_to_srgb(altered))
                    elif fault in ("tile_8x8", "tile_4x4", "half_offset_seam"):
                        write_png_deterministic(mdir / "textures/base_color.png", f_maps["base_color"])
                    if fault == "flat_roughness":
                        write_png_deterministic(mdir / "textures/roughness.png", f_maps["roughness"])
                    if fault == "normals_scaled_06":
                        write_png_deterministic(mdir / "textures/normal.png", f_maps["normal"])
                lp = noai_ledger if fault == "no_ai_training" else ledger_path
                mode = "training" if fault == "no_ai_training" else "standard"
                jres = judge_material(mdir, ledger_path=lp, export_mode=mode)
                flagged = not jres["ok"]
                codes = [d["code"] for d in jres["diagnostics"]]
                exp = EXPECTED_CODE[fault]
                matched = (not flagged) if exp is None else (exp in codes)
                if flagged:
                    results[fault]["flagged"] += 1
                if matched:
                    results[fault]["matched"] += 1
                results[fault]["details"].append(
                    {"id": sid, "flagged": flagged, "matched": matched, "codes": codes, "metrics": jres["data"]["metrics"]}
                )
                if verbose and not matched:
                    print(f"  MISS/FP [{fault}] {sid}: codes={codes} metrics={jres['data']['metrics']}")
                del f_maps, jres
                import gc
                gc.collect()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "test", "both"], default="tune")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--report", type=Path, default=None, help="Write complete per-material metrics and confusion table as JSON")
    args = parser.parse_args()

    ledger_path = Path(__file__).resolve().parent / "ledger.json"
    all_res = {}
    if args.split in ("tune", "both"):
        print("=== TUNE SPLIT (10 materials) ===")
        r_tune = eval_split(TUNE_IDS, ledger_path, verbose=args.verbose)
        all_res["tune"] = r_tune
        for f, d in r_tune.items():
            print(f"  {f:20s}: flagged={d['flagged']:2d}/{d['total']} matched={d['matched']:2d}/{d['total']}")
    if args.split in ("test", "both"):
        print("=== TEST SPLIT (10 materials) ===")
        r_test = eval_split(TEST_IDS, ledger_path, verbose=args.verbose)
        all_res["test"] = r_test
        for f, d in r_test.items():
            print(f"  {f:20s}: flagged={d['flagged']:2d}/{d['total']} matched={d['matched']:2d}/{d['total']}")
    if args.split == "both":
        print("=== COMBINED (20 materials) ===")
        for f in FAULTS:
            fl = all_res["tune"][f]["flagged"] + all_res["test"][f]["flagged"]
            mt = all_res["tune"][f]["matched"] + all_res["test"][f]["matched"]
            tot = all_res["tune"][f]["total"] + all_res["test"][f]["total"]
            print(f"  {f:20s}: flagged={fl:2d}/{tot} expected_match={mt:2d}/{tot}")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps({"tune_ids": TUNE_IDS, "test_ids": TEST_IDS, "results": all_res}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
