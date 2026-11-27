"""Tests for the deterministic material judge catching each planted fault individually and passing clean materials."""

import json
from pathlib import Path

import numpy as np

from lepa.document import SCHEMA_VERSION, save_material_document
from lepa.io_utils import linear_to_srgb, write_png_deterministic
from lepa.judge import judge_material
from lepa.ledger import ingest_asset


def _build_clean_material_dir(
    tmp_path: Path,
    name: str = "clean_mat",
    source_overrides: dict | None = None,
    ingest_source: str = "polyhaven",
    omit_from_ledger: bool = False,
) -> tuple[Path, Path]:
    asset_dir = tmp_path / "src_asset"
    asset_dir.mkdir(parents=True, exist_ok=True)
    h, w = 256, 256
    # Deterministic stochastic noise field (periodic, non-repeating 4x4, continuous at borders)
    rng = np.random.default_rng(1234)
    freq = np.fft.rfft2(rng.standard_normal((h, w)))
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    r2 = kx * kx + ky * ky
    filt = 1.0 / np.maximum(np.sqrt(r2), 1.0 / h) ** 1.1
    filt[0, 0] = 0.0
    field = np.fft.irfft2(freq * filt, s=(h, w)).astype(np.float32)
    field = (field - field.min()) / max(field.max() - field.min(), 1e-6)

    # Second uncorrelated field for roughness
    freq2 = np.fft.rfft2(rng.standard_normal((h, w)))
    field2 = np.fft.irfft2(freq2 * filt, s=(h, w)).astype(np.float32)
    field2 = (field2 - field2.min()) / max(field2.max() - field2.min(), 1e-6)

    albedo_lin = np.stack(
        [0.25 + 0.30 * field, 0.22 + 0.25 * field, 0.18 + 0.20 * field],
        axis=-1,
    ).astype(np.float32)
    rough = (0.35 + 0.35 * field2).astype(np.float32)  # std ~ 0.08 > 0.03
    metal = np.zeros((h, w), dtype=np.float32)
    height = field.astype(np.float32)
    # Varying AO uncorrelated with albedo_lin
    freq3 = np.fft.rfft2(rng.standard_normal((h, w)))
    field3 = np.fft.irfft2(freq3 * filt, s=(h, w)).astype(np.float32)
    field3 = (field3 - field3.min()) / max(field3.max() - field3.min(), 1e-6)
    ao = (0.6 + 0.4 * field3).astype(np.float32)

    nx = 0.12 * (field - 0.5)
    ny = 0.12 * (field2 - 0.5)
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
    normal = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1).astype(np.float32)

    write_png_deterministic(asset_dir / "base_color.png", linear_to_srgb(albedo_lin))
    write_png_deterministic(asset_dir / "roughness.png", rough)
    meta = {
        "id": "clean_src",
        "url": "https://polyhaven.com/a/clean_src",
        "licence": "CC0-1.0",
        "ai_usage": "none",
        "acquisition_date": "2026-11-27",
        "physical_size_m": [1.0, 1.0],
    }
    if source_overrides:
        meta.update(source_overrides)
    (asset_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    ledger_path = tmp_path / "ledger.json"
    if not omit_from_ledger:
        ing = ingest_asset(asset_dir, source=ingest_source, ledger_path=ledger_path)
        assert ing["ok"] is True
        src_record = ing["data"]["asset"]
        # Strip internal keys not in lepa.json schema
        src_doc = {k: v for k, v in src_record.items() if k != "folder"}
    else:
        src_doc = {k: v for k, v in meta.items()}

    mat_dir = tmp_path / name
    spec = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "physical_scale_m": 1.0,
        "parameters": {"resolution": 256, "has_uvs": True},
        "masks": {},
        "layers": [{"source": "clean_src", "scale_m": 1.0, "mask": None}],
        "sources": {"clean_src": src_doc},
        "last_judge_report": None,
    }
    maps = {
        "base_color": linear_to_srgb(albedo_lin),
        "roughness": rough,
        "metalness": metal,
        "height": height,
        "ao": ao,
        "normal": normal,
    }
    save_material_document(spec, mat_dir, maps=maps)
    return mat_dir, ledger_path


def test_judge_passes_clean_material(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is True, res["diagnostics"]
    assert res["data"]["passed"] is True
    assert res["diagnostics"] == []


def test_judge_catches_baked_light(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    ao_img, _ = __import__("lepa.io_utils", fromlist=["read_image_float"]).read_image_float(mat_dir / "textures/ao.png")
    ao_gray = ao_img[:, :, 0]
    # Multiply base_color directly by AO -> strong baked-light correlation
    bc_srgb, _ = __import__("lepa.io_utils", fromlist=["read_image_float"]).read_image_float(mat_dir / "textures/base_color.png")
    from lepa.io_utils import srgb_to_linear

    bc_lin = srgb_to_linear(bc_srgb[:, :, :3]) * (0.3 + 0.7 * ao_gray[:, :, None])
    write_png_deterministic(mat_dir / "textures/base_color.png", linear_to_srgb(bc_lin))

    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "BAKED_LIGHT" for d in res["diagnostics"])


def test_judge_catches_clamped_flat_roughness(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    write_png_deterministic(mat_dir / "textures/roughness.png", np.full((256, 256), 0.5, dtype=np.float32))
    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "FLAT_ROUGHNESS" for d in res["diagnostics"])


def test_judge_catches_tiling_seam(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    from lepa.io_utils import read_image_float

    bc, _ = read_image_float(mat_dir / "textures/base_color.png")
    # Introduce sharp luminance step across U border (col 0 vs col -1)
    bc[:, :10, :3] = np.clip(bc[:, :10, :3] + 0.35, 0.0, 0.9)
    bc[:, -10:, :3] = np.clip(bc[:, -10:, :3] - 0.25, 0.05, 0.9)
    write_png_deterministic(mat_dir / "textures/base_color.png", bc[:, :, :3])

    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "TILING_SEAM" for d in res["diagnostics"])


def test_judge_catches_repeating_tile(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    from lepa.io_utils import read_image_float

    bc, _ = read_image_float(mat_dir / "textures/base_color.png")
    # Tile a 64x64 patch 4x4 into 256x256
    tile = bc[:64, :64, :3].copy()
    # Smooth border within 64x64 patch so tiling_seam doesn't fire, only repetition
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    pat = 0.45 + 0.15 * np.sin(2 * np.pi * xx / 64.0) * np.cos(2 * np.pi * yy / 64.0)
    tile = np.stack([pat, pat * 0.9, pat * 0.8], axis=-1).astype(np.float32)
    rep = np.tile(tile, (4, 4, 1))
    write_png_deterministic(mat_dir / "textures/base_color.png", rep)

    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "REPETITION_DETECTED" for d in res["diagnostics"])


def test_judge_catches_out_of_range_albedo(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    # Plant 10% pixels with linear albedo > 0.90 (0.96 linear -> ~0.982 sRGB)
    from lepa.io_utils import read_image_float

    bc, _ = read_image_float(mat_dir / "textures/base_color.png")
    bc[:32, :, :3] = 0.99
    write_png_deterministic(mat_dir / "textures/base_color.png", bc[:, :, :3])

    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "ALBEDO_OUT_OF_RANGE" for d in res["diagnostics"])


def test_judge_catches_non_unit_normal(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    # Plant invalid normal (0.5, 0.5, 0.5) -> decoded (0, 0, 0) length 0
    bad_nrm = np.full((256, 256, 3), 0.5, dtype=np.float32)
    write_png_deterministic(mat_dir / "textures/normal.png", bad_nrm)

    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "NON_UNIT_NORMAL" for d in res["diagnostics"])


def test_judge_catches_missing_licence_and_provenance_gap(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path, omit_from_ledger=True)
    # Also drop licence from lepa.json source
    spec = json.loads((mat_dir / "lepa.json").read_text(encoding="utf-8"))
    del spec["sources"]["clean_src"]["licence"]
    (mat_dir / "lepa.json").write_text(json.dumps(spec), encoding="utf-8")

    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    codes = {d["code"] for d in res["diagnostics"]}
    assert "PROVENANCE_GAP" in codes or "MISSING_LEDGER" in codes
    assert "MISSING_LICENCE" in codes


def test_judge_catches_noai_source_in_training_export(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(
        tmp_path,
        source_overrides={"ai_usage": "no-ai"},
        ingest_source="polyhaven",
    )
    res_std = judge_material(mat_dir, ledger_path=ledger_path, export_mode="standard")
    assert res_std["ok"] is True

    res_train = judge_material(mat_dir, ledger_path=ledger_path, export_mode="training")
    assert res_train["ok"] is False
    assert any(d["code"] == "NO_AI_IN_TRAINING_EXPORT" for d in res_train["diagnostics"])
