"""Tests for the deterministic material judge catching each planted fault individually and passing clean materials."""

import json
from pathlib import Path

import numpy as np

from lepa.compiler import compile_material
from lepa.document import SCHEMA_VERSION, save_material_document
from lepa.io_utils import linear_to_srgb, write_png_deterministic
from lepa.judge import judge_material
from lepa.ledger import ingest_asset


def _build_clean_material_dir(
    tmp_path: Path,
    name: str = "clean_mat",
    source_overrides: dict | None = None,
    ingest_source: str = "synthetic",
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
    write_png_deterministic(asset_dir / "metalness.png", metal)
    write_png_deterministic(asset_dir / "height.png", height)
    write_png_deterministic(asset_dir / "ao.png", ao)
    write_png_deterministic(asset_dir / "normal.png", normal)
    meta = {
        "id": "clean_src",
        "licence": "owned",
        "ai_usage": "none",
        "generator": "tests.test_judge._build_clean_material_dir",
        "seed": 1234,
        "acquisition_date": "2026-11-27",
        "physical_size_m": [1.0, 1.0],
    }
    if source_overrides:
        meta.update(source_overrides)
    (asset_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    ledger_path = tmp_path / "ledger.json"
    if not omit_from_ledger:
        ing = ingest_asset(asset_dir, source=ingest_source, ledger_path=ledger_path)
        assert ing["ok"] is True, ing["diagnostics"]
        src_record = ing["data"]["asset"]
        src_doc = {"id": src_record["id"], "sha256": src_record["sha256"]}
    else:
        src_doc = {"id": "clean_src", "sha256": {"base_color.png": "0" * 64}}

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
    if omit_from_ledger:
        save_material_document(spec, mat_dir, maps=maps)
    else:
        built = compile_material(spec, mat_dir, ledger_path=ledger_path)
        assert built["ok"], built["diagnostics"]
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

    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    codes = {d["code"] for d in res["diagnostics"]}
    assert "PROVENANCE_GAP" in codes or "MISSING_LEDGER" in codes


def test_judge_catches_sha256_mismatch_against_ledger(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    spec = json.loads((mat_dir / "lepa.json").read_text(encoding="utf-8"))
    spec["sources"]["clean_src"]["sha256"]["base_color.png"] = "f" * 64
    (mat_dir / "lepa.json").write_text(json.dumps(spec), encoding="utf-8")

    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "PROVENANCE_SHA256_MISMATCH" for d in res["diagnostics"])


def test_judge_catches_noai_source_in_training_export(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(
        tmp_path,
        source_overrides={"ai_usage": "no-ai"},
        ingest_source="synthetic",
    )
    res_std = judge_material(mat_dir, ledger_path=ledger_path, export_mode="standard")
    assert res_std["ok"] is True

    res_train = judge_material(mat_dir, ledger_path=ledger_path, export_mode="training")
    assert res_train["ok"] is False
    assert any(d["code"] == "NO_AI_IN_TRAINING_EXPORT" for d in res_train["diagnostics"])


def test_judge_mild_ao_baked_light_uses_supplied_ao_reference(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    from lepa.io_utils import read_image_float, srgb_to_linear

    bc, _ = read_image_float(mat_dir / "textures/base_color.png")
    ao, _ = read_image_float(mat_dir / "textures/ao.png")
    mild = srgb_to_linear(bc[:, :, :3]) * (0.5 + 0.5 * ao[:, :, :1])
    write_png_deterministic(mat_dir / "textures/base_color.png", linear_to_srgb(mild))
    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert any(d["code"] == "BAKED_LIGHT" for d in res["diagnostics"]), res["data"]


def test_judge_allows_low_variation_roughness_and_soft_normals(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    from lepa.io_utils import read_image_float

    rough, _ = read_image_float(mat_dir / "textures/roughness.png")
    varied = np.linspace(0.40, 0.42, 256, dtype=np.float32)[:, None]
    write_png_deterministic(mat_dir / "textures/roughness.png", np.broadcast_to(varied, rough.shape[:2]))
    normal, _ = read_image_float(mat_dir / "textures/normal.png")
    softened = np.clip((normal[:, :, :3] * 2.0 - 1.0) * 0.85 * 0.5 + 0.5, 0.0, 1.0)
    write_png_deterministic(mat_dir / "textures/normal.png", softened)
    res = judge_material(mat_dir, ledger_path=ledger_path)
    codes = {d["code"] for d in res["diagnostics"]}
    assert "FLAT_ROUGHNESS" not in codes
    assert "NON_UNIT_NORMAL" not in codes


def test_judge_darkened_albedo_detects_global_exposure_loss(tmp_path: Path):
    mat_dir, ledger_path = _build_clean_material_dir(tmp_path)
    from lepa.io_utils import read_image_float, srgb_to_linear

    bc, _ = read_image_float(mat_dir / "textures/base_color.png")
    dark = srgb_to_linear(bc[:, :, :3]) * 0.10
    write_png_deterministic(mat_dir / "textures/base_color.png", linear_to_srgb(dark))
    res = judge_material(mat_dir, ledger_path=ledger_path)
    assert any(d["code"] == "ALBEDO_OUT_OF_RANGE" for d in res["diagnostics"])
