"""Tests for layer compiler, 4K baking, determinism, missing-asset diagnostics, and CLI JSON."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from lepa.compiler import compile_material
from lepa.document import SCHEMA_VERSION
from lepa.io_utils import linear_to_srgb, read_image_float, write_png_deterministic
from lepa.ledger import ingest_asset


def _create_cc0_asset(root: Path, asset_id: str, rgb_lin: tuple[float, float, float], rough_base: float, metal: float = 0.0) -> Path:
    d = root / asset_id
    d.mkdir(parents=True, exist_ok=True)
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Organic variation so tile isn't flat or repeating
    var = 0.05 * np.sin(2 * np.pi * xx / w) * np.cos(2 * np.pi * yy / h) + 0.03 * np.sin(2 * np.pi * (2 * xx + yy) / w)
    albedo = np.stack(
        [
            np.clip(rgb_lin[0] + var, 0.05, 0.85),
            np.clip(rgb_lin[1] + 0.8 * var, 0.05, 0.85),
            np.clip(rgb_lin[2] + 0.6 * var, 0.05, 0.85),
        ],
        axis=-1,
    ).astype(np.float32)
    rough = np.clip(rough_base + 0.08 * np.sin(2 * np.pi * xx / w) + 0.05 * np.cos(2 * np.pi * yy / h), 0.05, 0.95).astype(np.float32)
    met = np.full((h, w), metal, dtype=np.float32)
    hgt = np.clip(0.5 + 0.25 * np.sin(2 * np.pi * xx / w) * np.cos(2 * np.pi * yy / h), 0.0, 1.0).astype(np.float32)
    # Unit normal map with gentle perturbation
    nx = 0.15 * np.cos(2 * np.pi * xx / w)
    ny = 0.15 * np.sin(2 * np.pi * yy / h)
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
    nrm = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1).astype(np.float32)

    write_png_deterministic(d / "base_color.png", linear_to_srgb(albedo))
    write_png_deterministic(d / "roughness.png", rough)
    write_png_deterministic(d / "metalness.png", met)
    write_png_deterministic(d / "height.png", hgt)
    write_png_deterministic(d / "normal.png", nrm)

    meta = {
        "id": asset_id,
        "licence": "owned",
        "ai_usage": "none",
        "generator": "tests.test_compiler._create_cc0_asset",
        "seed": 17,
        "acquisition_date": "2026-11-27",
        "physical_size_m": [1.0, 1.0],
    }
    (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def test_compile_material_produces_all_maps_and_is_byte_identical(tmp_path: Path):
    ledger_path = tmp_path / "ledger.json"
    a1 = _create_cc0_asset(tmp_path / "assets", "base_stone", (0.4, 0.35, 0.3), 0.65)
    a2 = _create_cc0_asset(tmp_path / "assets", "top_moss", (0.15, 0.35, 0.12), 0.80)
    assert ingest_asset(a1, "synthetic", ledger_path)["ok"]
    assert ingest_asset(a2, "synthetic", ledger_path)["ok"]

    spec = {
        "schema_version": SCHEMA_VERSION,
        "name": "mossy_stone",
        "physical_scale_m": 2.0,
        "parameters": {"resolution": 256, "uv_padding_px": 4, "has_uvs": True},
        "masks": {},
        "layers": [
            {
                "source": "base_stone",
                "tint": [1.0, 1.0, 1.0],
                "scale_m": 1.0,
                "rotation_deg": 15.0,
                "hex_tiling": True,
                "mask": None,
            },
            {
                "source": "top_moss",
                "tint": [0.95, 1.0, 0.95],
                "scale_m": 0.5,
                "rotation_deg": 0.0,
                "hex_tiling": True,
                "mask": {
                    "primitive": "constant",
                    "invert": False,
                    "levels": {"in_low": 0.2, "in_high": 0.8, "gamma": 1.0, "out_low": 0.0, "out_high": 0.7},
                    "noise_breakup": {"amount": 0.25, "scale": 4.0, "octaves": 3, "seed": 7},
                },
            },
        ],
        "sources": {},
        "last_judge_report": None,
    }

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    r1 = compile_material(spec, out1, ledger_path=ledger_path)
    r2 = compile_material(spec, out2, ledger_path=ledger_path)
    assert r1["ok"] is True, r1["diagnostics"]
    assert r2["ok"] is True, r2["diagnostics"]

    for fname in (
        "lepa.json",
        "mossy_stone.mtlx",
        "textures/base_color.png",
        "textures/normal.png",
        "textures/roughness.png",
        "textures/metalness.png",
        "textures/height.png",
        "textures/ao.png",
    ):
        assert (out1 / fname).exists(), f"Missing {fname}"
        assert (out1 / fname).read_bytes() == (out2 / fname).read_bytes(), f"Non-deterministic {fname}"

    nrm, _ = read_image_float(out1 / "textures/normal.png")
    vec = nrm[:, :, :3] * 2.0 - 1.0
    lengths = np.linalg.norm(vec, axis=-1)
    assert np.all(np.abs(lengths - 1.0) < 0.03)


def test_compile_missing_asset_returns_diagnostic_and_no_output(tmp_path: Path):
    ledger_path = tmp_path / "ledger.json"
    a1 = _create_cc0_asset(tmp_path / "assets", "present_stone", (0.4, 0.4, 0.4), 0.5)
    ingest_asset(a1, "synthetic", ledger_path)

    spec = {
        "schema_version": SCHEMA_VERSION,
        "name": "bad_mat",
        "physical_scale_m": 1.0,
        "parameters": {"resolution": 128},
        "masks": {},
        "layers": [{"source": "missing_asset_xyz", "scale_m": 1.0, "mask": None}],
        "sources": {},
        "last_judge_report": None,
    }
    out_dir = tmp_path / "no_out"
    res = compile_material(spec, out_dir, ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "MISSING_ASSET" and "missing_asset_xyz" in d["message"] for d in res["diagnostics"])
    assert not out_dir.exists()


def test_cli_returns_json_envelope(tmp_path: Path):
    a1 = _create_cc0_asset(tmp_path / "assets", "cli_stone", (0.4, 0.38, 0.35), 0.6)
    ledger_path = tmp_path / "ledger.json"
    proc = subprocess.run(
        [sys.executable, "-m", "lepa.cli", "ingest", str(a1), "--source", "synthetic", "--ledger", str(ledger_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert set(payload.keys()) == {"ok", "data", "diagnostics", "cost"}
    assert payload["ok"] is True
    assert payload["data"]["asset"]["id"] == "cli_stone"
