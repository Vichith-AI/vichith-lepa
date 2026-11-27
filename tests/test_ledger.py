"""Tests for the Library Ledger: ingest, validation, redistribution enforcement, raw export."""

import json
from pathlib import Path
import numpy as np

from lepa.io_utils import write_png_deterministic
from lepa.ledger import export_raw_asset, ingest_asset, load_ledger


def _make_asset_folder(base: Path, meta: dict | None = None) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    arr = np.full((64, 64, 3), 0.5, dtype=np.float32)
    write_png_deterministic(base / "base_color.png", arr)
    write_png_deterministic(base / "roughness.png", np.full((64, 64, 1), 0.6, dtype=np.float32))
    if meta is not None:
        (base / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return base


def test_ingest_cc0_polyhaven_records_all_fields(tmp_path: Path):
    asset_dir = _make_asset_folder(
        tmp_path / "plaster_01",
        {
            "id": "plaster_01",
            "url": "https://polyhaven.com/a/plaster_01",
            "licence": "CC0-1.0",
            "ai_usage": "none",
            "acquisition_date": "2026-11-27",
            "physical_size_m": [1.0, 1.0],
        },
    )
    ledger_path = tmp_path / "ledger.json"
    res = ingest_asset(asset_dir, source="polyhaven", ledger_path=ledger_path)
    assert res["ok"] is True
    entry = res["data"]["asset"]
    assert entry["id"] == "plaster_01"
    assert entry["source"] == "polyhaven"
    assert entry["licence"] == "CC0-1.0"
    assert entry["redistribute"] is True
    assert entry["no_ai"] is False
    assert entry["resolution"] == [64, 64]
    assert "base_color.png" in entry["sha256"]
    assert len(entry["sha256"]["base_color.png"]) == 64

    loaded = load_ledger(ledger_path)
    assert loaded["ok"] is True
    assert "plaster_01" in loaded["data"]["assets"]


def test_ingest_missing_licence_is_refused(tmp_path: Path):
    asset_dir = _make_asset_folder(
        tmp_path / "no_lic",
        {
            "id": "no_lic",
            "url": "https://example.com/no_lic",
            "ai_usage": "none",
            "physical_size_m": [1.0, 1.0],
        },
    )
    ledger_path = tmp_path / "ledger.json"
    res = ingest_asset(asset_dir, source="ambientcg", ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "MISSING_LICENCE" for d in res["diagnostics"])
    assert not ledger_path.exists()


def test_ingest_user_fab_missing_ai_flag_is_refused(tmp_path: Path):
    asset_dir = _make_asset_folder(
        tmp_path / "fab_brick",
        {
            "id": "fab_brick",
            "url": "https://fab.com/listings/brick",
            "licence": "Fab-Standard",
            "physical_size_m": [2.0, 2.0],
        },
    )
    ledger_path = tmp_path / "ledger.json"
    res = ingest_asset(asset_dir, source="user-fab", ledger_path=ledger_path)
    assert res["ok"] is False
    assert any(d["code"] == "MISSING_AI_FLAG" for d in res["diagnostics"])
    assert not ledger_path.exists()


def test_user_fab_marked_non_redistributable_and_raw_export_refused(tmp_path: Path):
    asset_dir = _make_asset_folder(
        tmp_path / "fab_stone",
        {
            "id": "fab_stone",
            "url": "https://fab.com/listings/stone",
            "licence": "Fab-Standard",
            "ai_usage": "none",
            "physical_size_m": [2.0, 2.0],
        },
    )
    ledger_path = tmp_path / "ledger.json"
    res = ingest_asset(asset_dir, source="user-fab", ledger_path=ledger_path)
    assert res["ok"] is True
    assert res["data"]["asset"]["redistribute"] is False

    export_dir = tmp_path / "raw_export"
    exp = export_raw_asset("fab_stone", export_dir, ledger_path=ledger_path)
    assert exp["ok"] is False
    assert any(d["code"] == "REDISTRIBUTION_FORBIDDEN" for d in exp["diagnostics"])
    assert not export_dir.exists()


def test_cc0_asset_raw_export_succeeds(tmp_path: Path):
    asset_dir = _make_asset_folder(
        tmp_path / "cc0_metal",
        {
            "id": "cc0_metal",
            "url": "https://ambientcg.com/a/Metal001",
            "licence": "CC0-1.0",
            "ai_usage": "none",
            "physical_size_m": [1.0, 1.0],
        },
    )
    ledger_path = tmp_path / "ledger.json"
    ingest_asset(asset_dir, source="ambientcg", ledger_path=ledger_path)

    export_dir = tmp_path / "raw_export"
    exp = export_raw_asset("cc0_metal", export_dir, ledger_path=ledger_path)
    assert exp["ok"] is True
    assert (export_dir / "base_color.png").exists()
