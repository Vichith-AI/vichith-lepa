"""End-to-end CLI tests verifying JSON envelope output across all subcommands."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import trimesh

from lepa.document import SCHEMA_VERSION
from lepa.io_utils import linear_to_srgb, write_png_deterministic


def _run_cli(args: list[str]) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, "-m", "lepa.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(proc.stdout)
    assert set(payload.keys()) == {"ok", "data", "diagnostics", "cost"}
    for d in payload["diagnostics"]:
        assert set(d.keys()) == {"code", "path", "message", "expected", "got", "fix"}
    return proc.returncode, payload


def _make_asset(root: Path, asset_id: str, licence: str = "CC0-1.0", ai_usage: str = "none") -> Path:
    d = root / asset_id
    d.mkdir(parents=True, exist_ok=True)
    h, w = 64, 64
    rng = np.random.default_rng(7)
    noise = rng.uniform(0.3, 0.7, size=(h, w)).astype(np.float32)
    alb = np.stack([noise * 0.8, noise * 0.7, noise * 0.6], axis=-1)
    rgh = np.clip(0.3 + 0.4 * noise, 0.05, 0.95)
    met = np.zeros((h, w), dtype=np.float32)
    hgt = noise
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    nrm[..., 0] = 0.5
    nrm[..., 1] = 0.5
    nrm[..., 2] = 1.0
    write_png_deterministic(d / "base_color.png", linear_to_srgb(alb))
    write_png_deterministic(d / "roughness.png", rgh)
    write_png_deterministic(d / "metalness.png", met)
    write_png_deterministic(d / "height.png", hgt)
    write_png_deterministic(d / "normal.png", nrm)
    meta = {
        "id": asset_id,
        "licence": licence,
        "ai_usage": ai_usage,
        "generator": "tests.test_cli._make_asset",
        "seed": 7,
        "physical_size_m": [1.0, 1.0],
    }
    if licence != "owned":
        meta["url"] = f"https://fab.com/listings/{asset_id}"
    (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def test_cli_full_pipeline_ingest_masks_build_judge_export(tmp_path: Path):
    ledger = tmp_path / "ledger.json"
    asset_dir = _make_asset(tmp_path / "assets", "cli_lime", licence="owned")

    rc, res = _run_cli(["ingest", str(asset_dir), "--source", "synthetic", "--ledger", str(ledger)])
    assert rc == 0 and res["ok"] is True

    # Export raw CC0 asset succeeds
    rc_exp, res_exp = _run_cli(["export-raw", "cli_lime", str(tmp_path / "raw_ok"), "--ledger", str(ledger)])
    assert rc_exp == 0 and res_exp["ok"] is True

    # User-fab raw export fails cleanly with JSON diagnostic
    fab_dir = _make_asset(tmp_path / "assets", "cli_fab", licence="Fab-Standard", ai_usage="none")
    rc_f, _ = _run_cli(["ingest", str(fab_dir), "--source", "user-fab", "--ledger", str(ledger)])
    assert rc_f == 0
    rc_fexp, res_fexp = _run_cli(["export-raw", "cli_fab", str(tmp_path / "raw_bad"), "--ledger", str(ledger)])
    assert rc_fexp == 1 and res_fexp["ok"] is False
    assert res_fexp["diagnostics"][0]["code"] == "REDISTRIBUTION_FORBIDDEN"

    # Masks CLI on simple UV box
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    box.visual = trimesh.visual.TextureVisuals(uv=np.column_stack([box.vertices[:, 0] * 0.5 + 0.5, box.vertices[:, 1] * 0.5 + 0.5]))
    mesh_path = tmp_path / "box.obj"
    box.export(mesh_path)
    rc_m, res_m = _run_cli(["masks", str(mesh_path), "--out", str(tmp_path / "masks"), "--resolution", "64", "--samples", "8"])
    assert rc_m == 0 and res_m["ok"] is True
    assert "ao" in res_m["data"]["files"]

    # Build CLI
    spec_path = tmp_path / "spec.json"
    spec = {
        "schema_version": SCHEMA_VERSION,
        "name": "cli_test_mat",
        "physical_scale_m": 1.0,
        "parameters": {"resolution": 128, "has_uvs": True},
        "masks": {},
        "layers": [{"source": "cli_lime", "scale_m": 1.0, "mask": None}],
        "sources": {},
        "last_judge_report": None,
    }
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    mat_out = tmp_path / "mat_out"
    rc_b, res_b = _run_cli(["build", str(spec_path), "--out", str(mat_out), "--ledger", str(ledger)])
    assert rc_b == 0 and res_b["ok"] is True

    # Judge CLI (note: uncorrelated stochastic noise on 64x64 passes clean or may check)
    rc_j, res_j = _run_cli(["judge", str(mat_out), "--ledger", str(ledger)])
    assert rc_j in (0, 1)
    assert "metrics" in res_j["data"]

    # Missing spec file returns JSON error envelope
    rc_err, res_err = _run_cli(["build", str(tmp_path / "missing.json"), "--out", str(tmp_path / "x")])
    assert rc_err == 1 and res_err["ok"] is False
    assert res_err["diagnostics"][0]["code"] == "MISSING_FILE"
