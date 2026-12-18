"""Tests for self-contained portable material packages (R5)."""

import json
from pathlib import Path
import shutil

import numpy as np
import trimesh

from lepa.compiler import compile_material
from lepa.document import SCHEMA_VERSION, validate_portable_package
from lepa.io_utils import linear_to_srgb, write_png_deterministic
from lepa.ledger import ingest_asset


def _make_synthetic_source(root: Path, asset_id: str, seed: int) -> Path:
    d = root / asset_id
    d.mkdir(parents=True, exist_ok=True)
    h, w = 64, 64
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.25, 0.75, size=(h, w)).astype(np.float32)
    alb = np.stack([f * 0.8, f * 0.7, f * 0.6], axis=-1)
    rgh = np.clip(0.25 + 0.5 * f, 0.05, 0.95)
    met = np.zeros((h, w), dtype=np.float32)
    hgt = f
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
        "licence": "owned",
        "ai_usage": "none",
        "generator": "tests.test_portability._make_synthetic_source",
        "seed": seed,
        "physical_size_m": [1.0, 1.0],
    }
    (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def test_portable_package_copy_delete_sources_rebake_byte_identical(tmp_path: Path):
    src_root = tmp_path / "orig_sources"
    a1 = _make_synthetic_source(src_root, "base_syn", 11)
    a2 = _make_synthetic_source(src_root, "top_syn", 22)
    ledger_path = tmp_path / "ledger.json"
    assert ingest_asset(a1, "synthetic", ledger_path)["ok"]
    assert ingest_asset(a2, "synthetic", ledger_path)["ok"]

    # Create original mesh in an external folder
    mesh_dir = tmp_path / "orig_mesh"
    mesh_dir.mkdir()
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    box.visual = trimesh.visual.TextureVisuals(
        uv=np.column_stack([box.vertices[:, 0] * 0.4 + 0.5, box.vertices[:, 1] * 0.4 + 0.5])
    )
    orig_mesh = mesh_dir / "cube.obj"
    box.export(orig_mesh)

    spec = {
        "schema_version": SCHEMA_VERSION,
        "name": "portable_mat",
        "physical_scale_m": 1.0,
        "parameters": {"resolution": 128, "uv_padding_px": 4, "has_uvs": True},
        "masks": {"world_up": {"primitive": "world_up"}},
        "layers": [
            {"source": "base_syn", "scale_m": 1.0, "hex_tiling": True, "mask": None},
            {
                "source": "top_syn",
                "scale_m": 0.5,
                "hex_tiling": True,
                "mask": {"primitive": "world_up", "levels": {"in_low": 0.2, "in_high": 0.8}},
            },
        ],
        "sources": {},
        "last_judge_report": None,
    }

    pkg_a = tmp_path / "pkg_a"
    r_a = compile_material(spec, pkg_a, ledger_path=ledger_path, mesh_path=orig_mesh)
    assert r_a["ok"] is True, r_a["diagnostics"]

    # Validate portability of pkg_a
    val_a = validate_portable_package(pkg_a)
    assert val_a["ok"] is True, val_a["diagnostics"]

    # Copy pkg_a to another directory, then delete original sources and original mesh
    pkg_b = tmp_path / "copied_elsewhere" / "pkg_b"
    shutil.copytree(pkg_a, pkg_b)
    shutil.rmtree(src_root)
    shutil.rmtree(mesh_dir)

    # Validate copied package
    val_b = validate_portable_package(pkg_b)
    assert val_b["ok"] is True, val_b["diagnostics"]

    # Re-bake from pkg_b into pkg_c and byte-compare
    spec_b = json.loads((pkg_b / "lepa.json").read_text(encoding="utf-8"))
    pkg_c = tmp_path / "pkg_c"
    r_c = compile_material(spec_b, pkg_c, ledger_path=ledger_path, package_dir=pkg_b)
    assert r_c["ok"] is True, r_c["diagnostics"]

    for rel in (
        "lepa.json",
        "portable_mat.mtlx",
        "textures/base_color.png",
        "textures/normal.png",
        "textures/roughness.png",
        "textures/metalness.png",
        "textures/height.png",
        "textures/ao.png",
        "masks/world_up.png",
    ):
        assert (pkg_a / rel).read_bytes() == (pkg_c / rel).read_bytes(), f"Mismatch for {rel}"
