"""Tests for Material Document schema, unknown-key rejection, MaterialX OpenPBR output, and determinism."""

from pathlib import Path
import json
import MaterialX as mx

from lepa.document import (
    SCHEMA_VERSION,
    build_openpbr_mtlx,
    load_material_spec,
    save_material_document,
    validate_material_spec,
)


def _sample_spec() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "weathered_plaster",
        "physical_scale_m": 2.0,
        "parameters": {
            "resolution": 512,
            "uv_padding_px": 8,
            "has_uvs": True,
        },
        "masks": {
            "ao": {"primitive": "ao", "samples": 16},
        },
        "layers": [
            {
                "source": "plaster_base",
                "tint": [1.0, 0.98, 0.95],
                "scale_m": 1.0,
                "rotation_deg": 0.0,
                "hex_tiling": True,
                "mask": None,
            }
        ],
        "sources": {
            "plaster_base": {
                "id": "plaster_base",
                "sha256": {"albedo.png": "a" * 64},
            }
        },
        "last_judge_report": None,
    }


def test_valid_spec_passes_validation():
    spec = _sample_spec()
    res = validate_material_spec(spec)
    assert res["ok"] is True
    assert res["diagnostics"] == []


def test_unknown_top_level_key_produces_diagnostic_and_no_output(tmp_path: Path):
    spec = _sample_spec()
    spec["mystery_field"] = 42
    out_dir = tmp_path / "out_unknown"
    res = save_material_document(spec, out_dir, maps={})
    assert res["ok"] is False
    assert any(d["code"] == "UNKNOWN_KEY" and "mystery_field" in d["path"] for d in res["diagnostics"])
    assert not out_dir.exists()


def test_unknown_nested_layer_key_rejected(tmp_path: Path):
    spec = _sample_spec()
    spec["layers"][0]["extra_flag"] = True
    out_dir = tmp_path / "out_nested"
    res = save_material_document(spec, out_dir, maps={})
    assert res["ok"] is False
    assert any(d["code"] == "UNKNOWN_KEY" and "layers[0].extra_flag" in d["path"] for d in res["diagnostics"])
    assert not out_dir.exists()


def test_unknown_source_key_rejected(tmp_path: Path):
    spec = _sample_spec()
    spec["sources"]["plaster_base"]["licence"] = "CC0-1.0"
    out_dir = tmp_path / "out_source_extra"
    res = save_material_document(spec, out_dir, maps={})
    assert res["ok"] is False
    assert any(d["code"] == "UNKNOWN_KEY" and "sources.plaster_base.licence" in d["path"] for d in res["diagnostics"])
    assert not out_dir.exists()


def test_missing_required_key_names_missing_field():
    spec = _sample_spec()
    del spec["physical_scale_m"]
    res = validate_material_spec(spec)
    assert res["ok"] is False
    assert any(d["code"] == "MISSING_KEY" and "physical_scale_m" in d["message"] for d in res["diagnostics"])


def test_mtlx_uses_openpbr_surface_and_validates(tmp_path: Path):
    spec = _sample_spec()
    mtlx_xml = build_openpbr_mtlx(
        spec,
        baked_maps={
            "base_color": "textures/base_color.png",
            "normal": "textures/normal.png",
            "roughness": "textures/roughness.png",
            "metalness": "textures/metalness.png",
            "height": "textures/height.png",
            "ao": "textures/ao.png",
        },
    )
    doc = mx.createDocument()
    stdlib = mx.createDocument()
    mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.getDefaultDataSearchPath(), stdlib)
    doc.importLibrary(stdlib)
    mx.readFromXmlString(doc, mtlx_xml)
    valid, msg = doc.validate()
    assert valid, f"MaterialX validation failed: {msg}"
    nodes = [n.getCategory() for n in doc.getNodes()]
    assert "open_pbr_surface" in nodes


def test_document_save_is_byte_identical(tmp_path: Path):
    spec = _sample_spec()
    d1 = tmp_path / "build1"
    d2 = tmp_path / "build2"
    r1 = save_material_document(spec, d1, maps={})
    r2 = save_material_document(spec, d2, maps={})
    assert r1["ok"] is True and r2["ok"] is True
    assert (d1 / "lepa.json").read_bytes() == (d2 / "lepa.json").read_bytes()
    assert (d1 / "weathered_plaster.mtlx").read_bytes() == (d2 / "weathered_plaster.mtlx").read_bytes()
    loaded = load_material_spec(d1 / "lepa.json")
    assert loaded["ok"] is True
    assert json.loads((d1 / "lepa.json").read_text())["schema_version"] == SCHEMA_VERSION
