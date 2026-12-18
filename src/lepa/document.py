"""Material document schema validation, canonical JSON, and MaterialX OpenPBR serialization."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import MaterialX as mx

from lepa.diagnostics import Diagnostic, make_response
from lepa.io_utils import elapsed_ms, write_png_deterministic

SCHEMA_VERSION = "1.0.0"

_TOP_LEVEL_REQUIRED = {
    "schema_version",
    "name",
    "physical_scale_m",
    "layers",
    "masks",
    "parameters",
    "sources",
    "last_judge_report",
}
_TOP_LEVEL_ALLOWED = set(_TOP_LEVEL_REQUIRED)

_PARAM_ALLOWED = {"resolution", "uv_padding_px", "has_uvs", "mesh_path", "export_mode", "up_axis"}
_LAYER_REQUIRED = {"source", "scale_m"}
_LAYER_ALLOWED = {"source", "tint", "scale_m", "rotation_deg", "hex_tiling", "mask", "name"}
_LAYER_MASK_ALLOWED = {"primitive", "invert", "levels", "noise_breakup"}
_LEVELS_ALLOWED = {"in_low", "in_high", "gamma", "out_low", "out_high"}
_NOISE_ALLOWED = {"amount", "scale", "octaves", "seed"}
_MASK_DEF_ALLOWED = {"primitive", "samples", "ray_length_m", "edge_angle_deg", "edge_radius_m", "up_axis"}
_SOURCE_ALLOWED = {"id", "sha256"}
_SOURCE_REQUIRED = {"id", "sha256"}
_JUDGE_ALLOWED = {"passed", "metrics", "checks", "export_mode", "diagnostics"}
_MASK_PRIMITIVES = {
    "ao",
    "convex_curvature",
    "concave_curvature",
    "world_up",
    "height",
    "distance_to_edges",
    "cavity",
    "constant",
}


def _check_dict_keys(
    obj: Any,
    path: str,
    allowed: set[str],
    required: set[str] | None,
    diags: list[Diagnostic],
) -> bool:
    if not isinstance(obj, dict):
        diags.append(
            Diagnostic(
                code="INVALID_TYPE",
                path=path,
                message=f"Expected object at '{path}', got {type(obj).__name__}.",
                expected="object (dict)",
                got=type(obj).__name__,
                fix=f"Provide a JSON object for '{path}'.",
            )
        )
        return False

    ok = True
    for k in sorted(obj.keys()):
        if k not in allowed:
            ok = False
            diags.append(
                Diagnostic(
                    code="UNKNOWN_KEY",
                    path=f"{path}.{k}" if path else k,
                    message=f"Unknown key '{k}' at '{path or 'root'}'.",
                    expected=f"one of {sorted(allowed)}",
                    got=k,
                    fix=f"Remove unknown key '{k}' or move it to a valid field.",
                )
            )
    if required:
        for req in sorted(required):
            if req not in obj:
                ok = False
                diags.append(
                    Diagnostic(
                        code="MISSING_KEY",
                        path=f"{path}.{req}" if path else req,
                        message=f"Missing required key '{req}' at '{path or 'root'}'.",
                        expected=req,
                        got="<missing>",
                        fix=f"Add required key '{req}'.",
                    )
                )
    return ok


def validate_material_spec(spec: Any) -> dict[str, Any]:
    """Validate a Lepa material specification strictly against schema v1.0.0."""
    t0 = time.perf_counter()
    diags: list[Diagnostic] = []

    if not _check_dict_keys(spec, "", _TOP_LEVEL_ALLOWED, _TOP_LEVEL_REQUIRED, diags):
        return make_response(ok=False, data=None, diagnostics=diags, cost={"ms": elapsed_ms(t0)})

    if spec["schema_version"] != SCHEMA_VERSION:
        diags.append(
            Diagnostic(
                code="UNSUPPORTED_SCHEMA_VERSION",
                path="schema_version",
                message=f"Unsupported schema_version '{spec['schema_version']}'.",
                expected=SCHEMA_VERSION,
                got=str(spec["schema_version"]),
                fix=f"Set schema_version to '{SCHEMA_VERSION}'.",
            )
        )

    if not isinstance(spec["name"], str) or not spec["name"].strip():
        diags.append(
            Diagnostic(
                code="INVALID_VALUE",
                path="name",
                message="Material 'name' must be a non-empty string.",
                expected="non-empty string",
                got=repr(spec["name"]),
                fix="Provide a non-empty material name.",
            )
        )

    ps = spec["physical_scale_m"]
    if not isinstance(ps, (int, float)) or isinstance(ps, bool) or ps <= 0:
        diags.append(
            Diagnostic(
                code="INVALID_VALUE",
                path="physical_scale_m",
                message="Material 'physical_scale_m' must be a positive number in metres.",
                expected="number > 0",
                got=repr(ps),
                fix="Set physical_scale_m to a positive value in metres (e.g., 1.0).",
            )
        )

    _check_dict_keys(spec["parameters"], "parameters", _PARAM_ALLOWED, None, diags)

    if not isinstance(spec["masks"], dict):
        diags.append(
            Diagnostic(
                code="INVALID_TYPE",
                path="masks",
                message="'masks' must be an object mapping mask names to mask definitions.",
                expected="object (dict)",
                got=type(spec["masks"]).__name__,
                fix="Provide a dictionary of mask definitions.",
            )
        )
    else:
        for mname, mdef in sorted(spec["masks"].items()):
            _check_dict_keys(mdef, f"masks.{mname}", _MASK_DEF_ALLOWED, {"primitive"}, diags)
            if isinstance(mdef, dict) and "primitive" in mdef and mdef["primitive"] not in _MASK_PRIMITIVES:
                diags.append(
                    Diagnostic(
                        code="INVALID_VALUE",
                        path=f"masks.{mname}.primitive",
                        message=f"Unknown mask primitive '{mdef['primitive']}'.",
                        expected=str(sorted(_MASK_PRIMITIVES)),
                        got=str(mdef["primitive"]),
                        fix="Use a supported mesh mask primitive.",
                    )
                )

    if not isinstance(spec["layers"], list) or len(spec["layers"]) == 0:
        diags.append(
            Diagnostic(
                code="INVALID_VALUE",
                path="layers",
                message="'layers' must be a non-empty list of material layers.",
                expected="non-empty list",
                got=repr(spec["layers"]),
                fix="Add at least one layer to 'layers'.",
            )
        )
    else:
        for idx, layer in enumerate(spec["layers"]):
            lp = f"layers[{idx}]"
            if not _check_dict_keys(layer, lp, _LAYER_ALLOWED, _LAYER_REQUIRED, diags):
                continue
            if not isinstance(layer["scale_m"], (int, float)) or isinstance(layer["scale_m"], bool) or layer["scale_m"] <= 0:
                diags.append(
                    Diagnostic(
                        code="INVALID_VALUE",
                        path=f"{lp}.scale_m",
                        message=f"Layer {idx} 'scale_m' must be > 0.",
                        expected="number > 0",
                        got=repr(layer["scale_m"]),
                        fix="Set scale_m to a positive tile size in metres.",
                    )
                )
            if "tint" in layer and layer["tint"] is not None:
                t = layer["tint"]
                if not (isinstance(t, list) and len(t) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in t)):
                    diags.append(
                        Diagnostic(
                            code="INVALID_VALUE",
                            path=f"{lp}.tint",
                            message=f"Layer {idx} 'tint' must be a 3-element RGB list.",
                            expected="[r, g, b]",
                            got=repr(t),
                            fix="Set tint to [1.0, 1.0, 1.0] or a 3-element float list.",
                        )
                    )
            mask_cfg = layer.get("mask")
            if mask_cfg is not None:
                if _check_dict_keys(mask_cfg, f"{lp}.mask", _LAYER_MASK_ALLOWED, {"primitive"}, diags):
                    prim = mask_cfg.get("primitive")
                    if prim not in _MASK_PRIMITIVES:
                        diags.append(
                            Diagnostic(
                                code="INVALID_VALUE",
                                path=f"{lp}.mask.primitive",
                                message=f"Unknown layer mask primitive '{prim}'.",
                                expected=str(sorted(_MASK_PRIMITIVES)),
                                got=str(prim),
                                fix="Select a valid mask primitive.",
                            )
                        )
                    if "levels" in mask_cfg and mask_cfg["levels"] is not None:
                        _check_dict_keys(mask_cfg["levels"], f"{lp}.mask.levels", _LEVELS_ALLOWED, None, diags)
                    if "noise_breakup" in mask_cfg and mask_cfg["noise_breakup"] is not None:
                        _check_dict_keys(mask_cfg["noise_breakup"], f"{lp}.mask.noise_breakup", _NOISE_ALLOWED, None, diags)

    if not isinstance(spec["sources"], dict):
        diags.append(
            Diagnostic(
                code="INVALID_TYPE",
                path="sources",
                message="'sources' must be an object mapping asset id to provenance metadata.",
                expected="object (dict)",
                got=type(spec["sources"]).__name__,
                fix="Provide a dictionary of source provenance records.",
            )
        )
    else:
        for sid, srec in sorted(spec["sources"].items()):
            if _check_dict_keys(srec, f"sources.{sid}", _SOURCE_ALLOWED, _SOURCE_REQUIRED, diags):
                if srec.get("id") != sid:
                    diags.append(
                        Diagnostic(
                            code="INVALID_VALUE",
                            path=f"sources.{sid}.id",
                            message=f"Source key '{sid}' does not match source.id '{srec.get('id')}'.",
                            expected=sid,
                            got=repr(srec.get("id")),
                            fix=f"Set sources.{sid}.id to '{sid}'.",
                        )
                    )
                if not isinstance(srec.get("sha256"), (dict, str)) or not srec.get("sha256"):
                    diags.append(
                        Diagnostic(
                            code="INVALID_VALUE",
                            path=f"sources.{sid}.sha256",
                            message=f"Source '{sid}' must have non-empty sha256 provenance.",
                            expected="non-empty sha256 map or digest",
                            got=repr(srec.get("sha256")),
                            fix="Compile via ledger so sha256 digests are recorded.",
                        )
                    )

    if spec["last_judge_report"] is not None:
        _check_dict_keys(spec["last_judge_report"], "last_judge_report", _JUDGE_ALLOWED, None, diags)

    return make_response(
        ok=len(diags) == 0,
        data={"valid": len(diags) == 0} if len(diags) == 0 else None,
        diagnostics=diags,
        cost={"ms": elapsed_ms(t0)},
    )


def canonical_json(data: Any) -> str:
    """Serialize data deterministically to formatted UTF-8 JSON with LF newlines."""
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _set_input(node: mx.Node, name: str, typ: str, value: Any) -> None:
    inp = node.addInput(name, typ)
    if typ == "filename":
        inp.setValueString(str(value))
    else:
        inp.setValue(value)


def _wire_input(node: mx.Node, name: str, typ: str, upstream: mx.Node | mx.Output) -> None:
    inp = node.addInput(name, typ)
    if isinstance(upstream, mx.Output):
        inp.setConnectedOutput(upstream)
    else:
        inp.setConnectedNode(upstream)


def build_openpbr_mtlx(
    spec: dict[str, Any],
    baked_maps: dict[str, str] | None = None,
    resolved_sources: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Build and validate a MaterialX 1.39 OpenPBR surface document for a material spec."""
    doc = mx.createDocument()
    stdlib = mx.createDocument()
    mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.getDefaultDataSearchPath(), stdlib)
    doc.importLibrary(stdlib)

    mat_name = spec["name"].replace(" ", "_")
    has_uvs = bool(spec.get("parameters", {}).get("has_uvs", True))
    phys_scale = float(spec["physical_scale_m"])

    # Editable layer graph (always emitted so MaterialX graph preserves layer structure + triplanar mode).
    ng_layers = doc.addNodeGraph("NG_layers")
    pos_node = ng_layers.addNode("position", "P_world", "vector3")
    pos_node.addInput("space", "string").setValue("world")
    nrm_node = ng_layers.addNode("normal", "N_world", "vector3")
    nrm_node.addInput("space", "string").setValue("world")
    uv_node = ng_layers.addNode("texcoord", "UV0", "vector2")

    # World-space mask primitives (used directly when has_uvs=False, or available in graph).
    up_vec = spec.get("parameters", {}).get("up_axis", [0.0, 1.0, 0.0])
    dot_up = ng_layers.addNode("dotproduct", "mask_world_up_raw", "float")
    _wire_input(dot_up, "in1", "vector3", nrm_node)
    _set_input(dot_up, "in2", "vector3", mx.Vector3(float(up_vec[0]), float(up_vec[1]), float(up_vec[2])))
    clamp_up = ng_layers.addNode("clamp", "mask_world_up", "float")
    _wire_input(clamp_up, "in", "float", dot_up)
    _set_input(clamp_up, "low", "float", 0.0)
    _set_input(clamp_up, "high", "float", 1.0)

    sep_pos = ng_layers.addNode("separate3", "pos_split", "multioutput")
    _wire_input(sep_pos, "in", "vector3", pos_node)
    sep_pos_y = sep_pos.addOutput("outy", "float")
    height_remap = ng_layers.addNode("remap", "mask_height", "float")
    _wire_input(height_remap, "in", "float", sep_pos_y)
    _set_input(height_remap, "inlow", "float", 0.0)
    _set_input(height_remap, "inhigh", "float", phys_scale)

    layer_color_nodes: list[mx.Node] = []
    layer_rough_nodes: list[mx.Node] = []
    layer_metal_nodes: list[mx.Node] = []
    layer_norm_nodes: list[mx.Node] = []

    for idx, layer in enumerate(spec["layers"]):
        src_id = layer["source"]
        src_files: dict[str, str] | None = None
        if resolved_sources and src_id in resolved_sources:
            src_files = resolved_sources[src_id].get("files", {})

        albedo_file = src_files["base_color"] if (src_files is not None and "base_color" in src_files) else (f"sources/{src_id}/base_color.png" if src_files is None else None)
        rough_file = src_files["roughness"] if (src_files is not None and "roughness" in src_files) else (f"sources/{src_id}/roughness.png" if src_files is None else None)
        metal_file = src_files["metalness"] if (src_files is not None and "metalness" in src_files) else (f"sources/{src_id}/metalness.png" if src_files is None else None)
        normal_file = src_files["normal"] if (src_files is not None and "normal" in src_files) else (f"sources/{src_id}/normal.png" if src_files is None else None)

        repeats = phys_scale / float(layer["scale_m"])
        rot = float(layer.get("rotation_deg", 0.0))
        tint = layer.get("tint") or [1.0, 1.0, 1.0]
        use_hex = bool(layer.get("hex_tiling", False))

        if not has_uvs:
            # Triplanar world-space projection nodes when mesh has no UVs.
            inv_scale = 1.0 / float(layer["scale_m"])
            scaled_p = ng_layers.addNode("multiply", f"L{idx}_tri_coord", "vector3")
            _wire_input(scaled_p, "in1", "vector3", pos_node)
            _set_input(scaled_p, "in2", "vector3", mx.Vector3(inv_scale, inv_scale, inv_scale))

            if albedo_file:
                img_col = ng_layers.addNode("triplanarprojection", f"L{idx}_col_tri", "color3")
                _set_input(img_col, "filex", "filename", albedo_file)
                _set_input(img_col, "filey", "filename", albedo_file)
                _set_input(img_col, "filez", "filename", albedo_file)
                _wire_input(img_col, "position", "vector3", scaled_p)
                _wire_input(img_col, "normal", "vector3", nrm_node)
            else:
                img_col = ng_layers.addNode("constant", f"L{idx}_col_const", "color3")
                _set_input(img_col, "value", "color3", mx.Color3(0.5, 0.5, 0.5))

            if rough_file:
                img_rgh = ng_layers.addNode("triplanarprojection", f"L{idx}_rgh_tri", "float")
                _set_input(img_rgh, "filex", "filename", rough_file)
                _set_input(img_rgh, "filey", "filename", rough_file)
                _set_input(img_rgh, "filez", "filename", rough_file)
                _wire_input(img_rgh, "position", "vector3", scaled_p)
                _wire_input(img_rgh, "normal", "vector3", nrm_node)
            else:
                img_rgh = ng_layers.addNode("constant", f"L{idx}_rgh_const", "float")
                _set_input(img_rgh, "value", "float", 0.6)

            if metal_file:
                img_met = ng_layers.addNode("triplanarprojection", f"L{idx}_met_tri", "float")
                _set_input(img_met, "filex", "filename", metal_file)
                _set_input(img_met, "filey", "filename", metal_file)
                _set_input(img_met, "filez", "filename", metal_file)
                _wire_input(img_met, "position", "vector3", scaled_p)
                _wire_input(img_met, "normal", "vector3", nrm_node)
            else:
                img_met = ng_layers.addNode("constant", f"L{idx}_met_const", "float")
                _set_input(img_met, "value", "float", 0.0)

            if normal_file:
                img_nrm = ng_layers.addNode("triplanarprojection", f"L{idx}_nrm_tri", "vector3")
                _set_input(img_nrm, "filex", "filename", normal_file)
                _set_input(img_nrm, "filey", "filename", normal_file)
                _set_input(img_nrm, "filez", "filename", normal_file)
                _wire_input(img_nrm, "position", "vector3", scaled_p)
                _wire_input(img_nrm, "normal", "vector3", nrm_node)
            else:
                img_nrm = ng_layers.addNode("constant", f"L{idx}_nrm_const", "vector3")
                _set_input(img_nrm, "value", "vector3", mx.Vector3(0.0, 0.0, 1.0))
        else:
            p2d = ng_layers.addNode("place2d", f"L{idx}_place2d", "vector2")
            _wire_input(p2d, "texcoord", "vector2", uv_node)
            _set_input(p2d, "scale", "vector2", mx.Vector2(repeats, repeats))
            _set_input(p2d, "rotate", "float", rot)

            if albedo_file:
                if use_hex:
                    img_col = ng_layers.addNode("hextiledimage", f"L{idx}_col_hex", "color3")
                else:
                    img_col = ng_layers.addNode("image", f"L{idx}_col_img", "color3")
                _set_input(img_col, "file", "filename", albedo_file)
                _wire_input(img_col, "texcoord", "vector2", p2d)
            else:
                img_col = ng_layers.addNode("constant", f"L{idx}_col_const", "color3")
                _set_input(img_col, "value", "color3", mx.Color3(0.5, 0.5, 0.5))

            if normal_file:
                if use_hex:
                    img_nrm = ng_layers.addNode("hextilednormalmap", f"L{idx}_nrm_hex", "vector3")
                else:
                    img_nrm = ng_layers.addNode("image", f"L{idx}_nrm_img", "vector3")
                _set_input(img_nrm, "file", "filename", normal_file)
                _wire_input(img_nrm, "texcoord", "vector2", p2d)
            else:
                img_nrm = ng_layers.addNode("constant", f"L{idx}_nrm_const", "vector3")
                _set_input(img_nrm, "value", "vector3", mx.Vector3(0.0, 0.0, 1.0))

            if rough_file:
                img_rgh = ng_layers.addNode("image", f"L{idx}_rgh_img", "float")
                _set_input(img_rgh, "file", "filename", rough_file)
                _wire_input(img_rgh, "texcoord", "vector2", p2d)
            else:
                img_rgh = ng_layers.addNode("constant", f"L{idx}_rgh_const", "float")
                _set_input(img_rgh, "value", "float", 0.6)

            if metal_file:
                img_met = ng_layers.addNode("image", f"L{idx}_met_img", "float")
                _set_input(img_met, "file", "filename", metal_file)
                _wire_input(img_met, "texcoord", "vector2", p2d)
            else:
                img_met = ng_layers.addNode("constant", f"L{idx}_met_const", "float")
                _set_input(img_met, "value", "float", 0.0)

        tinted = ng_layers.addNode("multiply", f"L{idx}_tint", "color3")
        _wire_input(tinted, "in1", "color3", img_col)
        _set_input(tinted, "in2", "color3", mx.Color3(float(tint[0]), float(tint[1]), float(tint[2])))

        if idx == 0:
            layer_color_nodes.append(tinted)
            layer_rough_nodes.append(img_rgh)
            layer_metal_nodes.append(img_met)
            layer_norm_nodes.append(img_nrm)
        else:
            mask_cfg = layer.get("mask") or {"primitive": "constant"}
            prim = mask_cfg.get("primitive", "constant")
            if prim == "world_up" and not has_uvs:
                m_base: mx.Node = clamp_up
            elif prim == "height" and not has_uvs:
                m_base = height_remap
            elif prim == "constant" or not has_uvs:
                m_const = ng_layers.addNode("constant", f"L{idx}_mask_const", "float")
                _set_input(m_const, "value", "float", 0.5)
                m_base = m_const
            else:
                mask_img = ng_layers.addNode("image", f"L{idx}_mask_img", "float")
                _set_input(mask_img, "file", "filename", f"masks/{prim}.png")
                _wire_input(mask_img, "texcoord", "vector2", uv_node)
                m_base = mask_img

            lvl = mask_cfg.get("levels") or {}
            in_low = float(lvl.get("in_low", 0.0))
            in_high = float(lvl.get("in_high", 1.0))
            out_low = float(lvl.get("out_low", 0.0))
            out_high = float(lvl.get("out_high", 1.0))
            m_remap = ng_layers.addNode("remap", f"L{idx}_mask_levels", "float")
            _wire_input(m_remap, "in", "float", m_base)
            _set_input(m_remap, "inlow", "float", in_low)
            _set_input(m_remap, "inhigh", "float", in_high)
            _set_input(m_remap, "outlow", "float", out_low)
            _set_input(m_remap, "outhigh", "float", out_high)

            m_cur: mx.Node = m_remap
            nb = mask_cfg.get("noise_breakup")
            if nb and float(nb.get("amount", 0.0)) > 0.0:
                f3d = ng_layers.addNode("fractal3d", f"L{idx}_noise", "float")
                _set_input(f3d, "amplitude", "float", float(nb["amount"]))
                _set_input(f3d, "octaves", "integer", int(nb.get("octaves", 3)))
                _wire_input(f3d, "position", "vector3", pos_node)
                m_add = ng_layers.addNode("add", f"L{idx}_mask_noise_add", "float")
                _wire_input(m_add, "in1", "float", m_cur)
                _wire_input(m_add, "in2", "float", f3d)
                m_cur = m_add

            if mask_cfg.get("invert", False):
                m_inv = ng_layers.addNode("invert", f"L{idx}_mask_inv", "float")
                _wire_input(m_inv, "in", "float", m_cur)
                m_cur = m_inv

            m_final = ng_layers.addNode("clamp", f"L{idx}_mask_clamp", "float")
            _wire_input(m_final, "in", "float", m_cur)

            mix_col = ng_layers.addNode("mix", f"L{idx}_mix_col", "color3")
            _wire_input(mix_col, "fg", "color3", tinted)
            _wire_input(mix_col, "bg", "color3", layer_color_nodes[-1])
            _wire_input(mix_col, "mix", "float", m_final)
            layer_color_nodes.append(mix_col)

            mix_rgh = ng_layers.addNode("mix", f"L{idx}_mix_rgh", "float")
            _wire_input(mix_rgh, "fg", "float", img_rgh)
            _wire_input(mix_rgh, "bg", "float", layer_rough_nodes[-1])
            _wire_input(mix_rgh, "mix", "float", m_final)
            layer_rough_nodes.append(mix_rgh)

            mix_met = ng_layers.addNode("mix", f"L{idx}_mix_met", "float")
            _wire_input(mix_met, "fg", "float", img_met)
            _wire_input(mix_met, "bg", "float", layer_metal_nodes[-1])
            _wire_input(mix_met, "mix", "float", m_final)
            layer_metal_nodes.append(mix_met)

            mix_nrm = ng_layers.addNode("mix", f"L{idx}_mix_nrm", "vector3")
            _wire_input(mix_nrm, "fg", "vector3", img_nrm)
            _wire_input(mix_nrm, "bg", "vector3", layer_norm_nodes[-1])
            _wire_input(mix_nrm, "mix", "float", m_final)
            layer_norm_nodes.append(mix_nrm)

    out_col_l = ng_layers.addOutput("out_base_color", "color3")
    out_col_l.setConnectedNode(layer_color_nodes[-1])
    out_rgh_l = ng_layers.addOutput("out_roughness", "float")
    out_rgh_l.setConnectedNode(layer_rough_nodes[-1])
    out_met_l = ng_layers.addOutput("out_metalness", "float")
    out_met_l.setConnectedNode(layer_metal_nodes[-1])
    out_nrm_l = ng_layers.addOutput("out_normal", "vector3")
    out_nrm_l.setConnectedNode(layer_norm_nodes[-1])

    surf = doc.addNode("open_pbr_surface", f"SR_{mat_name}", "surfaceshader")
    if has_uvs and baked_maps:
        ng_baked = doc.addNodeGraph("NG_baked")
        b_uv = ng_baked.addNode("texcoord", "UV0", "vector2")

        b_col = ng_baked.addNode("image", "baked_base_color", "color3")
        _set_input(b_col, "file", "filename", baked_maps["base_color"])
        b_col.getInput("file").setColorSpace("srgb_texture")
        _wire_input(b_col, "texcoord", "vector2", b_uv)

        b_rgh = ng_baked.addNode("image", "baked_roughness", "float")
        _set_input(b_rgh, "file", "filename", baked_maps["roughness"])
        _wire_input(b_rgh, "texcoord", "vector2", b_uv)

        b_met = ng_baked.addNode("image", "baked_metalness", "float")
        _set_input(b_met, "file", "filename", baked_maps["metalness"])
        _wire_input(b_met, "texcoord", "vector2", b_uv)

        b_nrm_img = ng_baked.addNode("image", "baked_normal_img", "vector3")
        _set_input(b_nrm_img, "file", "filename", baked_maps["normal"])
        _wire_input(b_nrm_img, "texcoord", "vector2", b_uv)
        b_nrm = ng_baked.addNode("normalmap", "baked_normalmap", "vector3")
        _wire_input(b_nrm, "in", "vector3", b_nrm_img)

        out_bc = ng_baked.addOutput("out_base_color", "color3")
        out_bc.setConnectedNode(b_col)
        out_br = ng_baked.addOutput("out_roughness", "float")
        out_br.setConnectedNode(b_rgh)
        out_bm = ng_baked.addOutput("out_metalness", "float")
        out_bm.setConnectedNode(b_met)
        out_bn = ng_baked.addOutput("out_normal", "vector3")
        out_bn.setConnectedNode(b_nrm)

        _wire_input(surf, "base_color", "color3", out_bc)
        _wire_input(surf, "specular_roughness", "float", out_br)
        _wire_input(surf, "base_metalness", "float", out_bm)
        _wire_input(surf, "geometry_normal", "vector3", out_bn)
    else:
        _wire_input(surf, "base_color", "color3", out_col_l)
        _wire_input(surf, "specular_roughness", "float", out_rgh_l)
        _wire_input(surf, "base_metalness", "float", out_met_l)
        _wire_input(surf, "geometry_normal", "vector3", out_nrm_l)

    doc.addMaterialNode(f"MAT_{mat_name}", surf)

    valid, msg = doc.validate()
    if not valid:
        raise RuntimeError(f"Generated MaterialX document failed validation: {msg}")

    write_opts = mx.XmlWriteOptions()
    write_opts.writeXIncludeEnable = False
    write_opts.elementPredicate = lambda elem: not elem.hasSourceUri()
    return mx.writeToXmlString(doc, write_opts)


def save_material_document(
    spec: dict[str, Any],
    out_dir: str | Path,
    maps: dict[str, Any] | None = None,
    resolved_sources: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate and write lepa.json, <name>.mtlx, and any baked maps deterministically."""
    t0 = time.perf_counter()
    validation = validate_material_spec(spec)
    if not validation["ok"]:
        return validation

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    baked_relpaths: dict[str, str] | None = None
    if maps:
        baked_relpaths = {}
        tex_dir = out_path / "textures"
        tex_dir.mkdir(parents=True, exist_ok=True)
        for map_name in sorted(maps.keys()):
            rel = f"textures/{map_name}.png"
            write_png_deterministic(out_path / rel, maps[map_name], bit_depth=8)
            baked_relpaths[map_name] = rel

    mtlx_xml = build_openpbr_mtlx(spec, baked_maps=baked_relpaths, resolved_sources=resolved_sources)
    mtlx_name = f"{spec['name']}.mtlx"
    (out_path / mtlx_name).write_text(mtlx_xml.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    (out_path / "lepa.json").write_text(canonical_json(spec), encoding="utf-8", newline="\n")

    return make_response(
        ok=True,
        data={
            "out_dir": str(out_path),
            "lepa_json": str(out_path / "lepa.json"),
            "mtlx": str(out_path / mtlx_name),
            "maps": sorted((baked_relpaths or {}).values()),
        },
        diagnostics=[],
        cost={"ms": elapsed_ms(t0)},
    )


def load_material_spec(path: str | Path) -> dict[str, Any]:
    """Load and strictly validate a lepa.json file."""
    t0 = time.perf_counter()
    p = Path(path)
    if not p.exists():
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="MISSING_FILE",
                    path=str(p),
                    message=f"Material document '{p}' does not exist.",
                    expected="existing lepa.json file",
                    got="<missing>",
                    fix="Check the path to lepa.json.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    val = validate_material_spec(data)
    if not val["ok"]:
        return val
    return make_response(ok=True, data=data, diagnostics=[], cost={"ms": elapsed_ms(t0)})


def _is_abs_or_traversal(path_str: str) -> bool:
    if not path_str:
        return False
    p = Path(path_str)
    if p.is_absolute() or path_str.startswith("/") or path_str.startswith("\\"):
        return True
    if len(path_str) >= 2 and path_str[1] == ":":
        return True
    if ".." in p.parts:
        return True
    return False


def validate_portable_package(package_dir: str | Path) -> dict[str, Any]:
    """Verify a built material folder is self-contained: no absolute paths, no xi:include, all files present."""
    t0 = time.perf_counter()
    pkg = Path(package_dir)
    lepa_json = pkg / "lepa.json"
    spec_res = load_material_spec(lepa_json)
    if not spec_res["ok"]:
        return spec_res
    spec = spec_res["data"]

    diags: list[Diagnostic] = []
    mesh_rel = spec.get("parameters", {}).get("mesh_path")
    if isinstance(mesh_rel, str):
        if _is_abs_or_traversal(mesh_rel):
            diags.append(
                Diagnostic(
                    code="ABSOLUTE_PATH_FORBIDDEN",
                    path="parameters.mesh_path",
                    message=f"Portable package contains non-relative mesh_path '{mesh_rel}'.",
                    expected="relative path inside package",
                    got=mesh_rel,
                    fix="Store the mesh inside the package under 'mesh/' with a relative path.",
                )
            )
        elif not (pkg / mesh_rel).exists():
            diags.append(
                Diagnostic(
                    code="MISSING_REFERENCED_FILE",
                    path=f"parameters.mesh_path",
                    message=f"Referenced mesh '{mesh_rel}' is missing from package '{pkg}'.",
                    expected=f"existing file {pkg / mesh_rel}",
                    got="<missing>",
                    fix="Rebuild with mesh packaged inside the output folder.",
                )
            )

    mtlx_path = pkg / f"{spec['name']}.mtlx"
    if not mtlx_path.exists():
        diags.append(
            Diagnostic(
                code="MISSING_FILE",
                path=str(mtlx_path),
                message=f"MaterialX file '{mtlx_path}' is missing.",
                expected="existing .mtlx file",
                got="<missing>",
                fix="Rebuild the material package.",
            )
        )
        return make_response(ok=False, data=None, diagnostics=diags, cost={"ms": elapsed_ms(t0)})

    mtlx_text = mtlx_path.read_text(encoding="utf-8")
    if "xi:include" in mtlx_text:
        diags.append(
            Diagnostic(
                code="XI_INCLUDE_FORBIDDEN",
                path=str(mtlx_path),
                message="MaterialX file contains 'xi:include' which breaks portability.",
                expected="no xi:include directives",
                got="xi:include",
                fix="Load MaterialX standard libraries by search path instead of xi:include.",
            )
        )

    doc = mx.createDocument()
    stdlib = mx.createDocument()
    mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.getDefaultDataSearchPath(), stdlib)
    doc.importLibrary(stdlib)
    mx.readFromXmlString(doc, mtlx_text)
    valid, msg = doc.validate()
    if not valid:
        diags.append(
            Diagnostic(
                code="INVALID_MTLX",
                path=str(mtlx_path),
                message=f"MaterialX validation failed: {msg}",
                expected="valid MaterialX OpenPBR document",
                got=msg,
                fix="Fix MaterialX node graph wiring.",
            )
        )

    referenced_files: list[str] = []
    for elem in doc.traverseTree():
        if elem.isA(mx.Input) and elem.getType() == "filename":
            val = elem.getValueString()
            if val:
                referenced_files.append(val)
                if _is_abs_or_traversal(val):
                    diags.append(
                        Diagnostic(
                            code="ABSOLUTE_PATH_FORBIDDEN",
                            path=f"{mtlx_path.name}:{elem.getNamePath()}",
                            message=f"MaterialX filename input '{val}' must be a relative path.",
                            expected="relative path inside package",
                            got=val,
                            fix="Package all assets locally and emit relative paths in .mtlx.",
                        )
                    )
                elif not (pkg / val).exists():
                    diags.append(
                        Diagnostic(
                            code="MISSING_REFERENCED_FILE",
                            path=f"{mtlx_path.name}:{elem.getNamePath()}",
                            message=f"Referenced file '{val}' does not exist in package '{pkg}'.",
                            expected=f"existing file {pkg / val}",
                            got="<missing>",
                            fix="Ensure all source maps, masks, and baked textures are written inside the package.",
                        )
                    )

    return make_response(
        ok=len(diags) == 0,
        data={"portable": len(diags) == 0, "referenced_files": sorted(set(referenced_files))},
        diagnostics=diags,
        cost={"ms": elapsed_ms(t0)},
    )
