"""Library ledger: asset ingestion, provenance tracking, and redistribution enforcement."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any
from urllib.parse import urlparse

from lepa.diagnostics import Diagnostic, make_response
from lepa.document import canonical_json
from lepa.io_utils import elapsed_ms, image_dimensions

ALLOWED_SOURCES = {"polyhaven", "ambientcg", "capture", "user-fab", "synthetic"}

_POLYHAVEN_HOSTS = {"polyhaven.com", "www.polyhaven.com", "dl.polyhaven.org", "api.polyhaven.com"}
_AMBIENTCG_HOSTS = {"ambientcg.com", "www.ambientcg.com", "cdn3.ambientcg.com"}
_CC0_LICENCES = {"cc0", "cc0-1.0"}

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".dng"}
_MAP_ALIASES = {
    "base_color": ("base_color", "basecolor", "albedo", "diffuse", "diff", "color", "col"),
    "normal": ("normal", "normal_gl", "normal_dx", "nor_gl", "normalgl", "nrm", "norm"),
    "roughness": ("roughness", "rough", "rgh"),
    "metalness": ("metalness", "metallic", "metal", "met"),
    "height": ("height", "displacement", "disp", "bump"),
    "ao": ("ao", "ambient_occlusion", "ambientocclusion", "occ"),
    "specular": ("specular", "spec", "specular_intensity"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_map_role(filename: str) -> str | None:
    stem = Path(filename).stem.lower()
    for role, aliases in _MAP_ALIASES.items():
        for alias in aliases:
            if stem == alias or stem.endswith(f"_{alias}") or stem.startswith(f"{alias}_"):
                return role
    return None


def _is_redistributable(source: str, licence: str, meta: dict[str, Any]) -> bool:
    if source == "user-fab":
        return False
    if meta.get("redistribute") is False:
        return False
    lic_norm = licence.strip().lower()
    if any(tok in lic_norm for tok in ("proprietary", "fab-standard", "restricted", "non-redistributable", "commercial-only")):
        return False
    return True


def _is_no_ai(ai_usage: str | None, meta: dict[str, Any]) -> bool:
    if meta.get("no_ai") is True:
        return True
    if ai_usage is None:
        return False
    norm = str(ai_usage).strip().lower().replace("-", "_")
    return norm in {"no_ai", "noai", "prohibited", "do_not_train", "restricted"}


def load_ledger(ledger_path: str | Path) -> dict[str, Any]:
    """Load a Lepa asset ledger JSON file."""
    t0 = time.perf_counter()
    p = Path(ledger_path)
    if not p.exists():
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="MISSING_LEDGER",
                    path=str(p),
                    message=f"Ledger file '{p}' does not exist.",
                    expected="existing ledger.json file",
                    got="<missing>",
                    fix=f"Ingest an asset first with `lepa ingest <folder> --source ... --ledger {p}`.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="INVALID_LEDGER",
                    path=str(p),
                    message=f"Failed to parse ledger '{p}': {exc}",
                    expected="valid JSON object",
                    got=type(exc).__name__,
                    fix="Fix or re-create the ledger JSON file.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )
    if not isinstance(raw, dict) or "assets" not in raw or not isinstance(raw["assets"], dict):
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="INVALID_LEDGER",
                    path=str(p),
                    message=f"Ledger '{p}' is missing top-level 'assets' mapping.",
                    expected="{'schema_version': ..., 'assets': {...}}",
                    got=repr(raw),
                    fix="Provide a valid Lepa ledger structure.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )
    return make_response(ok=True, data=raw, diagnostics=[], cost={"ms": elapsed_ms(t0)})


def _save_ledger(ledger_path: Path, data: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(canonical_json(data), encoding="utf-8", newline="\n")


def _validate_source_provenance(
    source: str,
    url: str,
    licence: str | None,
    meta: dict[str, Any],
    diags: list[Diagnostic],
) -> None:
    lic_norm = licence.strip().lower() if isinstance(licence, str) else ""
    parsed_host = (urlparse(url).hostname or "").lower() if url else ""

    if source == "polyhaven":
        if parsed_host not in _POLYHAVEN_HOSTS:
            diags.append(
                Diagnostic(
                    code="INVALID_SOURCE_URL",
                    path="metadata.url",
                    message=f"Poly Haven asset URL '{url}' must be on polyhaven.com.",
                    expected="URL with host polyhaven.com",
                    got=repr(url),
                    fix="Provide the official https://polyhaven.com/a/<id> URL or use source='synthetic'.",
                )
            )
        if isinstance(licence, str) and licence.strip() and lic_norm not in _CC0_LICENCES:
            diags.append(
                Diagnostic(
                    code="INVALID_LICENCE",
                    path="metadata.licence",
                    message=f"Poly Haven asset licence '{licence}' does not match CC0.",
                    expected="CC0 or CC0-1.0",
                    got=licence,
                    fix="Verify the Poly Haven CC0 licence or choose the matching source type.",
                )
            )
    elif source == "ambientcg":
        if parsed_host not in _AMBIENTCG_HOSTS:
            diags.append(
                Diagnostic(
                    code="INVALID_SOURCE_URL",
                    path="metadata.url",
                    message=f"ambientCG asset URL '{url}' must be on ambientcg.com.",
                    expected="URL with host ambientcg.com",
                    got=repr(url),
                    fix="Provide the official https://ambientcg.com/view?id=<id> URL or use source='synthetic'.",
                )
            )
        if isinstance(licence, str) and licence.strip() and lic_norm not in _CC0_LICENCES:
            diags.append(
                Diagnostic(
                    code="INVALID_LICENCE",
                    path="metadata.licence",
                    message=f"ambientCG asset licence '{licence}' does not match CC0.",
                    expected="CC0 or CC0-1.0",
                    got=licence,
                    fix="Verify the ambientCG CC0 licence or choose the matching source type.",
                )
            )
    elif source == "synthetic":
        if isinstance(licence, str) and licence.strip() and lic_norm != "owned":
            diags.append(
                Diagnostic(
                    code="INVALID_LICENCE",
                    path="metadata.licence",
                    message=f"Synthetic asset licence must be 'owned', got '{licence}'.",
                    expected="owned",
                    got=licence,
                    fix="Set licence='owned' for synthetic assets created by Lepa.",
                )
            )
        gen = meta.get("generator")
        if not isinstance(gen, str) or not gen.strip():
            diags.append(
                Diagnostic(
                    code="MISSING_GENERATOR",
                    path="metadata.generator",
                    message="Synthetic asset is missing required 'generator' identifier.",
                    expected="non-empty generator string",
                    got=repr(gen),
                    fix="Record the generator name/module in metadata.json.",
                )
            )
        seed = meta.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            diags.append(
                Diagnostic(
                    code="MISSING_SEED",
                    path="metadata.seed",
                    message="Synthetic asset is missing required integer 'seed'.",
                    expected="integer seed",
                    got=repr(seed),
                    fix="Record the deterministic RNG seed in metadata.json.",
                )
            )


def ingest_asset(
    folder: str | Path,
    source: str,
    ledger_path: str | Path,
    metadata: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ingest a material asset folder into the Lepa ledger after strict provenance checks."""
    t0 = time.perf_counter()
    diags: list[Diagnostic] = []
    folder_path = Path(folder)
    lp = Path(ledger_path)

    if source not in ALLOWED_SOURCES:
        diags.append(
            Diagnostic(
                code="INVALID_SOURCE",
                path="source",
                message=f"Unsupported asset source '{source}'.",
                expected=str(sorted(ALLOWED_SOURCES)),
                got=source,
                fix=f"Use one of {sorted(ALLOWED_SOURCES)}.",
            )
        )
        return make_response(ok=False, data=None, diagnostics=diags, cost={"ms": elapsed_ms(t0)})

    if not folder_path.exists() or not folder_path.is_dir():
        diags.append(
            Diagnostic(
                code="MISSING_FOLDER",
                path=str(folder_path),
                message=f"Asset folder '{folder_path}' does not exist.",
                expected="existing directory",
                got="<missing>",
                fix="Provide a valid path to the asset folder.",
            )
        )
        return make_response(ok=False, data=None, diagnostics=diags, cost={"ms": elapsed_ms(t0)})

    meta: dict[str, Any] = {}
    meta_file = folder_path / "metadata.json"
    if metadata is not None:
        meta = dict(metadata)
    elif meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                if k == "physical_size_m" and isinstance(v, (int, float)):
                    meta[k] = [float(v), float(v)]
                else:
                    meta[k] = v

    if not meta:
        diags.append(
            Diagnostic(
                code="MISSING_METADATA",
                path=str(meta_file),
                message=f"Missing required 'metadata.json' in '{folder_path}'.",
                expected="metadata.json with id, licence, ai_usage, physical_size_m",
                got="<missing>",
                fix="Add metadata.json to the asset folder or pass CLI metadata flags.",
            )
        )
        return make_response(ok=False, data=None, diagnostics=diags, cost={"ms": elapsed_ms(t0)})

    licence = meta.get("licence") or meta.get("license")
    if not isinstance(licence, str) or not licence.strip():
        diags.append(
            Diagnostic(
                code="MISSING_LICENCE",
                path="metadata.licence",
                message=f"Asset in '{folder_path}' is missing required 'licence' field.",
                expected="non-empty licence string (e.g. 'CC0-1.0' or 'owned')",
                got=repr(licence),
                fix="Specify 'licence' in metadata.json.",
            )
        )

    url = str(meta.get("url") or "")
    _validate_source_provenance(source, url, licence if isinstance(licence, str) else None, meta, diags)

    ai_usage = meta.get("ai_usage")
    if source == "user-fab" and (not isinstance(ai_usage, str) or not ai_usage.strip()):
        diags.append(
            Diagnostic(
                code="MISSING_AI_FLAG",
                path="metadata.ai_usage",
                message=f"User-Fab asset in '{folder_path}' is missing required 'ai_usage' flag.",
                expected="ai_usage flag (e.g. 'none', 'no_ai', 'ai_assisted')",
                got=repr(ai_usage),
                fix="Specify 'ai_usage' in metadata.json for user-fab assets.",
            )
        )
    elif ai_usage is None:
        diags.append(
            Diagnostic(
                code="MISSING_AI_FLAG",
                path="metadata.ai_usage",
                message=f"Asset in '{folder_path}' is missing required 'ai_usage' flag.",
                expected="ai_usage flag (e.g. 'none', 'no_ai')",
                got="None",
                fix="Specify 'ai_usage' in metadata.json.",
            )
        )

    asset_id = meta.get("id") or folder_path.name
    if not isinstance(asset_id, str) or not asset_id.strip():
        diags.append(
            Diagnostic(
                code="MISSING_ID",
                path="metadata.id",
                message="Asset 'id' must be a non-empty string.",
                expected="non-empty string",
                got=repr(asset_id),
                fix="Provide 'id' in metadata.json.",
            )
        )

    phys = meta.get("physical_size_m")
    if not (
        isinstance(phys, list)
        and len(phys) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in phys)
    ):
        diags.append(
            Diagnostic(
                code="MISSING_PHYSICAL_SIZE",
                path="metadata.physical_size_m",
                message=f"Asset '{asset_id}' is missing valid 'physical_size_m' [width_m, height_m].",
                expected="[width_m, height_m] with positive numbers",
                got=repr(phys),
                fix="Set 'physical_size_m' in metadata.json (e.g. [1.0, 1.0]).",
            )
        )

    if diags:
        return make_response(ok=False, data=None, diagnostics=diags, cost={"ms": elapsed_ms(t0)})

    files_all = sorted(p for p in folder_path.rglob("*") if p.is_file() and p.name != "metadata.json")
    image_files = [p for p in files_all if p.suffix.lower() in _IMAGE_EXTS]
    if not image_files:
        diags.append(
            Diagnostic(
                code="MISSING_TEXTURES",
                path=str(folder_path),
                message=f"No texture image files found in '{folder_path}'.",
                expected=f"image files with extensions {sorted(_IMAGE_EXTS)}",
                got="[]",
                fix="Place texture maps (e.g. base_color.png, roughness.png) in the folder.",
            )
        )
        return make_response(ok=False, data=None, diagnostics=diags, cost={"ms": elapsed_ms(t0)})

    sha256_map: dict[str, str] = {}
    role_files: dict[str, str] = {}
    res: list[int] | None = None

    for f in files_all:
        rel = f.relative_to(folder_path).as_posix()
        sha256_map[rel] = sha256_file(f)
        if f.suffix.lower() in _IMAGE_EXTS:
            if res is None:
                try:
                    w, h = image_dimensions(f)
                    res = [w, h]
                except Exception:
                    pass
            role = classify_map_role(f.name)
            if role and role not in role_files:
                role_files[role] = str(f.resolve())

    if res is None:
        res = list(meta.get("resolution", [0, 0]))

    acq_date = str(meta.get("acquisition_date") or _dt.date.today().isoformat())
    redistribute = _is_redistributable(source, str(licence), meta)
    no_ai = _is_no_ai(str(ai_usage), meta)
    grade = str(meta.get("grade") or "standard")

    entry: dict[str, Any] = {
        "id": str(asset_id),
        "source": source,
        "url": url,
        "licence": str(licence),
        "ai_usage": str(ai_usage),
        "acquisition_date": acq_date,
        "sha256": sha256_map,
        "resolution": res,
        "physical_size_m": [float(phys[0]), float(phys[1])],
        "redistribute": redistribute,
        "no_ai": no_ai,
        "grade": grade,
        "folder": str(folder_path.resolve()),
        "files": role_files,
    }
    if source == "synthetic":
        entry["generator"] = str(meta["generator"])
        entry["seed"] = int(meta["seed"])

    if lp.exists():
        loaded = load_ledger(lp)
        if not loaded["ok"]:
            return loaded
        ledger_data = loaded["data"]
    else:
        ledger_data = {"schema_version": "1.0.0", "assets": {}}

    ledger_data["assets"][entry["id"]] = entry
    _save_ledger(lp, ledger_data)

    return make_response(
        ok=True,
        data={"asset": entry, "ledger_path": str(lp)},
        diagnostics=[],
        cost={"ms": elapsed_ms(t0)},
    )


def export_raw_asset(
    asset_id: str,
    dest_dir: str | Path,
    ledger_path: str | Path,
) -> dict[str, Any]:
    """Export raw source files for an asset only if redistribute=True."""
    t0 = time.perf_counter()
    loaded = load_ledger(ledger_path)
    if not loaded["ok"]:
        return loaded

    assets = loaded["data"]["assets"]
    if asset_id not in assets:
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="MISSING_ASSET",
                    path=f"assets.{asset_id}",
                    message=f"Asset '{asset_id}' was not found in ledger '{ledger_path}'.",
                    expected="registered asset id",
                    got=asset_id,
                    fix=f"Ingest '{asset_id}' with `lepa ingest <folder> --source ...` first.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    entry = assets[asset_id]
    if not entry.get("redistribute", False):
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="REDISTRIBUTION_FORBIDDEN",
                    path=f"assets.{asset_id}.redistribute",
                    message=(
                        f"Asset '{asset_id}' (source='{entry.get('source')}', "
                        f"licence='{entry.get('licence')}') has redistribute=false and cannot be exported raw."
                    ),
                    expected="redistribute=true",
                    got="redistribute=false",
                    fix="Use a CC0 or redistributable asset instead of exporting non-redistributable raw files.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    src_folder = Path(entry["folder"])
    if not src_folder.exists():
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="MISSING_FOLDER",
                    path=str(src_folder),
                    message=f"Source folder '{src_folder}' for asset '{asset_id}' no longer exists.",
                    expected="existing folder",
                    got="<missing>",
                    fix="Restore the asset folder or re-ingest from a valid path.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    out_path = Path(dest_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for rel in sorted(entry.get("sha256", {}).keys()):
        src_f = src_folder / rel
        if src_f.exists():
            dst_f = out_path / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            copied.append(rel)

    return make_response(
        ok=True,
        data={"asset_id": asset_id, "dest_dir": str(out_path), "files": copied},
        diagnostics=[],
        cost={"ms": elapsed_ms(t0)},
    )
