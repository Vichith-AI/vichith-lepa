"""Download real CC0 materials and test mesh from Poly Haven and ambientCG official APIs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as _dt
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request
import zipfile

from lepa.ledger import ingest_asset

USER_AGENT = "Lepa-Material-Builder/0.1 (CC0-Provenance-Downloader)"

TUNE_POLYHAVEN = [
    "blue_plaster_weathered",
    "rust_coarse_01",
    "asphalt_02",
    "red_brick_03",
    "wood_planks_grey",
]
TEST_POLYHAVEN = [
    "concrete_wall_008",
    "cobblestone_floor_04",
    "bark_willow",
    "corrugated_iron_02",
    "mossy_rock",
]
TUNE_AMBIENTCG = [
    "Concrete049",
    "PavingStones152",
    "Asphalt033",
    "Bricks113A",
    "Bricks106A",
]
TEST_AMBIENTCG = [
    "PavingStones153",
    "Bark016",
    "Ground111",
    "Planks040",
    "Bricks105",
]

# 4K sources for the 3 R2 example materials
EXAMPLE_4K_POLYHAVEN = [
    "plaster_grey_04",
    "mossy_rock",
    "corrugated_iron_02",
    "rust_coarse_01",
    "asphalt_02",
]
EXAMPLE_4K_AMBIENTCG = [
    "Asphalt033",
]


def _fetch_bytes(url: str, timeout: int = 90) -> bytes:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def _fetch_json(url: str) -> dict:
    return json.loads(_fetch_bytes(url).decode("utf-8"))


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _pick_ph_file(files_dict: dict, map_key: str, res: str, prefer_jpg: bool = True) -> dict | None:
    node = files_dict.get(map_key, {}).get(res, {})
    order = ("jpg", "png") if prefer_jpg else ("png", "jpg")
    for fmt in order:
        if fmt in node:
            return node[fmt]
    return None


def download_polyhaven_texture(
    asset_id: str,
    dest_dir: Path,
    res: str,
    ph_catalog: dict,
    ledger_id: str | None = None,
) -> tuple[Path, dict]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    files_json = _fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    meta_info = ph_catalog[asset_id]
    dims_mm = meta_info.get("dimensions") or [1000.0, 1000.0]
    phys_m = [round(float(dims_mm[0]) / 1000.0, 4), round(float(dims_mm[1]) / 1000.0, 4)]

    role_map = {
        "Diffuse": "base_color",
        "nor_gl": "normal",
        "Rough": "roughness",
        "Metal": "metalness",
        "Displacement": "height",
        "AO": "ao",
    }
    for ph_key, std_name in role_map.items():
        # Reuse existing file if already downloaded (either .png or .jpg)
        existing = [dest_dir / f"{std_name}{e}" for e in (".png", ".jpg") if (dest_dir / f"{std_name}{e}").exists()]
        if existing:
            continue
        info = _pick_ph_file(files_json, ph_key, res, prefer_jpg=True)
        if info is None:
            continue
        ext = Path(info["url"]).suffix.lower() or ".jpg"
        out_f = dest_dir / f"{std_name}{ext}"
        data = _fetch_bytes(info["url"], timeout=180)
        if "md5" in info and _md5_bytes(data) != info["md5"]:
            raise RuntimeError(f"MD5 mismatch downloading {info['url']}")
        out_f.write_bytes(data)

    lid = ledger_id or asset_id
    meta = {
        "id": lid,
        "url": f"https://polyhaven.com/a/{asset_id}",
        "licence": "CC0-1.0",
        "ai_usage": "none",
        "acquisition_date": _dt.date.today().isoformat(),
        "physical_size_m": phys_m,
    }
    (dest_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest_dir, meta


def download_ambientcg_texture(
    asset_id: str,
    dest_dir: Path,
    res_attr: str,
    ledger_id: str | None = None,
) -> tuple[Path, dict]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing_imgs = [p for p in dest_dir.glob("*") if p.suffix.lower() in (".jpg", ".png")]
    if not existing_imgs:
        info = _fetch_json(f"https://ambientcg.com/api/v2/full_json?id={asset_id}&include=downloadData")
        found = info.get("foundAssets", [])
        if not found:
            raise RuntimeError(f"ambientCG asset '{asset_id}' not found")
        asset = found[0]
        zips = (
            asset.get("downloadFolders", {})
            .get("default", {})
            .get("downloadFiletypeCategories", {})
            .get("zip", {})
            .get("downloads", [])
        )
        match = [z for z in zips if z.get("attribute") == res_attr]
        if not match:
            raise RuntimeError(f"ambientCG '{asset_id}' missing {res_attr}")
        dl_url = match[0]["downloadLink"]
        raw_zip = _fetch_bytes(dl_url, timeout=240)
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = Path(member.filename).name
                low = name.lower()
                std = None
                if "_color." in low:
                    std = "base_color"
                elif "_normalgl." in low:
                    std = "normal"
                elif "_roughness." in low:
                    std = "roughness"
                elif "_metalness." in low:
                    std = "metalness"
                elif "_displacement." in low:
                    std = "height"
                elif "_ambientocclusion." in low:
                    std = "ao"
                if std is not None:
                    ext = Path(name).suffix.lower()
                    (dest_dir / f"{std}{ext}").write_bytes(zf.read(member.filename))

    lid = ledger_id or asset_id
    meta = {
        "id": lid,
        "url": f"https://ambientcg.com/view?id={asset_id}",
        "licence": "CC0-1.0",
        "ai_usage": "none",
        "acquisition_date": _dt.date.today().isoformat(),
        "physical_size_m": [2.0, 2.0],
    }
    (dest_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest_dir, meta


def download_polyhaven_mesh(model_id: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    mf = _fetch_json(f"https://api.polyhaven.com/files/{model_id}")
    g = mf["gltf"]["1k"]["gltf"]
    gltf_path = dest_dir / f"{model_id}_1k.gltf"
    if not gltf_path.exists():
        gltf_path.write_bytes(_fetch_bytes(g["url"], timeout=60))
    for rel, inc in g.get("include", {}).items():
        if rel.endswith(".bin"):
            out_bin = dest_dir / rel
            out_bin.parent.mkdir(parents=True, exist_ok=True)
            if not out_bin.exists():
                out_bin.write_bytes(_fetch_bytes(inc["url"], timeout=60))

    import trimesh
    scene = trimesh.load(str(gltf_path), force="scene", process=False)
    if isinstance(scene, trimesh.Scene):
        geoms = list(scene.geometry.values())
        mesh = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
    else:
        mesh = scene
    obj_path = dest_dir.parent / f"{model_id}.obj"
    verts = mesh.vertices
    uvs = mesh.visual.uv
    faces = mesh.faces
    lines = [f"# Real CC0 mesh from https://polyhaven.com/a/{model_id} (CC0-1.0)\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for uv in uvs:
        lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
    for f in faces:
        a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        lines.append(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    obj_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return obj_path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    calib_dir = root / "examples" / "real_cc0_calib"
    tex4k_dir = root / "examples" / "real_cc0_4k"
    mesh_dir = root / "examples" / "meshes"
    ledger_path = root / "examples" / "ledger.json"

    ph_catalog = _fetch_json("https://api.polyhaven.com/assets?t=textures")

    tasks: list[tuple[str, str, callable]] = []
    for aid in TUNE_POLYHAVEN + TEST_POLYHAVEN:
        tasks.append((aid, "polyhaven", lambda a=aid: download_polyhaven_texture(a, calib_dir / a, "1k", ph_catalog)))
    for aid in TUNE_AMBIENTCG + TEST_AMBIENTCG:
        tasks.append((aid, "ambientcg", lambda a=aid: download_ambientcg_texture(a, calib_dir / a, "1K-JPG")))
    for aid in EXAMPLE_4K_POLYHAVEN:
        tasks.append((f"{aid}_4k", "polyhaven", lambda a=aid: download_polyhaven_texture(a, tex4k_dir / f"{a}_4k", "4k", ph_catalog, ledger_id=f"{a}_4k")))
    for aid in EXAMPLE_4K_AMBIENTCG:
        tasks.append((f"{aid}_4k", "ambientcg", lambda a=aid: download_ambientcg_texture(a, tex4k_dir / f"{a}_4k", "4K-JPG", ledger_id=f"{a}_4k")))

    completed: list[tuple[Path, str]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fn): (name, src) for name, src, fn in tasks}
        for fut in as_completed(futs):
            name, src = futs[fut]
            d, _ = fut.result()
            print(f"Downloaded {name} ({src})", flush=True)
            completed.append((d, src))

    for d, src in sorted(completed, key=lambda x: x[0].name):
        ing = ingest_asset(d, source=src, ledger_path=ledger_path)
        assert ing["ok"], ing["diagnostics"]

    obj_path = download_polyhaven_mesh("Barrel_01", mesh_dir / "Barrel_01")
    print("Mesh saved:", obj_path, flush=True)


if __name__ == "__main__":
    main()
