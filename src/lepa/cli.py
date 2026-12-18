"""Command-line interface for Lepa returning {ok, data, diagnostics, cost} JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from lepa.capture import process_capture
from lepa.compiler import compile_material
from lepa.diagnostics import Diagnostic, make_response
from lepa.io_utils import write_png_deterministic
from lepa.judge import judge_material
from lepa.ledger import export_raw_asset, ingest_asset
from lepa.masks import bake_mesh_masks


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lepa", description="Lepa material builder CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a material asset folder into the ledger")
    p_ing.add_argument("folder")
    p_ing.add_argument("--source", required=True, choices=["polyhaven", "ambientcg", "capture", "user-fab", "synthetic"])
    p_ing.add_argument("--ledger", default="ledger.json")
    p_ing.add_argument("--id", dest="asset_id")
    p_ing.add_argument("--url")
    p_ing.add_argument("--licence")
    p_ing.add_argument("--ai-usage", dest="ai_usage")
    p_ing.add_argument("--physical-size-m", type=float, dest="physical_size_m")
    p_ing.add_argument("--generator")
    p_ing.add_argument("--seed", type=int)

    p_exp = sub.add_parser("export-raw", help="Export raw asset files if redistribute=true")
    p_exp.add_argument("asset_id")
    p_exp.add_argument("dest_dir")
    p_exp.add_argument("--ledger", default="ledger.json")

    p_cap = sub.add_parser("capture", help="Process cross/parallel polarised RAW captures")
    p_cap.add_argument("folder")
    p_cap.add_argument("--out", required=True)
    p_cap.add_argument("--ledger", default=None)
    p_cap.add_argument("--allow-jpeg", action="store_true")

    p_msk = sub.add_parser("masks", help="Compute and bake mesh masks")
    p_msk.add_argument("mesh_path")
    p_msk.add_argument("--out", required=True)
    p_msk.add_argument("--resolution", type=int, default=512)
    p_msk.add_argument("--padding", type=int, default=8)
    p_msk.add_argument("--samples", type=int, default=32)

    p_bld = sub.add_parser("build", help="Compile a lepa spec JSON into .mtlx + 4K maps")
    p_bld.add_argument("spec_path")
    p_bld.add_argument("--out", required=True)
    p_bld.add_argument("--ledger", default="ledger.json")
    p_bld.add_argument("--mesh", default=None)
    p_bld.add_argument("--resolution", type=int, default=None)

    p_jdg = sub.add_parser("judge", help="Run deterministic quality and provenance judge")
    p_jdg.add_argument("material_dir")
    p_jdg.add_argument("--ledger", default="ledger.json")
    p_jdg.add_argument("--export-mode", choices=["standard", "training"], default="standard")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        overrides = {
            k: v
            for k, v in {
                "id": args.asset_id,
                "url": args.url,
                "licence": args.licence,
                "ai_usage": args.ai_usage,
                "physical_size_m": args.physical_size_m,
                "generator": args.generator,
                "seed": args.seed,
            }.items()
            if v is not None
        }
        res = ingest_asset(args.folder, source=args.source, ledger_path=args.ledger, overrides=overrides or None)
    elif args.command == "export-raw":
        res = export_raw_asset(args.asset_id, args.dest_dir, ledger_path=args.ledger)
    elif args.command == "capture":
        res = process_capture(args.folder, args.out, ledger_path=args.ledger, allow_jpeg=args.allow_jpeg)
    elif args.command == "masks":
        res = bake_mesh_masks(args.mesh_path, resolution=args.resolution, padding_px=args.padding, ao_samples=args.samples)
        if res["ok"]:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            saved_paths = {}
            for name, arr in sorted(res["data"]["masks"].items()):
                p = out_dir / f"{name}.png"
                write_png_deterministic(p, arr)
                saved_paths[name] = str(p)
            res["data"] = {
                "has_uvs": res["data"]["has_uvs"],
                "triplanar_required": res["data"]["triplanar_required"],
                "resolution": res["data"]["resolution"],
                "files": saved_paths,
            }
    elif args.command == "build":
        sp = Path(args.spec_path)
        if not sp.exists():
            res = make_response(
                ok=False,
                data=None,
                diagnostics=[
                    Diagnostic(
                        code="MISSING_FILE",
                        path=str(sp),
                        message=f"Spec file '{sp}' does not exist.",
                        expected="existing JSON spec file",
                        got="<missing>",
                        fix="Pass a valid material spec JSON file path.",
                    )
                ],
                cost={},
            )
        else:
            spec = json.loads(sp.read_text(encoding="utf-8"))
            res = compile_material(
                spec,
                args.out,
                ledger_path=args.ledger,
                mesh_path=args.mesh,
                resolution_override=args.resolution,
                package_dir=sp.parent,
            )
    elif args.command == "judge":
        res = judge_material(args.material_dir, ledger_path=args.ledger, export_mode=args.export_mode)
    else:
        res = make_response(ok=False, data=None, diagnostics=[], cost={})

    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
