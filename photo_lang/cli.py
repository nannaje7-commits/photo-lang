import argparse
import json
import sys
from pathlib import Path

from .engine import LANGUAGE
from .extensions import configured_engine, parse_assets
from .raster import Raster, stats
from .syntax import PhotoError


def main(argv=None):
    parser = argparse.ArgumentParser(prog="photo", description="Photo programming language and raster engine")
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run", help="render a .photo program")
    run.add_argument("program", type=Path)
    run.add_argument("-i", "--input", type=Path)
    run.add_argument("-o", "--out", type=Path, required=True)
    run.add_argument("--asset", action="append", default=[], metavar="NAME=PATH")
    check = subs.add_parser("check", help="check syntax, name bindings and known argument counts without rendering")
    check.add_argument("program", type=Path)
    inspect = subs.add_parser("inspect", help="measure decoded pixels")
    inspect.add_argument("image", type=Path)
    ops = subs.add_parser("ops", help="show language reference and operator catalogue")
    ops.add_argument("--json", action="store_true")
    for command in (run, ops, check):
        command.add_argument("--plugin", action="append", default=[], metavar="MODULE_OR_PY")
        command.add_argument("--photocraft", metavar="CLI_OR_APPIMAGE")
        command.add_argument("--lib", action="append", default=[], metavar="FILE.photo", help="load public Photo operators")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            print(json.dumps(stats(Raster.open(args.image)), indent=2))
        else:
            engine = configured_engine(args.plugin, args.photocraft, args.lib)
            if args.command == "check":
                program = engine.prepare(args.program.read_text(encoding="utf-8"), mode="check")
                print(f"OK · {len(program.statements)} statements")
            elif args.command == "ops":
                catalog = engine.catalog()
                if args.json:
                    print(json.dumps({"language": LANGUAGE, "operations": catalog}, indent=2))
                else:
                    print(LANGUAGE)
                    for op in catalog.values():
                        print(f"  {op['signature']}  {op['description']}")
            else:
                program = engine.prepare(args.program.read_text(encoding="utf-8"))
                assets = {k: Raster.open(v) for k, v in parse_assets(args.asset).items()}
                original = Raster.open(args.input) if args.input else None
                engine.render(program, original, assets).save(args.out)
                print(args.out)
        return 0
    except (OSError, PhotoError, ValueError) as exc:
        print(f"photo: {exc}", file=sys.stderr)
        return 1
