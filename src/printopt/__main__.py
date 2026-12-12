"""Start the app:  python -m printopt [part file or project]"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="printopt", description="Make 3D printed parts stronger.")
    parser.add_argument("file", nargs="?", help="part file (STEP, STL, 3MF...) or .printopt project to open")
    parser.add_argument("--sample", choices=["bracket", "clevis"], help="open a built-in sample part")
    # For automated testing:
    parser.add_argument("--screenshot", help=argparse.SUPPRESS)
    parser.add_argument("--select", type=int, action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--case", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--analyze", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--find", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--compare", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--optimize", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--export", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    from .app import run

    return run(args.file, screenshot=args.screenshot, select=args.select, sample=args.sample, case=args.case,
               analyze=args.analyze, optimize=args.optimize, export=args.export, find=args.find,
               compare=args.compare)


if __name__ == "__main__":
    sys.exit(main())
