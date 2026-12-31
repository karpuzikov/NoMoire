"""Command line: python -m descreen scan.jpg folder ... [-o OUTPUT_FOLDER]"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import ai, engine, files, patterns, places, report


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="descreen", description="Remove moiré and print dots from whole scans.")
    parser.add_argument("inputs", nargs="+", type=Path, help="scans or folders of scans")
    parser.add_argument("-o", "--output", type=Path,
                        help="output folder (default: next to each scan, with _clean_filter, _clean_reverse or _clean_ai_… added)")
    defaults = engine.Settings()
    parser.add_argument("--strength", type=float, default=defaults.strength, help="0 to 2")
    parser.add_argument("--sharpen", type=float, default=defaults.sharpen, help="0 to 2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reverse", action="store_true",
                      help="run the printing process backwards instead of filtering (slower, needs PyTorch)")
    mode.add_argument("--ai", choices=list(ai.MODELS),
                      help="use a local AI model instead of filtering (downloaded once, needs PyTorch)")
    parser.add_argument("--force", action="store_true",
                        help="also descreen scans whose dots are faint or only in small spots")
    args = parser.parse_args(argv)
    settings = engine.Settings(args.strength, args.sharpen, args.ai or ("reverse" if args.reverse else "filter"))

    paths = [p for item in args.inputs for p in (files.scans_in(item) if item.is_dir() else [item])]
    failed, log = 0, places.Log("run")
    log.write(f"Command line: {settings}, force {args.force}, {len(paths)} scans")

    def tell(text, where=sys.stdout):
        log.write(text)
        print(text, file=where)
    for path in paths:
        start = time.perf_counter()
        try:
            scan = files.load(path)
            pattern = patterns.detect(scan.pixels, scan.dpi)
            result = engine.process(scan.pixels, pattern, settings, args.force)
            target = files.default_output(path, args.output, engine.method_used(pattern, settings, args.force))
            changed = result is not scan.pixels
            if changed:
                files.save(target, replace(scan, pixels=result), path)
            note = "" if changed else " Skipped, no file written."
            if pattern.kind == patterns.UNKNOWN:
                extra = report.default_output(path, args.output)
                report.save(extra, path, scan, pattern)
                note += f" UNKNOWN PATTERN: send {extra.name} to Claude to have it added."
        except (OSError, ValueError, RuntimeError) as error:
            failed += 1
            tell(f"{path.name}: failed, {places.reason(error)}", sys.stderr)
            continue
        tell(f"{path.name}{f' -> {target.name}' if changed else ''} ({time.perf_counter() - start:.1f} s). "
              f"{pattern.describe()}.{note}")
    if not paths:
        tell("No scans found.", sys.stderr)
    log.close()
    if log.problem:
        print(f"No log was written: {log.problem}", file=sys.stderr)
    return 1 if failed or not paths else 0
