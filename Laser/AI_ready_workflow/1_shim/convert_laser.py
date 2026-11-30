#!/usr/bin/env python3
"""Convert Phoenix laser/target files, joining overflow segments per run.

Examples:
  python convert_laser.py /path/to/laser --out-dir /path/to/new_bp_output --dry-run
  python convert_laser.py /path/to/laser --out-dir /path/to/new_bp_output
  python convert_laser.py segment1.h5 segment2.h5 --stream laser --out-dir output
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from laser_shim import convert_run, group_runs


def discover_inputs(inputs: list[str]) -> list[Path]:
    """Search acquisition date folders and target_data, excluding derived trees."""
    found: set[Path] = set()
    for item in inputs:
        path = Path(item).resolve()
        if path.is_file():
            if path.suffix.lower() not in {".h5", ".hdf5"}:
                raise ValueError(f"Not an HDF5 file: {path}")
            found.add(path)
        elif path.is_dir():
            # Older acquisitions also live directly in the data root.
            found.update(p.resolve() for p in path.iterdir()
                         if p.is_file() and p.suffix.lower() in {".h5", ".hdf5"})
            # Explicit date/target directories can contain nested acquisitions.
            roots = [path] if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.name) or path.name == "target_data" else [
                p for p in path.iterdir() if p.is_dir() and (re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.name) or p.name == "target_data")]
            if not roots:
                roots = [path]
            for root in roots:
                for candidate in root.rglob("*"):
                    relative = candidate.relative_to(root)
                    if any(part.startswith(".") or part.lower() in {"documentation", "older_data", "bp_output", "compression", "__pycache__"}
                           or part.lower().startswith(("campaign", "mlrun", "bp_output")) or part.lower().endswith((".bp", ".bp5")) for part in relative.parts[:-1]):
                        continue
                    if candidate.is_file() and candidate.suffix.lower() in {".h5", ".hdf5"}:
                        found.add(candidate.resolve())
        else:
            raise FileNotFoundError(path)
    if not found:
        raise ValueError("No acquisition HDF5 files found")
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="HDF5 files, acquisition directories, or laser data root")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stream", choices=["auto", "laser", "target"], default="auto")
    parser.add_argument("--metadata", type=Path, help="Optional JSON with facility, author, instruments, classifications, units, etc.")
    parser.add_argument("--dry-run", action="store_true", help="Show grouping and actual iteration counts without writing")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-checksums", action="store_true", help="Skip reading entire source files for SHA256 provenance")
    args = parser.parse_args(argv)
    metadata = json.loads(args.metadata.read_text()) if args.metadata else {}
    groups = group_runs(discover_inputs(args.inputs), stream=args.stream, inspect_records=False)
    errors = 0
    for sources in groups:
        first = sources[0]
        output = args.out_dir / f"{first.stream}-run-{first.run_number}-{first.date}.bp5"
        summary = {"output": str(output), "stream": first.stream, "runNumber": first.run_number,
                   "sourceFiles": [str(s.path) for s in sources],
                   "recordedEventCount": sum(len(s.rows) for s in sources),
                   "unusedAllocatedRows": sum(s.allocated_rows-len(s.rows) for s in sources)}
        if args.dry_run:
            print(json.dumps({**summary, "status": "planned"}))
            continue
        if output.exists() and args.skip_existing:
            print(json.dumps({**summary, "status": "skippedExisting"}))
            continue
        try:
            result = convert_run([s.path for s in sources], output, stream=first.stream,
                                 metadata=metadata, checksums=not args.no_checksums)
            print(json.dumps({**result, "status": "converted"}))
        except Exception as exc:
            errors += 1
            print(json.dumps({**summary, "status": "failed", "error": str(exc)}), file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
