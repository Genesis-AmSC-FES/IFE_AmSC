"""Build the RHINO feature table using settings in feature_spec.json."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
from _feature.pipeline import build

DEFAULT_SPEC = Path(__file__).with_name("feature_spec.json")

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="Feature JSON specification (default: beside this script)")
    parser.add_argument("--dry-run", action="store_true", help="Validate settings and SQL without reading arrays or writing outputs")
    args = parser.parse_args()
    try:
        build(args.spec, dry_run=args.dry_run)
    except Exception as error:
        print(f"Feature build failed: {error}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
