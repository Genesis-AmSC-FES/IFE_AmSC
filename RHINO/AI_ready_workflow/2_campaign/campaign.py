#!/usr/bin/env python
"""Single entry point for the RHINO campaign workflow."""
import argparse
import subprocess
import sys
import sqlite3
from pathlib import Path
from _internal.config import load_spec, check_tools
from _internal.archives import create_archives, plan_archives
from _internal.publish import publish_campaign
from _internal.index import create_index
from _internal.models import create_model_campaign

DEFAULT_SPEC = Path(__file__).with_name("campaign_spec.json")

def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("build", "Create dated ACAs, publish them, and build their index"),
        ("archive", "Create dated ACAs, with optional TAR replicas"),
        ("publish", "Publish existing prefix-matching ACAs, including models"),
        ("index", "Index all published prefix-matching ACAs, including models"),
        ("model", "Create the separate model ACA from completed MLflow records"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="Campaign JSON specification")
        command.add_argument("--dry-run", action="store_true", help="Validate and print planned commands without writing files")
        if name in {"build", "archive"}:
            command.add_argument("--tar", action=argparse.BooleanOptionalAction, default=False, help="Create/check TARs, index them, and register replicas (default: disabled)")
            command.add_argument("--rebuild-tars", action="store_true", help="Replace existing TARs and sidecars; requires --tar")
    return result

def run(args):
    stage = "validation"
    try:
        tar = getattr(args, "tar", False)
        if getattr(args, "rebuild_tars", False) and not tar:
            raise ValueError("--rebuild-tars requires --tar")
        spec = load_spec(args.spec, args.command, tar=tar)
        check_tools(args.command, tar=tar)
        if args.command in {"build", "archive"}:
            plan_archives(spec, tar=tar)  # Validate names and paths before any writes.
        stage = args.command
        if args.command in {"build", "archive"}:
            stage = "archive"
            print("\n[archive]")
            archives = create_archives(spec, dry_run=args.dry_run, tar=tar, rebuild_tars=args.rebuild_tars)
            if args.command == "archive":
                return 0
            stage = "publish"
            print("\n[publish]")
            published = publish_campaign(spec, dry_run=args.dry_run, archives=archives)
            stage = "index"
            print("\n[index]")
            store = Path(spec["PUBLISH_CAMPAIGN_STORE"]).expanduser().resolve()
            indexed = {path.name: path for path in published}
            if store.is_dir():
                indexed.update({path.name: path for path in store.iterdir()
                                if path.is_file() and path.name.startswith(spec["ARCHIVE_PREFIX"] + "-") and path.suffix == ".aca"})
            index = create_index(spec, dry_run=args.dry_run, archives=[indexed[name] for name in sorted(indexed)])
            print(f"\n{'Planned' if args.dry_run else 'Complete'}: {len(archives)} dated ACA(s); TAR {'enabled' if tar else 'disabled'}; index {index}")
        elif args.command == "publish":
            publish_campaign(spec, dry_run=args.dry_run)
        elif args.command == "index":
            create_index(spec, dry_run=args.dry_run)
        else:
            create_model_campaign(spec, dry_run=args.dry_run)
    except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error, subprocess.CalledProcessError) as error:
        print(f"ERROR [{stage}]: {error}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
