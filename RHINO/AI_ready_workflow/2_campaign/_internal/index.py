"""Build an index in a temporary file before replacing the authoritative ACX."""
import shlex
import glob
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from .publish import find_archives

def index_path(spec):
    store = Path(spec["PUBLISH_CAMPAIGN_STORE"]).expanduser().resolve()
    path = Path(spec["CAMPAIGN_INDEX"]).expanduser()
    path = path if path.is_absolute() else store / path
    if not str(path).endswith(".acx"):
        path = Path(str(path) + ".acx")
    return path

def create_index(spec, *, dry_run=False, archives=None):
    store = Path(spec["PUBLISH_CAMPAIGN_STORE"]).expanduser().resolve()
    archives = find_archives(store, spec["ARCHIVE_PREFIX"]) if archives is None else archives
    if not archives:
        raise ValueError("No archives selected for indexing")
    names = [glob.escape(str(path.relative_to(store))) for path in archives]
    destination = index_path(spec)
    if dry_run:
        temporary = destination.with_name(f".{destination.stem}-temporary.acx")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        workspace = tempfile.TemporaryDirectory(prefix=f".{destination.stem}-", dir=destination.parent)
        temporary = Path(workspace.name) / destination.name
    try:
        commands = [
            ["hpc_campaign", "index", "-w", "-s", str(store), str(temporary), "add", *names],
            ["hpc_campaign", "index", "-s", str(store), str(temporary), "ls"],
        ]
        for command in commands:
            print("  Command : " + shlex.join(command))
            if not dry_run:
                subprocess.run(command, cwd=store, check=True)
        if not dry_run:
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError(f"Index command produced no ACX: {temporary}")
            with sqlite3.connect(f"{temporary.as_uri()}?mode=ro", uri=True) as connection:
                if connection.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                    raise RuntimeError("New index failed SQLite integrity check")
                count = connection.execute("SELECT count(*) FROM archives").fetchone()[0]
                if count != len(names):
                    raise RuntimeError(f"Expected {len(names)} indexed archives, found {count}")
            temporary.replace(destination)
        print(f"  {'Would replace' if dry_run else 'Index ready'}: {destination}")
    finally:
        if not dry_run:
            workspace.cleanup()
    return destination
