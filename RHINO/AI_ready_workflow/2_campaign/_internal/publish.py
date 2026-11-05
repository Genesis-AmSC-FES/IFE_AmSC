"""Publish ACA metadata with checksum verification; TAR payloads stay in place."""
import hashlib
import shlex
import subprocess
from pathlib import Path

def sha256_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def find_archives(store, prefix):
    if not store.is_dir():
        raise FileNotFoundError(f"Campaign store does not exist: {store}")
    archives = sorted(p for p in store.iterdir() if p.is_file() and p.name.startswith(prefix + "-") and p.suffix == ".aca")
    if not archives:
        raise FileNotFoundError(f"No {prefix}-*.aca archives in {store}")
    return archives

def publish_campaign(spec, *, dry_run=False, archives=None):
    source = Path(spec["CAMPAIGN_STORE"]).expanduser().resolve()
    target = Path(spec["PUBLISH_CAMPAIGN_STORE"]).expanduser().resolve()
    if source == target:
        raise ValueError("Source and published campaign stores must differ")
    archives = find_archives(source, spec["ARCHIVE_PREFIX"]) if archives is None else archives
    if not archives:
        raise ValueError("No archives selected for publication")
    command = ["rsync", "-a", "--checksum", "--itemize-changes", *map(str, archives), str(target) + "/"]
    print("  Command : " + shlex.join(command))
    if not dry_run:
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)
        for archive in archives:
            published = target / archive.name
            if not published.is_file() or sha256_digest(archive) != sha256_digest(published):
                raise RuntimeError(f"Published checksum verification failed: {published}")
            print(f"  Verified: {published}")
    return [target / archive.name for archive in archives]
