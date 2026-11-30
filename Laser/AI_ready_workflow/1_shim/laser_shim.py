"""Public API and coordinator for Phoenix laser/target conversion.

Follow convert_run() below to see the complete workflow. Implementation lives in:
  conversion/reader.py -- HDF5 layout, recorded rows, data access and overflow grouping
  conversion/schema.py -- schema section builders, field mappings, units and grids
  conversion/writer.py -- openPMD/BP5 serialization and completed-output publication

The established imports from laser_shim remain available for notebooks/scripts.
Use convert_laser.py for the command line interface.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import subprocess
from typing import Any, Mapping, Sequence

from conversion import __version__
from conversion.reader import Record, Source, read_source, read_run, group_runs
from conversion.schema import (
    SCHEMA_URI, _now, build_facility, build_pv_inventory, build_instruments,
    build_scan, build_experiment_settings, build_run, build_provenance,
    build_sections, build_iteration, build_record, build_mesh_metadata,
    build_root_attributes, build_people,
)
from conversion.writer import write_series

__all__ = [
    "Record", "Source", "read_source", "read_run", "group_runs", "convert_run",
    "build_facility", "build_pv_inventory", "build_instruments", "build_scan",
    "build_experiment_settings", "build_run", "build_provenance", "build_sections",
    "build_iteration", "build_record", "build_mesh_metadata", "build_root_attributes",
    "build_people",
]


def _conversion_metadata(metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Capture the running converter's exact code; only claim a matching Git commit."""
    result = dict(metadata or {})
    project = Path(__file__).resolve().parent
    paths = [project / "laser_shim.py", project / "convert_laser.py", *sorted((project / "conversion").glob("*.py"))]
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(project).as_posix()
        digest.update(relative.encode() + b"\0" + path.read_bytes() + b"\0")
    result.update(codeChecksum=digest.hexdigest(), codeFiles=[p.relative_to(project).as_posix() for p in paths])

    def git(*args: str) -> str | None:
        try:
            completed = subprocess.run(["git", "-C", str(project), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return completed.stdout.strip() if completed.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    result["repositoryCommit"] = head or ""
    root = git("rev-parse", "--show-toplevel")
    status = "unversioned"
    if root:
        # git -C project interprets pathspecs and reports filenames relative to
        # that directory, even when the repository starts several levels above.
        names = [p.relative_to(project).as_posix() for p in paths]
        tracked = set((git("ls-files", "--", *names) or "").splitlines())
        changes = git("status", "--porcelain", "--", *names)
        status = "untracked" if not set(names).issubset(tracked) else "unavailable" if changes is None else "modified" if changes else "clean"
    if "softwareCommit" not in result:
        result["softwareCommit"] = head if head and status == "clean" else ""
        result["softwareCommitStatus"] = status
    else:
        result["softwareCommitStatus"] = "supplied"
    return result


def convert_run(source_files: Sequence[str | Path], output_path: str | Path, *, stream: str,
                metadata: Mapping[str, Any] | None = None, checksums: bool = True) -> dict[str, Any]:
    """Read one logical run, assemble its schema, and write one BP5 Series.

    source_files must contain all overflow segments for that run and stream.
    Existing output is never overwritten. Only recorded events become iterations.
    """
    started = _now()
    metadata = _conversion_metadata(metadata)

    # 1. Interpret source data and order compatible overflow segments.
    sources = read_run(source_files, stream=stream)
    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(output)

    # 2. Build ordinary dictionaries for each section of the schema.
    sections = build_sections(sources, metadata, started_at=started, checksums=checksums)

    # 3. Serialize event by event and publish the completed Series.
    return write_series(sources, output, sections, metadata, started_at=started)
