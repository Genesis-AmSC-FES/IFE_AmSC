"""Shared campaign specification validation and dependency checks."""
import json
import shutil
import subprocess
from pathlib import Path

TAR_SYSTEMS = {"Kronos", "HPSS", "fs", "https", "S3"}
FIELDS = {
    "archive": ("RHINO_DATA_ROOT", "CAMPAIGN_STORE", "ARCHIVE_PREFIX"),
    "publish": ("CAMPAIGN_STORE", "PUBLISH_CAMPAIGN_STORE", "ARCHIVE_PREFIX"),
    "index": ("PUBLISH_CAMPAIGN_STORE", "ARCHIVE_PREFIX", "CAMPAIGN_INDEX"),
    "model": ("CAMPAIGN_STORE", "MODEL_CAMPAIGN_ARCHIVE", "MODEL_PROVENANCE_ROOT", "MODEL_RUN_RECORD_DIR"),
}

def load_spec(path, stage, *, tar=False):
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        spec = json.load(stream)
    if not isinstance(spec, dict):
        raise ValueError("Campaign specification must be a JSON object")
    stages = ("archive", "publish", "index") if stage == "build" else (stage,)
    required = {key for item in stages for key in FIELDS[item]}
    if tar:
        required.update(("TAR_OUTPUT_DIR", "TAR_PREFIX", "TAR_STORAGE_SYSTEM", "TAR_STORAGE_HOST"))
    for key in sorted(required):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    for key in ("ARCHIVE_PREFIX", "TAR_PREFIX", "MODEL_CAMPAIGN_ARCHIVE"):
        if key in required and (Path(spec[key]).name != spec[key] or spec[key] in {".", ".."}):
            raise ValueError(f"{key} must be a name without directory components")
    if "MODEL_CAMPAIGN_ARCHIVE" in required and not spec["MODEL_CAMPAIGN_ARCHIVE"].endswith(".aca"):
        raise ValueError("MODEL_CAMPAIGN_ARCHIVE must end in .aca")
    if "archive" in stages:
        entries = spec.get("INPUT_DIRS")
        if not isinstance(entries, list) or not entries or not all(isinstance(x, str) and x.strip() for x in entries):
            raise ValueError("INPUT_DIRS must be a non-empty list of directory names")
    if tar and spec["TAR_STORAGE_SYSTEM"] not in TAR_SYSTEMS:
        raise ValueError(f"TAR_STORAGE_SYSTEM must be one of {sorted(TAR_SYSTEMS)}")
    if "publish" in stages:
        if Path(spec["CAMPAIGN_STORE"]).expanduser().resolve() == Path(spec["PUBLISH_CAMPAIGN_STORE"]).expanduser().resolve():
            raise ValueError("Source and published campaign stores must differ")
    return spec

def check_tools(stage, *, tar=False):
    tools = {"hpc_campaign"} if stage != "publish" else set()
    if stage in {"build", "publish"}:
        tools.add("rsync")
    if tar:
        tools.add("tar")
    missing = sorted(tool for tool in tools if shutil.which(tool) is None)
    if missing:
        raise RuntimeError(f"Required executable(s) missing from PATH: {', '.join(missing)}")
    if stage in {"build", "index"}:
        subprocess.run(["hpc_campaign", "index", "--help"], check=True, stdout=subprocess.DEVNULL)
