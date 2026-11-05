"""Create RHINO TAR and HPC Campaign archives from a JSON specification."""

from __future__ import annotations

import hashlib
import re
import shlex
import subprocess
import tarfile
from pathlib import Path
from typing import Any


RUN_ID_PATTERN = re.compile(r"\d{2}-\d{2}-\d{2}.*")


def resolve_from_root(data_root: Path, configured_path: str) -> Path:
    """Resolve a configured path relative to the RHINO data root."""
    path = Path(configured_path).expanduser()
    return path if path.is_absolute() else data_root / path


def validate_input_directories(
    data_root: Path, input_directories: list[str]
) -> list[Path]:
    """Resolve input directories and ensure each one exists under the data root."""
    resolved: list[Path] = []
    for configured_directory in input_directories:
        configured_path = Path(configured_directory)
        if configured_path.is_absolute():
            raise ValueError(
                f"INPUT_DIRS entries must be relative: {configured_directory}"
            )
        directory = (data_root / configured_path).resolve()
        try:
            directory.relative_to(data_root)
        except ValueError as error:
            raise ValueError(
                f"INPUT_DIRS entry escapes RHINO_DATA_ROOT: "
                f"{configured_directory}"
            ) from error
        if not directory.is_dir():
            raise FileNotFoundError(f"BP5 input directory does not exist: {directory}")
        resolved.append(directory)
    return resolved


def discover_datasets(input_directories: list[Path]) -> list[Path]:
    """Return all top-level BP5 datasets in deterministic order."""
    datasets: list[Path] = []
    for directory in input_directories:
        print(f"Scanning directory: {directory}")
        datasets.extend(directory.glob("*.bp5"))
    return sorted(datasets, key=lambda path: str(path))


def run_id_from_path(dataset: Path) -> str:
    """Derive a RHINO run identifier from a BP5 dataset name."""
    match = RUN_ID_PATTERN.search(dataset.stem)
    return match.group(0) if match else dataset.stem


def run_command(command: list[str], *, cwd: Path, dry_run: bool) -> None:
    """Display and optionally execute one external command."""
    print(f"  Command : {shlex.join(command)}")
    if not dry_run:
        subprocess.run(command, cwd=cwd, check=True)


def sha256_digest(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksum(tar_path: Path) -> Path:
    """Write a sha256sum-compatible checksum file for a TAR archive."""
    checksum_path = tar_path.with_name(f"{tar_path.name}.sha256")
    checksum_path.write_text(
        f"{sha256_digest(tar_path)}  {tar_path.name}\n",
        encoding="utf-8",
    )
    return checksum_path


def verify_checksum(tar_path: Path) -> None:
    """Raise an error if a TAR archive does not match its checksum sidecar."""
    checksum_path = tar_path.with_name(f"{tar_path.name}.sha256")
    if not checksum_path.is_file():
        raise FileNotFoundError(
            f"Existing TAR has no checksum file: {checksum_path}. "
            "Use --rebuild-tars to replace it."
        )

    fields = checksum_path.read_text(encoding="utf-8").strip().split(maxsplit=1)
    if len(fields) != 2 or fields[1].lstrip(" *") != tar_path.name:
        raise ValueError(f"Invalid checksum file: {checksum_path}")
    actual = sha256_digest(tar_path)
    if actual != fields[0].lower():
        raise ValueError(
            f"SHA-256 verification failed for {tar_path}. "
            "Use --rebuild-tars to replace it."
        )


def tar_path_for_directory(
    input_directory: Path, tar_output_dir: Path, tar_prefix: str
) -> Path:
    """Return the TAR path associated with one configured input directory."""
    return tar_output_dir / f"{tar_prefix}-{input_directory.name}.tar"


def validate_tar_members(
    tar_path: Path, datasets: list[Path], data_root: Path
) -> None:
    """Ensure an existing TAR contains only the datasets assigned to its ACA."""
    expected = {
        str(dataset.relative_to(data_root)).rstrip("/") for dataset in datasets
    }
    found: set[str] = set()

    with tarfile.open(tar_path, "r") as archive:
        for member in archive:
            member_name = member.name.removeprefix("./").rstrip("/")
            matching_dataset = next(
                (
                    dataset
                    for dataset in expected
                    if member_name == dataset
                    or member_name.startswith(f"{dataset}/")
                ),
                None,
            )
            if matching_dataset is None:
                raise ValueError(
                    f"Existing TAR contains a path not present in its ACA: "
                    f"{member.name}. Use --rebuild-tars to replace {tar_path}."
                )
            found.add(matching_dataset)

    missing = expected - found
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(
            f"Existing TAR is missing ACA datasets: {missing_list}. "
            f"Use --rebuild-tars to replace {tar_path}."
        )


def create_tar_archives(
    *,
    archive_datasets: dict[str, list[Path]],
    data_root: Path,
    tar_output_dir: Path,
    tar_prefix: str,
    rebuild_tars: bool,
    dry_run: bool,
) -> dict[str, Path]:
    """Create, verify, and index one TAR from each ACA's dataset list."""
    tar_paths: dict[str, Path] = {}
    seen_paths: set[Path] = set()

    if not dry_run:
        tar_output_dir.mkdir(parents=True, exist_ok=True)

    for archive, datasets in archive_datasets.items():
        dataset_directories = {dataset.parent for dataset in datasets}
        if len(dataset_directories) != 1:
            raise ValueError(
                f"Campaign archive {archive} spans multiple date directories"
            )
        input_directory = next(iter(dataset_directories))
        relative_datasets = [dataset.relative_to(data_root) for dataset in datasets]
        tar_path = tar_path_for_directory(
            input_directory, tar_output_dir, tar_prefix
        )
        checksum_path = tar_path.with_name(f"{tar_path.name}.sha256")
        index_path = tar_path.with_name(f"{tar_path.name}.idx")

        if tar_path in seen_paths:
            raise ValueError(
                f"Multiple campaign archives produce the same TAR name: {tar_path}"
            )
        seen_paths.add(tar_path)
        tar_paths[archive] = tar_path
        if tar_output_dir.is_relative_to(input_directory):
            raise ValueError(
                f"TAR_OUTPUT_DIR cannot be inside a directory being archived: "
                f"{input_directory}"
            )

        print(f"\nPreparing TAR for {archive}:")
        print(f"  Datasets: {len(relative_datasets)}")
        create_tar = rebuild_tars or not tar_path.exists()
        if create_tar:
            run_command(
                [
                    "tar",
                    "-cf",
                    str(tar_path),
                    *(str(dataset) for dataset in relative_datasets),
                ],
                cwd=data_root,
                dry_run=dry_run,
            )
            print(f"  Checksum: {checksum_path}")
            if not dry_run:
                write_checksum(tar_path)
        else:
            print(f"  Reusing  : {tar_path}")
            if not checksum_path.is_file():
                raise FileNotFoundError(
                    f"Existing TAR has no checksum file: {checksum_path}. "
                    "Use --rebuild-tars to replace it."
                )
            if dry_run:
                print(f"  Verify   : {checksum_path}")
            else:
                verify_checksum(tar_path)
                validate_tar_members(tar_path, datasets, data_root)
                print(f"  Verified : {checksum_path}")
                print("  Contents : match ACA dataset list")

        index_is_stale = (
            tar_path.exists()
            and index_path.exists()
            and tar_path.stat().st_mtime_ns > index_path.stat().st_mtime_ns
        )
        if create_tar or not index_path.exists() or index_is_stale:
            run_command(
                ["hpc_campaign", "taridx", str(tar_path), str(index_path)],
                cwd=data_root,
                dry_run=dry_run,
            )
        else:
            print(f"  Reusing  : {index_path}")

    return tar_paths

def archive_name_for_directory(
    input_directory: Path, archive_prefix: str
) -> str:
    """Return the dated campaign archive name for one input directory."""
    return f"{archive_prefix}-{input_directory.name}.aca"


def create_campaign_archives(
    *,
    datasets: list[Path],
    input_directories: list[Path],
    data_root: Path,
    campaign_store: Path,
    archive_prefix: str,
    dry_run: bool,
) -> dict[str, list[Path]]:
    """Create one campaign archive for each dated input directory."""
    archive_datasets: dict[str, list[Path]] = {}

    for input_directory in input_directories:
        archive = archive_name_for_directory(input_directory, archive_prefix)
        dated_datasets = [
            dataset for dataset in datasets if dataset.parent == input_directory
        ]
        if not dated_datasets:
            print(f"\nSkipping empty date directory: {input_directory}")
            continue
        archive_datasets[archive] = dated_datasets

        for dataset_number, dataset in enumerate(dated_datasets):
            relative_dataset = dataset.relative_to(data_root)
            run_id = run_id_from_path(dataset)

            print("\nAdding dataset:")
            print(f"  File    : {relative_dataset}")
            print(f"  Run ID  : {run_id}")
            print(f"  Archive : {archive}")

            command = [
                "hpc_campaign",
                "manager",
                "--campaign_store",
                str(campaign_store),
                archive,
            ]
            if dataset_number == 0:
                command.append("--truncate")
            command.extend(["data", str(relative_dataset), "--name", run_id])
            run_command(command, cwd=data_root, dry_run=dry_run)

    return archive_datasets


def register_tar_replicas(
    *,
    archive_datasets: dict[str, list[Path]],
    tar_paths: dict[str, Path],
    data_root: Path,
    campaign_store: Path,
    storage_system: str,
    storage_host: str,
    dry_run: bool,
) -> None:
    """Register the one NERSC TAR copy associated with each campaign archive."""
    for archive in archive_datasets:
        tar_path = tar_paths[archive]
        index_path = tar_path.with_name(f"{tar_path.name}.idx")
        print("\nRegistering NERSC TAR replicas:")
        print(f"  Archive : {archive}")
        print(f"  TAR     : {tar_path}")
        command = [
            "hpc_campaign",
            "manager",
            "--campaign_store",
            str(campaign_store),
            archive,
            "add-archival-storage",
            storage_system,
            storage_host,
            str(tar_path.parent),
            tar_path.name,
            str(index_path),
        ]
        run_command(command, cwd=data_root, dry_run=dry_run)

def plan_archives(spec, *, tar=False):
    """Validate all input and output names before creating any artifacts."""
    root = Path(spec["RHINO_DATA_ROOT"]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"RHINO data root does not exist: {root}")
    directories = validate_input_directories(root, spec["INPUT_DIRS"])
    if len(set(directories)) != len(directories):
        raise ValueError("INPUT_DIRS contains duplicate directories")
    names = [archive_name_for_directory(d, spec["ARCHIVE_PREFIX"]) for d in directories]
    if len(set(names)) != len(names):
        raise ValueError("Input directories must have unique final directory names")
    datasets = discover_datasets(directories)
    if not datasets:
        raise FileNotFoundError("No .bp5 datasets were discovered")
    if tar:
        output = resolve_from_root(root, spec["TAR_OUTPUT_DIR"]).resolve()
        for directory in directories:
            if output.is_relative_to(directory):
                raise ValueError(f"TAR_OUTPUT_DIR cannot be inside an input directory: {directory}")
    return root, directories, datasets


def create_archives(spec, *, dry_run=False, tar=False, rebuild_tars=False):
    """Create dated ACAs; TAR creation and replica registration are opt-in."""
    if rebuild_tars and not tar:
        raise ValueError("--rebuild-tars requires --tar")
    root, directories, datasets = plan_archives(spec, tar=tar)
    store = Path(spec["CAMPAIGN_STORE"]).expanduser().resolve()
    if not dry_run:
        store.mkdir(parents=True, exist_ok=True)
    archive_datasets = create_campaign_archives(
        datasets=datasets, input_directories=directories, data_root=root,
        campaign_store=store, archive_prefix=spec["ARCHIVE_PREFIX"], dry_run=dry_run,
    )
    if tar:
        tar_paths = create_tar_archives(
            archive_datasets=archive_datasets, data_root=root,
            tar_output_dir=resolve_from_root(root, spec["TAR_OUTPUT_DIR"]).resolve(),
            tar_prefix=spec["TAR_PREFIX"], rebuild_tars=rebuild_tars, dry_run=dry_run,
        )
        register_tar_replicas(
            archive_datasets=archive_datasets, tar_paths=tar_paths, data_root=root,
            campaign_store=store, storage_system=spec["TAR_STORAGE_SYSTEM"],
            storage_host=spec["TAR_STORAGE_HOST"], dry_run=dry_run,
        )
    print(f"\n{'Planned' if dry_run else 'Created'} {len(archive_datasets)} dated ACA(s); TAR {'enabled' if tar else 'disabled'}.")
    return [store / name for name in archive_datasets]
