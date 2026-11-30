"""Read Phoenix HDF5 acquisitions without depending on the output schema/backend.

Edit SOURCE_PATHS, ROOT_ATTRIBUTES, SOURCE_GROUPS and DATASET_ATTRIBUTES first
when saved data changes. Record/Source describe files; EventValue describes one
loaded event. Waveform and image stacks are never loaded in their entirety.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import h5py
import numpy as np

# SOURCE FORMAT: change these mappings when acquisition names/paths change.
# Keep output schema field names and unit policies in schema.py.
SOURCE_PATHS = {
    "recorderClock": "/epoch",
    "phoenixClock": "/phoeniX:epoch",
    "runNumber": "/PNG:RunNumber",
    "shotNumber": "/PNG:ShotNumber",
    "mode": "/PNG:ModeTab:Index",
    "beamDestination": "/PNG:TargetTab:Index",
    "digitizerPeriod": "/PNG-lumina-digitizer:Period",
}
ROOT_ATTRIBUTES = {
    "requestedEventCount": "N_requested",
    "runDescription": "Phoenix:RunDescription",
    "experimentName": "Phoenix:ExperimentName",
    "targetDescription": "Phoenix:TargetDescription",
    "targetChamber": "Phoenix:TargetChamber",
    "focusingOptics": "Phoenix:FocusingOptics",
    "waitForSlowScopes": "WAIT_FOR_SLOW_SCOPES",
    "actionListFilename": "actionlist_filename",
    "createdUnixTime": "created_unix_time",
    "createdISO": "created_iso",
    "formatVersion": "hdf5_version",
    "pi": "Phoenix:PI",
    "piEmail": "Phoenix:PIEmail",
    "piAffiliation": "Phoenix:PIAffiliation",
    "piOrcid": "Phoenix:PIORCID",
    "operator": "Phoenix:Operator",
    "operatorEmail": "Phoenix:OperatorEmail",
    "operatorAffiliation": "Phoenix:OperatorAffiliation",
    "operatorOrcid": "Phoenix:OperatorORCID",
    "software": "software",
    "softwareVersion": "software_version",
    "scriptName": "script_name",
    "scriptPath": "script_path",
    "repository": "repository",
    "commit": "commit",
    "host": "hostname",
    "user": "user",
    "triggerPV": "trigger",
    "scalarPVs": "scalar_pvs",
    "arrayPVs": "array_pvs",
    "imagePVs": "image_pvs",
}
SOURCE_GROUPS = {"timestamps": "timestamps", "scan": "actionlist", "instruments": "instruments"}
DATASET_ATTRIBUTES = {
    "pvName": "pvname", "units": "units", "description": "description",
    "longDescription": "long_description", "timestamp": "timestamp",
}
IMAGE_FRAME_PATTERN = r"image\s+(\d+)"
IMAGE_FRAME_TEMPLATE = "image {index}"
STREAM_SCRIPTS = {"acquire_Nlaser.py": "laser", "acquire_actionlist.py": "target"}


def _plain(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()] if value.ndim else _plain(value.item())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _attrs(obj: Any) -> dict[str, Any]:
    return {str(k): _plain(v) for k, v in obj.attrs.items()}


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat().replace("+00:00", "Z")


def _list(value: Any) -> list[str]:
    if value is None:
        return []
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"Expected a PV list, got {type(parsed).__name__}")
    return [str(v) for v in parsed]


def _warn(warnings: list[str], message: str) -> None:
    if message not in warnings:
        warnings.append(message)


def _stream(value: str) -> str:
    aliases = {"laser": "laser", "target": "targetDiagnostics", "targetDiagnostics": "targetDiagnostics"}
    if value not in aliases:
        raise ValueError("stream must be laser, target, or targetDiagnostics")
    return aliases[value]


@dataclass
class Record:
    pv: str
    path: str
    representation: str
    attrs: dict[str, Any]
    shape: tuple[int, ...]
    dtype: str
    timestamp_path: str | None = None
    frames: dict[int, str] = field(default_factory=dict)
    coordinate_path: str | None = None


@dataclass
class Source:
    path: Path
    stream: str
    run_number: int
    date: str
    attrs: dict[str, Any]
    rows: np.ndarray
    times: np.ndarray
    clock_path: str
    allocated_rows: int
    records: list[Record]
    declared: dict[str, list[str]]
    instrument_attrs: dict[str, Any]
    scan_paths: list[str]
    calibration_paths: list[str]
    warnings: list[str]
    hdf5_superblock_version: int = 0

    @property
    def identity(self) -> tuple[str, str, int]:
        return self.stream, self.date, self.run_number


def _coordinate_name(pv: str) -> str | None:
    if re.search(r":Ch\d+:Trace$", pv):
        return re.sub(r":Ch\d+:Trace$", ":Time", pv)
    if pv.rsplit(":", 1)[-1] in {"PSD", "ASD", "MagASD"}:
        return pv.rsplit(":", 1)[0] + ":Frequencies"
    if pv.startswith("OceanOptics:") and "Spectrum" in pv:
        return "OceanOptics:Wavelengths"
    if pv.startswith("PNG:PP:ChargingScope:") and not pv.endswith(":Time"):
        return "PNG:PP:ChargingScope:Time"
    if pv.endswith(":LampShotHistogram"):
        return pv + "Voltages"
    return None


# File inspection, recorded row selection, and overflow grouping.
def read_source(path: str | Path, *, stream: str, inspect_records: bool = True) -> Source:
    """Inspect one source read-only, retaining only actual event row indices.

    The recorder's /epoch clock is preferred over the independently updated
    /phoeniX:epoch PV. Finite positive clock entries identify recorded rows;
    no iteration count is taken from N_requested or a fixed allocation size.
    """
    path = Path(path).resolve()
    warnings: list[str] = []
    with h5py.File(path, "r") as f:
        root = _attrs(f)
        clock_path = next((p for p in (SOURCE_PATHS["recorderClock"], SOURCE_PATHS["phoenixClock"])
                           if p in f and isinstance(f[p], h5py.Dataset) and f[p].ndim == 1), None)
        if clock_path is None:
            raise ValueError(f"{path}: no one-dimensional event clock; refusing to infer recorded events from allocation")
        clock = np.asarray(f[clock_path][:], dtype=float)
        rows = np.flatnonzero(np.isfinite(clock) & (clock > 0))
        times = clock[rows]
        if not len(rows):
            raise ValueError(f"{path}: no recorded events in {clock_path}")
        if np.any(np.diff(times) < 0):
            raise ValueError(f"{path}: event clock decreases within the file")
        if SOURCE_PATHS["runNumber"] not in f:
            raise ValueError(f"{path}: missing PNG:RunNumber; cannot safely group overflow segments")
        ids = np.asarray(f[SOURCE_PATHS["runNumber"]][rows], dtype=float)
        if not np.all(np.isfinite(ids) & (ids > 0) & (ids == np.floor(ids))) or len(np.unique(ids)) != 1:
            raise ValueError(f"{path}: recorded rows do not have one consistent positive integer run number")
        date_match = re.search(r"\d{4}-\d{2}-\d{2}", path.name)
        date = date_match.group(0) if date_match else _iso(times[0])[:10]
        declared = {label: _list(root.get(key)) for label, key in
                    ((label, ROOT_ATTRIBUTES[label]) for label in ("scalarPVs", "arrayPVs", "imagePVs"))}
        if not inspect_records:
            # Batch planning needs identities and clocks, not every camera frame.
            # convert_run() reopens the selected run with full record inspection.
            return Source(path, _stream(stream), int(ids[0]), date, root, rows, times,
                          clock_path, len(clock), [], declared, {}, [], [], warnings,
                          hdf5_superblock_version=int(f.id.get_create_plist().get_version()[0]))
        records: list[Record] = []
        scan_paths: list[str] = []
        calibration_paths: list[str] = []
        image_groups: dict[str, dict[int, str]] = {}
        for name, group in f.items():
            if not isinstance(group, h5py.Group) or name in set(SOURCE_GROUPS.values()):
                continue
            frames = {int(m.group(1)): ds.name for child, ds in group.items()
                      if (m := re.fullmatch(IMAGE_FRAME_PATTERN, child)) and isinstance(ds, h5py.Dataset)}
            if frames:
                image_groups[name] = frames
                calibration_paths.extend(ds.name for child, ds in group.items()
                                         if isinstance(ds, h5py.Dataset) and child.startswith("calibration"))
                frame = f[frames[min(frames)]]
                records.append(Record(name, group.name, "image", _attrs(group),
                                      tuple(frame.shape), str(frame.dtype), frames=frames))
                missing = sum(int(row) not in frames for row in rows)
                if missing:
                    _warn(warnings, f"{name}: {missing} recorded events have no image; omit those records without shifting frames")

        def visit(name: str, ds: Any) -> None:
            if not isinstance(ds, h5py.Dataset):
                return
            top = name.split("/", 1)[0]
            if top in image_groups or top in {SOURCE_GROUPS["timestamps"], SOURCE_GROUPS["instruments"]}:
                return
            if top == SOURCE_GROUPS["scan"]:
                scan_paths.append(ds.name)
                return
            if ds.ndim == 0 or ds.shape[0] != len(clock):
                _warn(warnings, f"{ds.name}: not an event-shaped dataset; retained in source provenance only")
                return
            attrs = _attrs(ds)
            pv = str(attrs.get(DATASET_ATTRIBUTES["pvName"]) or name)
            if ds.dtype.kind not in "biufSUO":
                raise ValueError(f"Unsupported dataset dtype {ds.dtype}: {ds.name}")
            representation = "scalar" if ds.ndim == 1 else "waveform"
            records.append(Record(pv, ds.name, representation, attrs, tuple(ds.shape[1:]), str(ds.dtype)))

        f.visititems(visit)
        by_pv: dict[str, Record] = {}
        for record in records:
            if record.pv in by_pv:
                raise ValueError(f"{path}: duplicate PV name {record.pv} at {record.path} and {by_pv[record.pv].path}")
            by_pv[record.pv] = record
            ts = "/" + SOURCE_GROUPS["timestamps"] + "/" + record.pv + ".timestamp"
            if ts in f:
                ds = f[ts]
                if ds.ndim == 1 and ds.shape[0] == len(clock) and ds.dtype.kind in "fiu":
                    record.timestamp_path = ts
                else:
                    _warn(warnings, f"{ts}: incompatible event timestamp shape/type; omit per-event timestamp")
        for record in records:
            coordinate = by_pv.get(_coordinate_name(record.pv) or "")
            if coordinate and coordinate.shape == record.shape:
                record.coordinate_path = coordinate.path
        for label, names in declared.items():
            absent = sorted(set(names) - set(by_pv))
            if absent:
                _warn(warnings, f"Declared {label} absent from file: {', '.join(absent)}")
        instruments = _attrs(f[SOURCE_GROUPS["instruments"]]) if SOURCE_GROUPS["instruments"] in f else {}
        if clock_path != SOURCE_PATHS["recorderClock"]:
            _warn(warnings, "Recorder /epoch absent; event time uses /phoeniX:epoch")
        return Source(path, _stream(stream), int(ids[0]), date, root, rows, times,
                      clock_path, len(clock), records, declared, instruments,
                      sorted(scan_paths), calibration_paths, warnings,
                      hdf5_superblock_version=int(f.id.get_create_plist().get_version()[0]))


def read_run(paths: Sequence[str | Path], *, stream: str) -> list[Source]:
    """Read and order compatible overflow segments; never mix streams or runs."""
    resolved = [Path(p).resolve() for p in paths]
    if not resolved or len(set(resolved)) != len(resolved):
        raise ValueError("Provide one or more distinct source files")
    sources = sorted((read_source(p, stream=stream) for p in resolved),
                     key=lambda s: (float(s.times[0]), s.path.name))
    if len({s.identity for s in sources}) != 1:
        raise ValueError("Sources must share stream, date, and recorded run number")
    for previous, current in zip(sources, sources[1:]):
        if current.times[0] <= previous.times[-1]:
            raise ValueError(f"Overlapping overflow segments: {previous.path.name}, {current.path.name}; resolve overlap explicitly")
    return sources


def group_runs(paths: Sequence[str | Path], *, stream: str = "auto", inspect_records: bool = True) -> list[list[Source]]:
    """Group by recorded run ID/date/stream, including suffix-named overflow files.

    Auto detection uses target_data directory membership or acquire_actionlist.py;
    ambiguous files require an explicit stream. PV content is not a classifier.
    """
    groups: dict[tuple[str, str, int], list[Source]] = {}
    for path in sorted({Path(p).resolve() for p in paths}):
        selected = stream
        if stream == "auto":
            with h5py.File(path, "r") as f:
                script = str(_plain(f.attrs.get(ROOT_ATTRIBUTES["scriptName"], "")))
            if "target_data" in path.parts:
                selected = "target"
            elif script in STREAM_SCRIPTS:
                selected = STREAM_SCRIPTS[script]
            elif re.match(r"^(png|alignment)-\d+", path.name, re.I):
                selected = "laser"
            else:
                raise ValueError(f"Cannot identify acquisition stream for {path}; select --stream explicitly")
        source = read_source(path, stream=selected, inspect_records=inspect_records)
        groups.setdefault(source.identity, []).append(source)
    result = []
    for key in sorted(groups):
        sources = sorted(groups[key], key=lambda s: (float(s.times[0]), s.path.name))
        for a, b in zip(sources, sources[1:]):
            if b.times[0] <= a.times[-1]:
                raise ValueError(f"Overlapping overflow segments: {a.path.name}, {b.path.name}")
        result.append(sources)
    return result


# Small accessors used by schema builders and the writer. HDF5 knowledge stays here.
def open_source(path: str | Path) -> h5py.File:
    """Open a source read-only; use as a context manager."""
    return h5py.File(path, "r")


def read_scalar(f: Any, path: str, row: int) -> float | None:
    return float(f[path][row]) if path in f else None


def read_pv_values(sources: Sequence[Source], name: str) -> np.ndarray:
    """Read a scalar PV over recorded rows of all supplied segments."""
    chunks = []
    for source in sources:
        with open_source(source.path) as f:
            if name in f:
                chunks.append(np.asarray(f[name][source.rows], dtype=float))
    return np.concatenate(chunks) if chunks else np.array([], dtype=float)


def read_scan(source: Source):
    """Yield (source path, dataset attributes, recorded action values)."""
    with open_source(source.path) as f:
        for path in source.scan_paths:
            ds = f[path]
            if ds.ndim != 1 or ds.shape[0] != source.allocated_rows:
                raise ValueError(f"Scan command must align with event rows: {source.path}:{path}")
            yield path, _attrs(ds), _plain(ds[source.rows])


@dataclass
class EventValue:
    """One raw value plus source information, independent of output field names."""
    data: np.ndarray
    path: str
    attributes: dict[str, Any]
    timestamp: float | None
    timestamp_path: str | None
    pv_timestamp: float | None


def read_event_record(record: Record, row: int, f: Any) -> EventValue | None:
    path = record.frames.get(row) if record.representation == "image" else record.path
    if path is None:
        return None
    ds = f[path]
    data = np.asarray(ds[()] if record.representation == "image" else ds[row])
    if data.size == 0:
        return None
    timestamp = timestamp_path = pv_timestamp = None
    timestamp_attr = DATASET_ATTRIBUTES["timestamp"]
    if record.representation == "image" and timestamp_attr in ds.attrs:
        timestamp, timestamp_path = float(ds.attrs[timestamp_attr]), path + "@" + timestamp_attr
    elif record.timestamp_path:
        timestamp, timestamp_path = float(f[record.timestamp_path][row]), record.timestamp_path
    if record.representation == "image" and record.timestamp_path and timestamp_path != record.timestamp_path:
        pv_timestamp = float(f[record.timestamp_path][row])
    return EventValue(data, path, _attrs(ds), timestamp, timestamp_path, pv_timestamp)


def read_coordinate(record: Record, row: int, f: Any):
    if not record.coordinate_path:
        return None
    ds = f[record.coordinate_path]
    attrs = _attrs(ds)
    return (np.asarray(ds[row], dtype=float),
            str(attrs.get(DATASET_ATTRIBUTES["pvName"], record.coordinate_path.lstrip("/"))),
            str(attrs.get(DATASET_ATTRIBUTES["units"], "")).strip())


def timestamp_locations(source: Source):
    """Describe source timestamp locations without copying timestamp values."""
    for record in source.records:
        if record.timestamp_path:
            yield record.pv, record.timestamp_path, "dataset"
    for record in source.records:
        if record.representation == "image":
            frame = IMAGE_FRAME_TEMPLATE.format(index="<sourceEventIndex>")
            yield record.pv, f"{record.path}/{frame}@{DATASET_ATTRIBUTES['timestamp']}", "imageDatasetAttribute"
