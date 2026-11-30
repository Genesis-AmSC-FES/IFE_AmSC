"""Independent checks for one Phoenix acquisition HDF5 and its openPMD/BP5.

This validator deliberately does not import the converter's reader, schema, or
writer. The contract below follows the two schema trees in the design document
(laser outline only, before its examples/appendix). Missing required metadata is
reported explicitly and never replaced with guessed values to produce a pass.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np
import openpmd_api as io

SCHEMA_DOCUMENT = "https://docs.google.com/document/d/1afJG_XUnUa_jOIDKMpQ9RwkARvQwvRgTSCxmgMvF2bc"
VALIDATOR_VERSION = "0.3.0"

# Independent expected contract: do not generate this from build_sections().
REQUIRED_ROOT = "openPMD openPMDextension basePath meshesPath iterationEncoding iterationFormat author software softwareVersion date".split()
REQUIRED_SECTIONS = {
    "provenance:schema": "name version uri".split(),
    "provenance:author": "name email affiliation orcid role".split(),
    "provenance:sourceSoftware": "name version host user scriptName scriptPath repository commit".split(),
    "provenance:transformation": "method startedAt completedAt configuration configurationChecksum softwareRepository softwareCommit container eventCountMethod unusedAllocationPolicy staleValuePolicy missingValuePolicy timestampConversion timestampMatching missingTimestampPolicy warnings".split(),
    "provenance:validation": "status validator validatorVersion validatedAt checksPerformed warningCount errorCount warnings errors".split(),
    "facility": "name shortName institution systemName facilityType description location contactName contactEmail".split(),
    "run": "runNumber mode stream description startTime startTimeSource endTime endTimeSource triggerPV requestedEventCount recordedEventCount nominalRepetitionRateHz".split(),
}
SOURCE_FILE_FIELDS = "role name uri format formatVersion sizeBytes checksumAlgorithm checksum createdAt timestampSources".split()
ITERATION_FIELDS = "time timeUnitSI dt eventIndex sourceFileIndex sourceEventIndex".split()
MESH_FIELDS = "unitDimension geometry dataOrder axisLabels gridSpacing gridGlobalOffset gridUnitSI timeOffset sourcePVName sourcePath representation".split()
COMPONENT_FIELDS = "unitSI position".split()

# Only these scientific quantities are independently interpreted here. Unknown
# units still receive an explicit warning rather than a false dimensional pass.
_DIMENSIONLESS = [0., 0., 0., 0., 0., 0., 0.]
UNIT_CHECKS = {
    "s": (1., [0., 0., 1., 0., 0., 0., 0.]),
    "seconds": (1., [0., 0., 1., 0., 0., 0., 0.]),
    "ms": (1e-3, [0., 0., 1., 0., 0., 0., 0.]),
    "us": (1e-6, [0., 0., 1., 0., 0., 0., 0.]),
    "ns": (1e-9, [0., 0., 1., 0., 0., 0., 0.]),
    "V": (1., [2., 1., -3., -1., 0., 0., 0.]),
    "mV": (1e-3, [2., 1., -3., -1., 0., 0., 0.]),
    "A": (1., [0., 0., 0., 1., 0., 0., 0.]),
    "Hz": (1., [0., 0., -1., 0., 0., 0., 0.]),
    "m": (1., [1., 0., 0., 0., 0., 0., 0.]),
    "mm": (1e-3, [1., 0., 0., 0., 0., 0., 0.]),
    "nm": (1e-9, [1., 0., 0., 0., 0., 0., 0.]),
    "counts": (1., _DIMENSIONLESS),
}


def plain(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def attributes(obj: Any) -> dict:
    return {k: plain(obj.get_attribute(k)) for k in obj.attributes}


def decoded(value: Any) -> Any:
    if isinstance(value, str) and value[:1] in {"[", "{"}:
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def nonempty(value: Any) -> bool:
    return value is not None and not (isinstance(value, str) and not value.strip())


def source_inventory(f: h5py.File, event_count: int) -> dict:
    """Discover raw event datasets independently of conversion code."""
    images = {}
    for name, group in f.items():
        if isinstance(group, h5py.Group) and name not in {"timestamps", "actionlist", "instruments"}:
            frames = {int(match[1]): ds.name for child, ds in group.items()
                      if (match := re.fullmatch(r"image\s+(\d+)", child)) and isinstance(ds, h5py.Dataset)}
            if frames:
                images[name] = frames
    records = {pv: {"path": "/" + pv, "representation": "image", "frames": frames}
               for pv, frames in images.items()}

    def visit(name, ds):
        if not isinstance(ds, h5py.Dataset) or name.split("/", 1)[0] in {*images, "timestamps", "actionlist", "instruments"}:
            return
        if ds.ndim and ds.shape[0] == event_count:
            pv = str(plain(ds.attrs.get("pvname", name)))
            if pv in records:
                raise ValueError(f"Ambiguous source PV {pv}")
            records[pv] = {"path": ds.name, "representation": "scalar" if ds.ndim == 1 else "waveform"}
    f.visititems(visit)
    return records


def validate_file(source_path: str | Path, bp_path: str | Path, stream: str, *,
                  verify_checksums: bool = True) -> dict:
    """Inspect every iteration and compare every stored record to the source.

    Returns separate data-integrity and schema-contract results. A missing
    required field is a GAP even when the source never recorded that information.
    The BP5 is opened read-only; validation results are an external JSON report.
    """
    source_path, bp_path = Path(source_path), Path(bp_path)
    report = {"source": str(source_path), "bp": str(bp_path), "stream": stream,
              "schemaDocument": SCHEMA_DOCUMENT, "validator": "Phoenix acquisition checks",
              "validatorVersion": VALIDATOR_VERSION,
              "validatedAt": datetime.now(timezone.utc).isoformat(),
              "checks": [], "schema": [], "errors": [], "warnings": [], "examples": [],
              "counts": {"iterations": 0, "records": 0, "numericValues": 0, "sourceTimestamps": 0}}
    error_counts = Counter()

    def error(check: str, detail: str):
        error_counts[check] += 1
        if len(report["errors"]) < 80:
            report["errors"].append({"check": check, "detail": detail})

    def check(name: str, passed: bool, detail: str):
        report["checks"].append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})
        if not passed:
            error(name, detail)

    def contract(path: str, present: bool, *, note: str = "", optional: bool = False, empty_allowed: bool = False):
        report["schema"].append({"path": path.replace(":", "/"),
                                 "status": "PRESENT" if present else "EMPTY_ALLOWED" if empty_allowed else "OPTIONAL_ABSENT" if optional else "GAP",
                                 "note": note})

    def equal(a, b):
        try:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            return True
        except AssertionError:
            return False

    unknown_units = set()
    pv_examples = set()
    counts = report["counts"]
    with h5py.File(source_path, "r") as raw:
        clock_path = "/epoch" if "/epoch" in raw else "/phoeniX:epoch"
        clock = np.asarray(raw[clock_path][:])
        rows = np.flatnonzero(np.isfinite(clock) & (clock > 0))
        inventory = source_inventory(raw, len(clock))
        report["sourceSummary"] = {"allocatedRows": len(clock), "recordedEvents": len(rows),
            "unusedRows": len(clock) - len(rows), "clock": clock_path,
            "recordPVs": len(inventory), "runNumber": int(raw["PNG:RunNumber"][rows[0]])}
        if stream == "laser":
            check("laser acquisition mode", np.all(np.isfinite(np.asarray(raw["PNG:ModeTab:Index"])[rows])),
                  "Recorded mode values are available; alignment and full-system shots are both valid laser acquisitions")
        series = io.Series(str(bp_path), io.Access_Type.read_linear)
        try:
            for it in series.read_iterations():
                index = counts["iterations"]
                if index >= len(rows):
                    error("iteration count", f"Extra iteration {it.iteration_index}; likely unused allocation rows")
                    counts["iterations"] += 1
                    continue
                row = int(rows[index])
                ia = attributes(it)
                expected_attrs = {"eventIndex": index, "sourceEventIndex": row, "sourceFileIndex": 0}
                if "PNG:ShotNumber" in raw:
                    expected_attrs["shotNumber"] = int(raw["PNG:ShotNumber"][row])
                if stream == "laser":
                    expected_attrs["fullSystemShot"] = bool(raw["PNG:ModeTab:Index"][row] == 1)
                if int(it.iteration_index) != index:
                    error("iteration sequence", f"Expected index {index}, got {it.iteration_index}")
                for key, value in expected_attrs.items():
                    if ia.get(key) != value:
                        error("iteration source mapping", f"Iteration {index}: {key} expected {value}, got {ia.get(key)}")
                if not np.isclose(float(it.time), float(clock[row]), rtol=0, atol=1e-6):
                    error("event reference time", f"Iteration {index} time differs from {clock_path}[{row}]")
                expected_dt = 0. if index == 0 else float(clock[row] - clock[rows[index-1]])
                if not np.isclose(it.dt, expected_dt, rtol=0, atol=1e-6) or it.time_unit_SI != 1.:
                    error("iteration timing metadata", f"Iteration {index}: dt/timeUnitSI mismatch")
                if index == 0:
                    report["firstIteration"] = ia
                    for field in ITERATION_FIELDS + (["shotNumber"] if stream == "targetDiagnostics" else []):
                        contract("iterations/<index>/" + field, field in ia)

                expected_pvs = {pv for pv, desc in inventory.items()
                                if desc["representation"] != "image" or row in desc["frames"]}
                seen = set()
                pending = []
                for record_id in it.meshes:
                    mesh = it.meshes[record_id]
                    ma = attributes(mesh)
                    pv = ma.get("sourcePVName")
                    if pv not in inventory:
                        error("record discovery", f"Iteration {index}: unknown output PV {pv}")
                        continue
                    if pv in seen:
                        error("unique PV records", f"Iteration {index}: duplicate PV {pv}")
                    seen.add(pv)
                    desc = inventory[pv]
                    expected_path = desc["frames"].get(row) if desc["representation"] == "image" else desc["path"]
                    if "/" in record_id or set(mesh) != {"value"}:
                        error("flat value records", f"Iteration {index}: {record_id} does not have exactly one value component")
                    if "value" not in mesh:
                        continue
                    component = mesh["value"]
                    ca = attributes(component)
                    if ma.get("sourcePath") != expected_path or ma.get("representation") != desc["representation"]:
                        error("source record mapping", f"Iteration {index}, {pv}: sourcePath or representation mismatch")
                    missing_fields = [k for k in MESH_FIELDS if k not in ma] + [k for k in COMPONENT_FIELDS if k not in ca]
                    if missing_fields:
                        error("record schema", f"Iteration {index}, {pv}: missing {missing_fields}")
                    instrument = ma.get("instrumentId")
                    if instrument and not series.contains_attribute(f"run:instruments:{instrument}:name"):
                        error("instrument reference", f"Unresolved instrument {instrument} for {pv}")
                    if ma.get("unitStatus") == "unknown":
                        unknown_units.add(pv)
                    if pv not in pv_examples:
                        pv_examples.add(pv)
                        if len(report["examples"]) < 12:
                            report["examples"].append({"recordId": record_id, "sourcePVName": pv,
                                "sourcePath": ma.get("sourcePath"), "representation": desc["representation"],
                                "shape": list(component.shape), "unitLabel": ma.get("unitLabel"),
                                "unitSI": ca.get("unitSI"), "unitDimension": ma.get("unitDimension"),
                                "sourceTimestamp": ma.get("sourceTimestamp"), "sourceTimestampSource": ma.get("sourceTimestampSource")})
                    if expected_path is None or expected_path not in raw:
                        error("image event alignment", f"Iteration {index}, {pv}: no corresponding source frame")
                        continue
                    ds = raw[expected_path]
                    ts_path = "/timestamps/" + pv + ".timestamp"
                    expected_ts = expected_ts_path = None
                    if desc["representation"] == "image" and "timestamp" in ds.attrs:
                        expected_ts, expected_ts_path = float(ds.attrs["timestamp"]), expected_path + "@timestamp"
                    elif ts_path in raw and raw[ts_path].shape == clock.shape:
                        expected_ts, expected_ts_path = float(raw[ts_path][row]), ts_path
                    if expected_ts is not None and np.isfinite(expected_ts):
                        counts["sourceTimestamps"] += 1
                        if ma.get("sourceTimestamp") != expected_ts or ma.get("sourceTimestampSource") != expected_ts_path:
                            error("source timestamps", f"Iteration {index}, {pv}: source timestamp not preserved")
                    elif "sourceTimestamp" in ma:
                        error("missing timestamps", f"Iteration {index}, {pv}: unexpected source timestamp")
                    unit = plain(ds.attrs.get("units", "counts" if desc["representation"] == "image" else ""))
                    if unit in UNIT_CHECKS:
                        factor, dimension = UNIT_CHECKS[unit]
                        if ca.get("unitSI") != factor or not equal(ma.get("unitDimension"), dimension):
                            error("SI units", f"Iteration {index}, {pv}: recorded unit {unit} not represented correctly")
                    # All deferred reads are flushed together once per iteration.
                    pending.append((pv, desc, ds, ma, component.load_chunk()))
                    counts["records"] += 1
                series.flush()
                for pv, desc, ds, ma, actual in pending:
                    expected = np.asarray(ds[()] if desc["representation"] == "image" else ds[row])
                    if expected.dtype.kind in "SUO":
                        try:
                            recovered = json.loads(bytes(actual).decode("utf-8"))
                            if recovered != plain(expected):
                                error("text values", f"Iteration {index}, {pv}: text encoding mismatch")
                        except Exception as exc:
                            error("text values", f"Iteration {index}, {pv}: {exc}")
                    else:
                        expected = expected.reshape(1) if expected.ndim == 0 else expected
                        if expected.dtype.kind == "b":
                            expected = expected.astype(np.uint8)
                        if actual.dtype.newbyteorder("=") != expected.dtype.newbyteorder("="):
                            error("numeric dtype", f"Iteration {index}, {pv}: {actual.dtype} != {expected.dtype}")
                        if actual.shape != expected.shape or not equal(actual, expected):
                            error("numeric values", f"Iteration {index}, {pv}: shape or values differ")
                        counts["numericValues"] += int(actual.size)
                if seen != expected_pvs:
                    error("per-event PV completeness", f"Iteration {index}: missing {sorted(expected_pvs-seen)[:10]}, extra {sorted(seen-expected_pvs)[:10]}")
                counts["iterations"] += 1
                if counts["iterations"] % 25 == 0:
                    print(f"Validated {stream}: {counts['iterations']}/{len(rows)} iterations", flush=True)

            # Series attributes can be updated in later BP5 steps (completedAt).
            root = attributes(series)
            report["rootAttributes"] = root
            check("recorded iteration count", counts["iterations"] == len(rows), f"Expected {len(rows)}, found {counts['iterations']}; {len(clock)-len(rows)} unused source rows excluded")
            check("run metadata", root.get("run:runNumber") == report["sourceSummary"]["runNumber"] and root.get("run:stream") == stream and root.get("run:recordedEventCount") == len(rows), "runNumber, stream, and recordedEventCount match the acquisition")
            check("source file identity", root.get("provenance:sourceFiles:0000:name") == source_path.name
                  and root.get("provenance:sourceFiles:0000:uri") == source_path.resolve().as_uri()
                  and root.get("provenance:sourceFiles:0000:sizeBytes") == source_path.stat().st_size,
                  "Source filename, URI, and byte count match the inspected HDF5 acquisition")
            if "Phoenix:RunDescription" in raw.attrs:
                check("run description", root.get("run:description") == plain(raw.attrs["Phoenix:RunDescription"]),
                      "The recorded run description is preserved")
            configuration = decoded(root.get("provenance:transformation:configuration", "{}"))
            configured_metadata = configuration.get("metadata", {})
            configured_count = configured_metadata.get("run", {}).get("requestedEventCount")
            expected_requested = int(raw.attrs["N_requested"]) if "N_requested" in raw.attrs else 10000 if configured_count is None else int(configured_count)
            check("requested count metadata", root.get("run:requestedEventCount") == expected_requested,
                  "Recorded request takes precedence; missing requests use the labelled user fallback")
            if "N_requested" not in raw.attrs:
                check("requested count fallback provenance", root.get("run:requestedEventCountAssumed") == (configured_count is None)
                      and root.get("run:requestedEventCountSource") == ("userConfirmedFallback" if configured_count is None else "metadata.run.requestedEventCount"),
                      "Fallback metadata is distinguished from a recorded request and does not allocate iterations")
            check("variable-based iteration encoding", root.get("iterationEncoding") == "variableBased", str(root.get("iterationEncoding")))
            for field in REQUIRED_ROOT:
                contract(field, field in root and nonempty(root[field]), note="Required standard/root metadata")
            contract("particlesPath", "particlesPath" in root, optional=True,
                     note="No particle records are present; openPMD permits omission for mesh-only data")
            for section, fields in REQUIRED_SECTIONS.items():
                for field in fields:
                    key = section + ":" + field
                    optional = (section == "provenance:sourceSoftware"
                                or section == "provenance:author" and field == "orcid"
                                or section == "provenance:transformation" and field == "container")
                    note = "Optional/conditional under the agreed metadata policy; unavailable values remain explicit" if optional else "Required by the outline; missing input/configuration must be supplied explicitly"
                    empty_allowed = key in root and root[key] == "" and (
                        section == "provenance:author"
                        or section == "provenance:transformation" and field in {"softwareCommit", "container"}
                        or section == "provenance:validation" and field in {"validator", "validatorVersion", "validatedAt"} and root.get("provenance:validation:status") == "notValidated")
                    contract(key, key in root and nonempty(root[key]), optional=optional, empty_allowed=empty_allowed, note=note)
            for field in SOURCE_FILE_FIELDS:
                key = "provenance:sourceFiles:0000:" + field
                contract(key, key in root and nonempty(root[key]))
            expected_format_version = "superblock-" + str(raw.id.get_create_plist().get_version()[0])
            check("source HDF5 format version", root.get("provenance:sourceFiles:0000:formatVersion") == expected_format_version,
                  "Version is read from the source HDF5 superblock, not the installed reader library")
            for section in ("declared", "discovered"):
                for field in ("scalarPVs", "arrayPVs", "imagePVs"):
                    key = f"run:pvInventory:{section}:{field}"
                    contract(key, key in root)
                    if key in root:
                        if section == "declared":
                            source_key = {"scalarPVs": "scalar_pvs", "arrayPVs": "array_pvs", "imagePVs": "image_pvs"}[field]
                            expected = json.loads(plain(raw.attrs.get(source_key, "[]")))
                        else:
                            representation = {"scalarPVs": "scalar", "arrayPVs": "waveform", "imagePVs": "image"}[field]
                            expected = [pv for pv, desc in inventory.items() if desc["representation"] == representation]
                        actual = decoded(root[key])
                        # ADIOS2 exposes a one-element string array as a scalar.
                        if isinstance(actual, str):
                            actual = [actual]
                        if set(actual) != set(expected):
                            error("PV inventory", f"{key} differs from independently discovered source inventory")
            instrument_ids = {key.split(":")[2] for key in root if key.startswith("run:instruments:")}
            for instrument in instrument_ids:
                for field in ("name", "type"):
                    key = f"run:instruments:{instrument}:{field}"
                    contract(key, key in root and nonempty(root[key]))
            if stream == "laser":
                key = "run:acquisitionSettings:waitForSlowScopesMs"
                contract(key, key in root, note="Recorder WAIT_FOR_SLOW_SCOPES defaults to milliseconds")
                if "WAIT_FOR_SLOW_SCOPES" in raw.attrs:
                    wait_unit = configured_metadata.get("waitForSlowScopesUnit", "ms")
                    expected_wait = float(raw.attrs["WAIT_FOR_SLOW_SCOPES"]) * (1000 if wait_unit == "s" else 1)
                    check("slow-scope wait conversion", np.isclose(root.get(key, np.nan), expected_wait),
                          "Recorded milliseconds preserved; an explicit seconds override is converted to ms")
                check("target settings excluded from laser", not any(k.startswith("run:experimentSettings:") for k in root), "experimentSettings are target-only")
            else:
                for suffix in ("beamDestination", "experimentSettings:description", "experimentSettings:target:description", "experimentSettings:target:chamber", "experimentSettings:target:positioning"):
                    key = "run:" + suffix
                    contract(key, key in root and nonempty(root[key]), empty_allowed=key in root and root[key] == "")
                for prefix in ("run:experimentSettings:focusingOptics", "run:experimentSettings:environment:vacuum", "run:experimentSettings:environment:gas"):
                    contract(prefix, any(k.startswith(prefix + ":") for k in root))
            if "actionlist" in raw:
                for field in ("sourceGroup", "actionListFilePath", "description"):
                    key = "run:scan:" + field
                    contract(key, key in root and nonempty(root[key]), empty_allowed=key in root and root[key] == "")
                for index, (name, ds) in enumerate(raw["actionlist"].items()):
                    prefix = f"run:scan:variables:{index:04d}:"
                    for field in ("name", "sourcePV", "unit", "actionValues", "description"):
                        contract(prefix + field, prefix + field in root)
                    if prefix + "actionValues" in root and not equal(decoded(root[prefix + "actionValues"]), ds[rows]):
                        error("scan command values", f"{name} commands differ from raw action list")
            else:
                check("non-scan omission", not any(k.startswith("run:scan:") for k in root), "No scan section is written for a non-scan input")
            checksum_key = "provenance:sourceFiles:0000:checksum"
            if verify_checksums and checksum_key in root:
                digest = hashlib.sha256()
                with source_path.open("rb") as f:
                    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
                check("source checksum", root[checksum_key] == digest.hexdigest(), "SHA256 matches the complete source acquisition")
        finally:
            series.close()
    report["errorCounts"] = dict(error_counts)
    report["unknownUnitPVs"] = sorted(unknown_units)
    if unknown_units:
        report["warnings"].append(f"{len(unknown_units)} PVs have unconfirmed/unmapped SI units; see unknownUnitPVs")
    gaps = [item for item in report["schema"] if item["status"] == "GAP"]
    report["schemaGapCount"] = len(gaps)
    report["schemaEmptyFieldCount"] = sum(item["status"] == "EMPTY_ALLOWED" for item in report["schema"])
    report["dataIntegrityStatus"] = "PASS" if not error_counts else "FAIL"
    report["schemaStatus"] = "COMPLETE" if not gaps else "INCOMPLETE"
    report["overallStatus"] = "PASS" if not error_counts and not gaps else "FAIL" if error_counts else "INCOMPLETE"
    return report


def inspect_first_iteration(bp_path: str | Path) -> dict:
    """Read actual BP5 attributes and a waveform/image preview for the notebook."""
    series = io.Series(str(bp_path), io.Access_Type.read_linear)
    result = {"iteration": {}, "records": [], "previews": {}, "rootAttributes": {}}
    try:
        for it in series.read_iterations():
            result["iteration"] = attributes(it)
            for name in it.meshes:
                mesh = it.meshes[name]
                ma = attributes(mesh)
                result["records"].append({"recordId": name, "sourcePVName": ma.get("sourcePVName"),
                    "representation": ma.get("representation"), "shape": list(mesh["value"].shape),
                    "unit": ma.get("unitLabel"), "sourcePath": ma.get("sourcePath"),
                    "sourceTimestamp": ma.get("sourceTimestamp")})
                kind = ma.get("representation")
                if kind in {"scalar", "waveform", "image"} and kind not in result["previews"]:
                    result["previews"][kind] = {"name": ma.get("sourcePVName"), "attributes": ma,
                                                 "data": mesh["value"].load_chunk()}
            series.flush()
            result["rootAttributes"] = attributes(series)
            break
    finally:
        series.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--bp", required=True)
    parser.add_argument("--stream", choices=["laser", "targetDiagnostics"], required=True)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = validate_file(args.source, args.bp, args.stream)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(plain(report), indent=2, allow_nan=False))
    print(json.dumps({key: report[key] for key in ("stream", "overallStatus", "dataIntegrityStatus", "schemaStatus", "schemaGapCount", "counts")}))
    return 1 if report["dataIntegrityStatus"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())


def compare_bp_sources(bp_path):
    """Resolve source provenance and compare every event across all segments."""
    from contextlib import ExitStack
    from urllib.parse import urlparse, unquote
    series = io.Series(str(bp_path), io.Access_Type.read_linear)
    errors, sources, checks, schema_records = [], [], [], []
    counts = dict(iterations=0, records=0, numericValues=0)
    first = None
    def check(name, ok, detail):
        checks.append(dict(check=name, status='PASS' if ok else 'FAIL', detail=detail))
        if not ok: errors.append(dict(check=name, detail=detail))
    try:
        with ExitStack() as stack:
            handles, rows, clocks, inventories = {}, {}, {}, {}
            seen_rows = {}
            for it in series.read_iterations():
                if not handles:
                    root = attributes(series)
                    keys = sorted(k for k in root if re.fullmatch(r'provenance:sourceFiles:\d+:uri', k))
                    if not keys: raise ValueError('No source HDF5 URIs in BP5 provenance')
                    for key in keys:
                        index = int(key.split(':')[2]); uri = str(root[key]); parsed = urlparse(uri)
                        if parsed.scheme != 'file' or parsed.netloc not in ('', 'localhost'):
                            raise ValueError(f'Unsupported source URI: {uri}')
                        path = Path(unquote(parsed.path))
                        if not path.is_file(): raise FileNotFoundError(f'Source recorded in BP5 is unavailable: {path}')
                        raw = stack.enter_context(h5py.File(path, 'r')); handles[index] = raw
                        clock_path = '/epoch' if '/epoch' in raw else '/phoeniX:epoch'
                        clock = np.asarray(raw[clock_path][:]); clocks[index] = clock
                        rows[index] = np.flatnonzero(np.isfinite(clock) & (clock > 0))
                        seen_rows[index] = []; inventories[index] = source_inventory(raw, len(clock))
                        sources.append(dict(index=index, path=str(path), recordedEvents=len(rows[index]), allocatedRows=len(clock)))
                        checksum = root.get(key[:-3]+'checksum')
                        if checksum:
                            digest = hashlib.sha256()
                            with path.open('rb') as source:
                                for chunk in iter(lambda: source.read(8*1024*1024), b''): digest.update(chunk)
                            check('source checksum', digest.hexdigest()==checksum, str(path))
                ia = attributes(it); index = int(ia['sourceFileIndex']); row = int(ia['sourceEventIndex'])
                if index not in handles: raise ValueError(f'Unknown sourceFileIndex {index}')
                raw = handles[index]; inventory = inventories[index]
                if row not in rows[index]: raise ValueError(f'BP5 references unused source row {index}:{row}')
                seen_rows[index].append(row)
                check('event mapping', int(it.iteration_index)==counts['iterations'] and ia.get('eventIndex')==counts['iterations'] and abs(float(it.time)-clocks[index][row])<1e-6, f'event {counts["iterations"]}, source {index}, row {row}')
                seen, pending = set(), []
                if first is None: first = dict(iteration=ia, records=[], previews={})
                for record_id in it.meshes:
                    mesh=it.meshes[record_id]; ma=attributes(mesh); pv=ma.get('sourcePVName')
                    check('unique known PV', pv in inventory and pv not in seen, f'{counts["iterations"]}: {pv}'); seen.add(pv)
                    if pv not in inventory: continue
                    desc=inventory[pv]; path=desc['frames'].get(row) if desc['representation']=='image' else desc['path']
                    check('record layout', set(mesh)=={'value'} and ma.get('sourcePath')==path and ma.get('representation')==desc['representation'], str(pv))
                    if path is None or 'value' not in mesh: continue
                    component=mesh['value']; ca=attributes(component)
                    pending.append((pv,path,desc,ma,ca,component.load_chunk()))
                    if counts['iterations']==0:
                        schema_records.append(dict(record=record_id, mesh=ma, component=ca, shape=list(component.shape)))
                        first['records'].append(dict(recordId=record_id,sourcePVName=pv,representation=desc['representation'],shape=list(component.shape),sourcePath=path))
                series.flush()
                for pv,path,desc,ma,ca,actual in pending:
                    ds=raw[path]; expected=np.asarray(ds[()] if desc['representation']=='image' else ds[row])
                    if expected.dtype.kind in 'SUO':
                        ok=json.loads(actual.tobytes().decode('utf-8'))==plain(expected)
                    else:
                        expected=expected.reshape(1) if expected.ndim==0 else expected
                        if expected.dtype.kind=='b': expected=expected.astype(np.uint8)
                        try:
                            np.testing.assert_array_equal(actual,expected)
                            ok=actual.dtype.newbyteorder('=')==expected.dtype.newbyteorder('=')
                        except AssertionError: ok=False
                        counts['numericValues']+=int(actual.size)
                    check('record values/shape/dtype',ok,f'{counts["iterations"]}: {pv}')
                    ts_path='/timestamps/'+pv+'.timestamp'
                    ts=float(ds.attrs['timestamp']) if desc['representation']=='image' and 'timestamp' in ds.attrs else float(raw[ts_path][row]) if ts_path in raw and raw[ts_path].shape==clocks[index].shape else None
                    if ts is not None and np.isfinite(ts): check('source timestamp',ma.get('sourceTimestamp')==ts,f'{counts["iterations"]}: {pv}')
                    if counts['iterations']==0 and desc['representation'] not in first['previews']:
                        first['previews'][desc['representation']]=dict(name=pv,attributes=ma,data=actual.copy(),expected=expected.copy())
                    counts['records']+=1
                expected_pvs={pv for pv,d in inventory.items() if d['representation']!='image' or row in d['frames']}
                check('PV coverage',seen==expected_pvs,f'event {counts["iterations"]}')
                counts['iterations']+=1
            root=attributes(series)
            for index in handles:
                check('all source rows exactly once',seen_rows[index]==rows[index].tolist(),f'source {index}')
            check('recorded event count',counts['iterations']==sum(len(r) for r in rows.values())==root.get('run:recordedEventCount'),'BP5 iterations vs all source clocks')
    finally: series.close()
    if first is None: raise ValueError('BP5 contains no iterations')
    return dict(sourceFiles=sources,rootAttributes=root,firstIteration=first,recordSchema=schema_records,counts=counts,checks=checks,errors=errors,dataIntegrityStatus='FAIL' if errors else 'PASS')
