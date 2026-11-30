"""Construct Phoenix schema sections from normalized reader information.

Edit field mappings/section builders here when the output schema changes.
Unit definitions and mesh metadata are here; no openPMD or HDF5 API is used.
Functions return ordinary dictionaries and arrays, ready for the writer.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

from . import __version__
from .reader import (
    Record, Source, SOURCE_PATHS, ROOT_ATTRIBUTES, SOURCE_GROUPS, DATASET_ATTRIBUTES,
    _plain, _iso, _warn, read_pv_values, read_scan, read_scalar, read_event_record,
    read_coordinate, timestamp_locations,
)

SCHEMA_URI = "https://docs.google.com/document/d/1afJG_XUnUa_jOIDKMpQ9RwkARvQwvRgTSCxmgMvF2bc"
SOFTWARE_REPOSITORY = "https://github.com/cbhowmic/IFE_AmSC.git"
# Accepted mapping from the target-schema comment (PNG:TargetTab:Index).
BEAM_DESTINATIONS = {0: "calorimeter", 1: "targetArea", 2: "LAPD"}
PEOPLE_DIRECTORY = "https://hedp.physics.ucla.edu/pages/people.html"
# Verified public defaults (2026-11-24). Never assign UCLA to an unknown person.
PEOPLE = {
    "jackson roth": {"name": "Jackson Roth", "email": "jeroth13@g.ucla.edu",
                     "affiliation": "UCLA", "contactSource": PEOPLE_DIRECTORY},
    "carmen": {"name": "Carmen Constantin", "email": "constant@physics.ucla.edu",
               "affiliation": "UCLA", "contactSource": PEOPLE_DIRECTORY},
    "carmen constantin": {"name": "Carmen Constantin", "email": "constant@physics.ucla.edu",
                          "affiliation": "UCLA", "contactSource": PEOPLE_DIRECTORY},
    "chris niemann": {"name": "Chris Niemann", "email": "cniemann@ucla.edu",
                      "affiliation": "UCLA", "contactSource": PEOPLE_DIRECTORY},
}

# Unit definitions: (conversion to SI, seven SI dimension powers).
# Unit dimensions use openPMD's L, M, T, I, theta, N, J order.
_D0 = (0, 0, 0, 0, 0, 0, 0)
_TIME = (0, 0, 1, 0, 0, 0, 0)
_LENGTH = (1, 0, 0, 0, 0, 0, 0)
_VOLT = (2, 1, -3, -1, 0, 0, 0)
_UNITS = {"": (1., _D0), "1": (1., _D0), "counts": (1., _D0), "count": (1., _D0),
          "s": (1., _TIME), "seconds": (1., _TIME), "sec": (1., _TIME),
          "ms": (1e-3, _TIME), "us": (1e-6, _TIME), "µs": (1e-6, _TIME), "ns": (1e-9, _TIME),
          "m": (1., _LENGTH), "cm": (1e-2, _LENGTH), "mm": (1e-3, _LENGTH),
          "um": (1e-6, _LENGTH), "nm": (1e-9, _LENGTH),
          "V": (1., _VOLT), "mV": (1e-3, _VOLT), "kV": (1e3, _VOLT),
          "A": (1., (0, 0, 0, 1, 0, 0, 0)), "mA": (1e-3, (0, 0, 0, 1, 0, 0, 0)),
          "Hz": (1., (0, 0, -1, 0, 0, 0, 0)), "kHz": (1e3, (0, 0, -1, 0, 0, 0, 0)),
          "MHz": (1e6, (0, 0, -1, 0, 0, 0, 0)), "J": (1., (2, 1, -2, 0, 0, 0, 0)),
          "mJ": (1e-3, (2, 1, -2, 0, 0, 0, 0)), "W": (1., (2, 1, -3, 0, 0, 0, 0)),
          "Pa": (1., (-1, 1, -2, 0, 0, 0, 0)), "Torr": (133.32236842105263, (-1, 1, -2, 0, 0, 0, 0)),
          "torr": (133.32236842105263, (-1, 1, -2, 0, 0, 0, 0)),
          "K": (1., (0, 0, 0, 0, 1, 0, 0)), "rad": (1., _D0), "deg": (math.pi/180, _D0),
          "%": (0.01, _D0)}


# Metadata formatting and identifiers.
def _json(value: Any) -> str:
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _token(text: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_]", "_", text).strip("_") or "record"
    return "r_" + result if result[0].isdigit() else result


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _root_value(sources: Sequence[Source], key: str, warnings: list[str]) -> Any:
    values = [s.attrs.get(key) for s in sources if s.attrs.get(key) not in (None, "")]
    if len({_json(v) for v in values}) > 1:
        _warn(warnings, f"{key} differs between segments; see per-file root attributes")
        return None
    return values[0] if values else None


def _instrument_prefix(pv: str) -> str:
    # Channel-specific digitizers may have different hardware serial numbers.
    return re.sub(r":(Trace|Energy|Calibration|MaxVoltage)$", "", pv) if re.search(r":Ch\d+:", pv) else pv.split(":", 1)[0]


def _record_ids(sources: Sequence[Source]) -> dict[str, str]:
    names = sorted({r.pv for s in sources for r in s.records})
    buckets: dict[str, list[str]] = {}
    for name in names:
        buckets.setdefault(_token(name), []).append(name)
    result = {name: token if len(group) == 1 else token + "_" + hashlib.sha256(name.encode()).hexdigest()[:12]
              for token, group in buckets.items() for name in group}
    if len(set(result.values())) != len(result):
        # A literal PV could itself equal a generated collision suffix.
        result = {name: "pv_" + name.encode().hex() for name in names}
    return result


# Standard root metadata.
def build_root_attributes(metadata: Mapping[str, Any], started_at: str,
                          dependencies: Mapping[str, str]) -> dict[str, Any]:
    """Custom root metadata; openPMD-api manages its standard root attributes."""
    return {"author": metadata.get("converterAuthor", "Chris Niemann"),
            "software": "Phoenix-schema", "softwareVersion": __version__,
            "date": started_at, "softwareDependencies": _json(dependencies)}


# Series-level sections.
def _person(name: str, role: str, metadata: Mapping[str, Any],
            supplied: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve public contacts, per-person configuration, then recorded overrides."""
    key = name.strip().casefold()
    configured = next((value for label, value in metadata.get("people", {}).items()
                       if label.strip().casefold() == key), {})
    result = {"name": name.strip(), "email": "", "affiliation": "", "orcid": "",
              "role": [role], **PEOPLE.get(key, {}), **configured, **dict(supplied or {})}
    if any(k in configured for k in ("email", "affiliation", "orcid")):
        result["contactSource"] = configured.get("contactSource", "metadata.people")
    if any(k in (supplied or {}) for k in ("email", "affiliation", "orcid")):
        result["contactSource"] = (supplied or {}).get("contactSource", "recordedOrSuppliedPersonMetadata")
    if isinstance(result["role"], str):
        result["role"] = [result["role"]]
    return result


def build_people(sources: Sequence[Source], metadata: Mapping[str, Any],
                 warnings: list[str]) -> dict[str, Any]:
    """Use recorded PIs as experimental authors and operators as contributors."""
    people: dict[str, dict[str, Any]] = {}
    pis: list[str] = []
    for source in sources:
        for label, role in (("pi", "principalInvestigator"), ("operator", "operator")):
            name = str(source.attrs.get(ROOT_ATTRIBUTES[label]) or "").strip()
            if not name:
                continue
            recorded = {field: source.attrs[ROOT_ATTRIBUTES[label + suffix]]
                        for field, suffix in (("email", "Email"), ("affiliation", "Affiliation"), ("orcid", "Orcid"))
                        if source.attrs.get(ROOT_ATTRIBUTES[label + suffix]) not in (None, "")}
            entry = _person(name, role, metadata, recorded)
            key = entry["name"].casefold()
            if key in people:
                people[key]["role"] = list(dict.fromkeys(people[key]["role"] + entry["role"]))
                for field in ("email", "affiliation", "orcid"):
                    if entry[field] and people[key][field] != entry[field]:
                        _warn(warnings, f"Conflicting {field} for {entry['name']}; see per-file source metadata")
            else:
                people[key] = entry
            if label == "pi" and key not in pis:
                pis.append(key)
    if len(pis) > 1:
        _warn(warnings, "Recorded PI differs between segments; additional PIs retained as contributors")
    author = dict(people[pis[0]]) if pis else _person("", "principalInvestigator", metadata)
    supplied_author = dict(metadata.get("author", {}))
    if supplied_author.get("name") and supplied_author["name"].casefold() != author["name"].casefold():
        author = _person(supplied_author["name"], "principalInvestigator", metadata, supplied_author)
    else:
        author.update(supplied_author)
        if any(k in supplied_author for k in ("email", "affiliation", "orcid")):
            author["contactSource"] = supplied_author.get("contactSource", "metadata.author")
    if isinstance(author["role"], str):
        author["role"] = [author["role"]]
    contributors = {key: value for key, value in people.items()
                    if key != author["name"].casefold()}
    supplied_contributors = metadata.get("contributors", {})
    entries = supplied_contributors.values() if isinstance(supplied_contributors, Mapping) else supplied_contributors
    for value in entries:
        entry = _person(value["name"], "contributor", metadata, value)
        previous = contributors.get(entry["name"].casefold())
        if previous and "role" not in value:
            entry["role"] = previous["role"]
        contributors[entry["name"].casefold()] = entry
    return {"author": author, "contributors": {f"{i:04d}": v for i, v in enumerate(contributors.values())}}


def build_provenance(sources: Sequence[Source], metadata: Mapping[str, Any], warnings: list[str],
                     *, started_at: str, checksums: bool = True) -> dict[str, Any]:
    """Describe source files and actual conversion policies without inventing missing metadata."""
    files: dict[str, Any] = {}
    for i, s in enumerate(sources):
        timestamp_sources = [{"pv": pv, "path": path, "kind": kind, "indexMapping": "sourceEventIndex"}
                             for pv, path, kind in timestamp_locations(s)]
        files[f"{i:04d}"] = {"role": "primaryAcquisition" if i == 0 else "overflowSegment",
            "name": s.path.name, "uri": s.path.as_uri(), "format": "HDF5",
            "formatVersion": f"superblock-{s.hdf5_superblock_version}",
            "formatVersionSource": "HDF5 file creation property list: superblock version",
            "sizeBytes": s.path.stat().st_size,
            "createdAt": _iso(s.attrs[ROOT_ATTRIBUTES["createdUnixTime"]]) if s.attrs.get(ROOT_ATTRIBUTES["createdUnixTime"]) else s.attrs.get(ROOT_ATTRIBUTES["createdISO"]),
            "checksumAlgorithm": "SHA256" if checksums else None,
            "checksum": _digest(s.path) if checksums else None,
            "timestampSources": timestamp_sources, "hdf5RootAttributes": s.attrs,
            "allocatedRowCount": s.allocated_rows, "recordedEventCount": len(s.rows),
            "calibrationReferences": [{"uri": s.path.as_uri(), "path": p} for p in s.calibration_paths]}
    if not checksums:
        _warn(warnings, "Source checksums disabled by configuration")
    source_software = {key: _root_value(sources, src, warnings) for key, src in
                       (("name", ROOT_ATTRIBUTES["software"]), ("version", ROOT_ATTRIBUTES["softwareVersion"]),
                        ("host", ROOT_ATTRIBUTES["host"]), ("user", ROOT_ATTRIBUTES["user"]),
                        ("scriptName", ROOT_ATTRIBUTES["scriptName"]), ("scriptPath", ROOT_ATTRIBUTES["scriptPath"]),
                        ("repository", ROOT_ATTRIBUTES["repository"]), ("commit", ROOT_ATTRIBUTES["commit"]))}
    source_software.update(metadata.get("sourceSoftware", {}))
    source_software = {k: v for k, v in source_software.items() if v not in (None, "")}
    people = build_people(sources, metadata, warnings)
    configuration = _json({"metadata": metadata, "stream": sources[0].stream, "checksums": checksums})
    return {"schema": {"name": f"UCLA Phoenix {'laser' if sources[0].stream == 'laser' else 'target'} schema",
                       "version": metadata.get("schemaVersion", __version__), "uri": metadata.get("schemaURI", SCHEMA_URI),
                       "compatibleWith": ["openPMD"]},
            **people,
            "sourceFiles": files, "sourceSoftware": source_software,
            "transformation": {"method": "phoenixHDF5ToOpenPMD", "startedAt": started_at,
                "configuration": configuration, "configurationChecksum": hashlib.sha256(configuration.encode()).hexdigest(),
                "softwareRepository": metadata.get("softwareRepository", SOFTWARE_REPOSITORY),
                "softwareCommit": metadata.get("softwareCommit", ""),
                "softwareCommitStatus": metadata.get("softwareCommitStatus", "unavailable"),
                "repositoryCommit": metadata.get("repositoryCommit", ""),
                "codeChecksum": metadata.get("codeChecksum", ""),
                "codeChecksumAlgorithm": "SHA256",
                "codeFiles": metadata.get("codeFiles", []),
                "container": metadata.get("container") or "",
                "containerStatus": "provided" if metadata.get("container") else "notUsed",
                "eventCountMethod": "finite positive entries in per-file event clock",
                "unusedAllocationPolicy": "omit all unrecorded rows; output grows one iteration per recorded event",
                "staleValuePolicy": "preserve recorded values and timestamps; do not interpolate or forward-fill",
                "missingValuePolicy": "preserve recorded numeric NaNs; omit absent records and frames",
                "timestampConversion": "preserve source numeric values; no invented timestamps",
                "timestampMatching": "exact PV name and sourceEventIndex; image dataset suffix is original event row",
                "missingTimestampPolicy": "omit missing/nonfinite timestamps",
                "nominalRepetitionRateMethod": "1 / median(positive finite recorded PNG-lumina-digitizer:Period)",
                "warnings": warnings},
            "validation": {"status": "notValidated", "validator": "", "validatorVersion": "", "validatedAt": "",
                           "checksPerformed": [], "warningCount": len(warnings),
                           "errorCount": 0, "warnings": warnings, "errors": []}}


def build_facility(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Build fixed facility identity and supplied overrides."""
    return {"name": "UCLA Phoenix Laser Facility", "shortName": "Phoenix",
            "institution": "University of California, Los Angeles", "systemName": "Phoenix",
            "facilityType": "laserFacility", "location": "Los Angeles, California, USA",
            "description": "UCLA's Phoenix Laser Laboratory uses high-energy pulsed lasers to create and diagnose laboratory plasmas for laser-plasma interaction, high-energy-density physics, and laboratory astrophysics research.",
            "contactName": "Chris Niemann", "contactEmail": "cniemann@ucla.edu",
            "website": "https://hedp.physics.ucla.edu/pages/phoenix.html",
            "contactSource": PEOPLE_DIRECTORY,
            **dict(metadata.get("facility", {}))}


def build_pv_inventory(sources: Sequence[Source]) -> dict[str, Any]:
    """Keep declared and discovered PV inventories separate across segments."""
    discovered: dict[str, set[str]] = {k: set() for k in ("scalarPVs", "arrayPVs", "imagePVs")}
    for s in sources:
        for r in s.records:
            key = {"scalar": "scalarPVs", "waveform": "arrayPVs", "image": "imagePVs"}[r.representation]
            discovered[key].add(r.pv)
    return {"declared": {k: sorted({v for s in sources for v in s.declared[k]}) for k in discovered},
            "discovered": {k: sorted(v) for k, v in discovered.items()}}


def build_instruments(sources: Sequence[Source], metadata: Mapping[str, Any], warnings: list[str]) -> dict[str, Any]:
    """Map recorded and supplied instrument identities into run/instruments."""
    entries: dict[str, Any] = {}
    fields = {"Manufacturer_RBV": "manufacturer", "Manufacturer": "manufacturer", "Model_RBV": "model",
              "Model": "model", "SerialNumber_RBV": "serialNumber", "SerialNumber": "serialNumber",
              "FirmwareVersion_RBV": "firmwareVersion", "Type_RBV": "type"}
    for s in sources:
        for pv, value in s.instrument_attrs.items():
            prefix, _, suffix = pv.rpartition(":")
            if suffix not in fields or value in (None, ""):
                continue
            prefix = prefix.removesuffix(":cam1")
            key = _token(prefix)
            entry = entries.setdefault(key, {"name": prefix, "type": "unknown", "sourcePVPrefix": prefix})
            field_name = fields[suffix]
            if field_name in entry and entry[field_name] not in (value, "unknown"):
                raise ValueError(f"Instrument {prefix} {field_name} changes across overflow files")
            entry[field_name] = value
    for s in sources:
        for r in s.records:
            prefix = r.pv if r.representation == "image" else _instrument_prefix(r.pv)
            if r.representation == "image":
                prefix = prefix.split(":", 1)[0]
            key = _token(prefix)
            if r.representation == "image":
                entries.setdefault(key, {"name": prefix, "type": "camera", "sourcePVPrefix": prefix})
                if entries[key]["type"] == "unknown":
                    entries[key]["type"] = "camera"
    for key, entry in metadata.get("instruments", {}).items():
        entries.setdefault(key, {}).update(entry)
    return entries


def build_scan(sources: Sequence[Source], warnings: list[str]) -> dict[str, Any] | None:
    if not any(s.scan_paths for s in sources):
        return None
    variables: dict[str, Any] = {}
    for source_index, source in enumerate(sources):
        for path, attrs, values in read_scan(source):
            entry = variables.setdefault(path, {
                "name": path.rsplit("/", 1)[-1],
                "sourcePV": attrs.get(DATASET_ATTRIBUTES["pvName"], path.rsplit("/", 1)[-1]),
                "unit": attrs.get(DATASET_ATTRIBUTES["units"]),
                "description": attrs.get(DATASET_ATTRIBUTES["description"]),
                "actionValues": [], "sourcePath": path,
                "sourceFileIndices": [], "sourceEventIndices": [],
            })
            if entry["unit"] != attrs.get(DATASET_ATTRIBUTES["units"]):
                raise ValueError(f"Scan variable units change between segments: {path}")
            entry["actionValues"].extend(values)
            entry["sourceFileIndices"].extend([source_index] * len(source.rows))
            entry["sourceEventIndices"].extend(source.rows.tolist())
    filename = _root_value(sources, ROOT_ATTRIBUTES["actionListFilename"], warnings) or ""
    return {"actionListFilename": filename, "actionListFilePath": filename,
            "actionListPathSource": ROOT_ATTRIBUTES["actionListFilename"] if filename else "",
            "sourceGroup": "/" + SOURCE_GROUPS["scan"],
            "description": "Recorded scan command values in event order",
            "variables": {f"{i:04d}": v for i, v in enumerate(variables.values())}}


def _record_references(sources: Sequence[Source], prefixes: tuple[str, ...]) -> list[dict[str, Any]]:
    """Reference recorded channels without promoting per-event readings to constants."""
    ids = _record_ids(sources)
    entries: dict[str, Any] = {}
    for index, source in enumerate(sources):
        for record in source.records:
            if record.pv.startswith(prefixes):
                entry = entries.setdefault(record.pv, {"sourcePV": record.pv, "recordId": ids[record.pv], "sourceFiles": []})
                entry["sourceFiles"].append({"index": index, "path": record.path,
                    "unit": record.attrs.get(DATASET_ATTRIBUTES["units"]) or "",
                    "description": record.attrs.get(DATASET_ATTRIBUTES["longDescription"]) or record.attrs.get(DATASET_ATTRIBUTES["description"]) or ""})
    return [entries[pv] for pv in sorted(entries)]


def build_experiment_settings(sources: Sequence[Source], metadata: Mapping[str, Any], warnings: list[str]) -> dict[str, Any]:
    """Build target descriptions and channel references; unresolved semantics stay empty."""
    result = {"experimentName": _root_value(sources, ROOT_ATTRIBUTES["experimentName"], warnings) or "",
              "description": _root_value(sources, ROOT_ATTRIBUTES["runDescription"], warnings) or "",
              "descriptionSource": ROOT_ATTRIBUTES["runDescription"] if _root_value(sources, ROOT_ATTRIBUTES["runDescription"], warnings) else "",
              "target": {"description": _root_value(sources, ROOT_ATTRIBUTES["targetDescription"], warnings) or "",
                         "chamber": _root_value(sources, ROOT_ATTRIBUTES["targetChamber"], warnings) or "",
                         "positioning": {"coordinateSystem": "", "recordReferences": _record_references(sources, ("Target:",))}},
              "environment": {
                  "vacuum": {"primaryGauge": "", "recordReferences": _record_references(sources, ("Vacuum:DS:", "Vacuum:PressureControl:", "Vacuum:Pump:", "Vacuum:Turbo"))},
                  "gas": {"species": "", "controllerGasAssignments": "", "recordReferences": _record_references(sources, ("Vacuum:Gas:",))}},
              "focusingOptics": {"description": _root_value(sources, ROOT_ATTRIBUTES["focusingOptics"], warnings) or ""}}
    supplied = metadata.get("experimentSettings", {})
    for k, v in supplied.items():
        if isinstance(v, Mapping) and isinstance(result.get(k), dict):
            result[k].update(v)
        else:
            result[k] = v
    return result


def build_run(sources: Sequence[Source], metadata: Mapping[str, Any], warnings: list[str]) -> dict[str, Any]:
    """Assemble one logical run from all ordered overflow segments."""
    first = sources[0]
    modes = np.unique(read_pv_values(sources, SOURCE_PATHS["mode"]))
    modes = modes[np.isfinite(modes)]
    period = read_pv_values(sources, SOURCE_PATHS["digitizerPeriod"])
    period = period[np.isfinite(period) & (period > 0)]
    supplied = metadata.get("run", {})
    result = {"identifier": supplied.get("identifier", f"UCLA-PHOENIX:{first.stream}:{first.date}:{first.run_number}"),
              "runNumber": first.run_number, "stream": first.stream,
              "mode": int(modes[0]) if len(modes) == 1 else "mixed" if len(modes) else None,
              "description": _root_value(sources, ROOT_ATTRIBUTES["runDescription"], warnings) or supplied.get("description"),
              "relatedRunIdentifiers": supplied.get("relatedRunIdentifiers", []),
              "startTime": _iso(first.times[0]), "endTime": _iso(sources[-1].times[-1]),
              "startTimeSource": f"sourceFiles/0000:{first.clock_path}[{first.rows[0]}]",
              "endTimeSource": f"sourceFiles/{len(sources)-1:04d}:{sources[-1].clock_path}[{sources[-1].rows[-1]}]",
              "triggerPV": _root_value(sources, ROOT_ATTRIBUTES["triggerPV"], warnings),
              "recordedEventCount": sum(len(s.rows) for s in sources),
              "sourceFileCount": len(sources), "pvInventory": build_pv_inventory(sources),
              "instruments": build_instruments(sources, metadata, warnings)}
    requested = [s.attrs.get(ROOT_ATTRIBUTES["requestedEventCount"]) for s in sources]
    if all(v is not None for v in requested):
        result["requestedEventCount"] = sum(int(v) for v in requested)
        result["requestedEventCountSource"] = "sourceFiles:N_requested"
        result["requestedEventCountAssumed"] = False
    else:
        configured = supplied.get("requestedEventCount")
        fallback = 10000 if configured is None else configured
        if isinstance(fallback, bool) or int(fallback) != fallback or fallback < 0:
            raise ValueError("run.requestedEventCount must be a nonnegative integer")
        result["requestedEventCount"] = int(fallback)
        result["requestedEventCountSource"] = "userConfirmedFallback" if configured is None else "metadata.run.requestedEventCount"
        result["requestedEventCountAssumed"] = configured is None
        _warn(warnings, f"N_requested unavailable for at least one source; requestedEventCount={fallback} from {result['requestedEventCountSource']}, not an output allocation")
    if len(period):
        result["nominalRepetitionRateHz"] = float(1.0 / np.median(period))
    else:
        _warn(warnings, "nominalRepetitionRateHz unavailable: no positive recorded digitizer period")
    scan = build_scan(sources, warnings)
    if scan:
        result["scan"] = scan
    if first.stream == "targetDiagnostics":
        values = read_pv_values(sources, SOURCE_PATHS["beamDestination"])
        result.update(beamDestination="", beamDestinationLabel="", beamDestinationSource="", beamDestinationStatus="unavailable")
        if len(values):
            if len(values) != result["recordedEventCount"] or not np.all(np.isfinite(values)):
                result["beamDestinationStatus"] = "incomplete"
            elif not np.all(np.isin(values, list(BEAM_DESTINATIONS))):
                result["beamDestinationStatus"] = "unrecognized"
            elif len(np.unique(values)) != 1:
                result["beamDestinationStatus"] = "varies"
            else:
                code = int(values[0])
                result.update(beamDestination=code, beamDestinationLabel=BEAM_DESTINATIONS[code],
                              beamDestinationSource=SOURCE_PATHS["beamDestination"], beamDestinationStatus="fromSource")
        if result["beamDestinationStatus"] != "fromSource":
            _warn(warnings, f"beamDestination {result['beamDestinationStatus']}; run attribute left empty, recorded per-event values preserved")
        result["experimentSettings"] = build_experiment_settings(sources, metadata, warnings)
    else:
        wait = _root_value(sources, ROOT_ATTRIBUTES["waitForSlowScopes"], warnings)
        unit = metadata.get("waitForSlowScopesUnit", "ms")
        if wait is not None and unit in {"s", "ms"}:
            result["acquisitionSettings"] = {"waitForSlowScopesMs": float(wait) * (1000 if unit == "s" else 1)}
        elif wait is not None:
            _warn(warnings, "WAIT_FOR_SLOW_SCOPES source unit unconfirmed; supply waitForSlowScopesUnit=s or ms")
    return result


def build_sections(sources: Sequence[Source], metadata: Mapping[str, Any] | None = None, *,
                   started_at: str | None = None, checksums: bool = True) -> dict[str, Any]:
    """Assemble the provenance, facility and run schema sections."""
    metadata = dict(metadata or {})
    warnings = list(dict.fromkeys(w for s in sources for w in s.warnings))
    unknown_units = sorted({str(r.attrs.get(DATASET_ATTRIBUTES["units"], "")).strip() for s in sources for r in s.records
                            if str(r.attrs.get(DATASET_ATTRIBUTES["units"], "")).strip() not in _UNITS and r.pv not in metadata.get("units", {})})
    if unknown_units:
        _warn(warnings, "Unmapped source units retained with unitStatus=unknown: " + ", ".join(unknown_units))
    run = build_run(sources, metadata, warnings)
    provenance = build_provenance(sources, metadata, warnings, started_at=started_at or _now(), checksums=checksums)
    provenance["validation"]["warningCount"] = len(warnings)
    return {"provenance": provenance, "facility": build_facility(metadata), "run": run}


# Per-event metadata, values, units and grid interpretation.
def build_iteration(source: Source, local_index: int, event_index: int, source_file_index: int,
                    f: Any) -> dict[str, Any]:
    row = int(source.rows[local_index])
    result = {"eventIndex": event_index, "sourceFileIndex": source_file_index,
              "sourceEventIndex": row, "eventTimeSource": source.clock_path}
    shot = read_scalar(f, SOURCE_PATHS["shotNumber"], row)
    if shot is not None and math.isfinite(shot) and shot == math.floor(shot):
        result["shotNumber"] = int(shot)
    if source.stream == "laser":
        mode = read_scalar(f, SOURCE_PATHS["mode"], row)
        if mode in (0, 1):
            result["fullSystemShot"] = mode == 1
    return result


def build_record(record: Record, source: Source, row: int, f: Any,
                 metadata: Mapping[str, Any], instruments: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Read one event's value and metadata; missing images are not reindexed."""
    event = read_event_record(record, row, f)
    if event is None:
        return None
    data = event.data
    attrs = {"sourcePVName": record.pv, "sourcePath": event.path,
             "representation": record.representation, "source": event.attributes,
             "description": record.attrs.get(DATASET_ATTRIBUTES["longDescription"]) or record.attrs.get(DATASET_ATTRIBUTES["description"])}
    classification = metadata.get("classifications", {}).get(record.pv, {})
    attrs.update({k: classification[k] for k in ("instrumentId", "category", "role", "classificationSource", "description") if k in classification})
    if "instrumentId" not in attrs:
        matches = [(len(str(v.get("sourcePVPrefix", ""))), key) for key, v in instruments.items()
                   if v.get("sourcePVPrefix") and (record.pv == v["sourcePVPrefix"] or record.pv.startswith(v["sourcePVPrefix"] + ":"))]
        if matches:
            attrs["instrumentId"] = max(matches)[1]
    if event.timestamp is not None and math.isfinite(event.timestamp):
        attrs.update(sourceTimestamp=event.timestamp, sourceTimestampSource=event.timestamp_path)
        convention = metadata.get("timestampConvention", {})
        if convention.get("unit"):
            attrs["sourceTimestampUnit"] = convention["unit"]
        if convention.get("reference"):
            attrs["sourceTimestampReference"] = convention["reference"]
    if event.pv_timestamp is not None and math.isfinite(event.pv_timestamp):
        attrs.update(pvSourceTimestamp=event.pv_timestamp, pvSourceTimestampSource=record.timestamp_path)
    if data.dtype.kind in "SUO":
        # openPMD mesh datasets are numeric. Encode text losslessly as UTF-8 bytes.
        attrs["sourceTextShape"] = list(data.shape)
        attrs["textEncoding"] = "UTF-8 JSON"
        data = np.frombuffer(_json(_plain(data)).encode("utf-8"), dtype=np.uint8).copy()
    if data.dtype.kind == "b":
        attrs["sourceBoolean"] = True
        data = data.astype(np.uint8)
    data = np.ascontiguousarray(data.reshape(1) if data.ndim == 0 else data)
    return data, attrs


def build_mesh_metadata(record: Record, data: np.ndarray, row: int, f: Any,
                        metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve grid and unit semantics without touching the output backend."""
    grid: dict[str, Any] = {}
    attrs: dict[str, Any] = {}
    grid["axis_labels"] = (["y", "x"] if record.representation == "image" and data.ndim == 2
                        else ["value"] if record.representation == "scalar" and data.size == 1
                        else ["sample"] if data.ndim == 1 else [f"axis{i}" for i in range(data.ndim)])
    grid["grid_spacing"] = [1.] * data.ndim
    grid["grid_global_offset"] = [0.] * data.ndim
    grid["grid_unit_SI"] = 1.
    grid["time_offset"] = 0.
    if record.coordinate_path:
        coord, coordinate_pv, coord_unit = read_coordinate(record, row, f)
        attrs["coordinateSourcePath"] = record.coordinate_path
        attrs["coordinateSourcePV"] = coordinate_pv
        attrs["coordinateUnit"] = coord_unit
        if coord.ndim == data.ndim == 1 and len(coord) > 1 and np.all(np.isfinite(coord)):
            spacing = np.diff(coord)
            if spacing[0] > 0 and np.allclose(spacing, spacing[0], rtol=1e-5, atol=max(abs(spacing[0])*1e-8, 1e-15)) and coord_unit in _UNITS:
                grid["grid_spacing"] = [float(spacing[0])]
                grid["grid_global_offset"] = [float(coord[0])]
                grid["grid_unit_SI"] = _UNITS[coord_unit][0]
                grid["axis_labels"] = ["time" if _UNITS[coord_unit][1] == _TIME else "coordinate"]
                attrs["gridStatus"] = "fromRecordedCoordinate"
            else:
                attrs["gridStatus"] = "sampleIndex; see explicit coordinate record"
    unit = str(record.attrs.get(DATASET_ATTRIBUTES["units"], "counts" if record.representation == "image" else "")).strip()
    mapping = metadata.get("units", {}).get(record.pv)
    if mapping:
        factor, dimensions = float(mapping["unitSI"]), tuple(mapping["unitDimension"])
        if len(dimensions) != 7 or not math.isfinite(factor) or factor <= 0:
            raise ValueError(f"Invalid unit mapping for {record.pv}")
        status = "configured"
    else:
        factor, dimensions = _UNITS.get(unit, (1., _D0))
        status = "fromSourceUnits" if unit in _UNITS and unit else "unknown"
    attrs.update(unitLabel=unit, unitStatus=status)
    return {"grid": grid, "attributes": attrs, "unitSI": factor, "unitDimension": dimensions}
