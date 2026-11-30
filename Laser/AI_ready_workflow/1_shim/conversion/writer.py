"""Serialize prepared Phoenix sections and records to openPMD/ADIOS2 BP5.

This module owns output attribute types, BP5 configuration, the iteration loop,
chunk lifetime/flush, and publication of completed output. It does not define
source paths, unit mappings, or facility/schema field mappings.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

import h5py
import numpy as np

from .reader import Record, Source, _plain, open_source
from .schema import (
    _json, _now, _record_ids, build_iteration, build_record, build_mesh_metadata,
    build_root_attributes,
)

# ADIOS2 modifiable attributes must retain their types across every step.
def _set_attrs(target: Any, values: Mapping[str, Any], prefix: str = "") -> None:
    for key, value in values.items():
        name = f"{prefix}:{key}" if prefix else str(key)
        if value is None:
            continue
        if isinstance(value, Mapping):
            _set_attrs(target, value, name)
        else:
            value = _plain(value)
            if isinstance(value, list):
                # Encode nested/empty/heterogeneous lists as JSON, never Python repr.
                if not value or any(isinstance(v, (dict, list)) or v is None for v in value):
                    value = _json(value)
                elif len({type(v) for v in value}) != 1:
                    value = _json(value)
                elif isinstance(value[0], bool):
                    value = np.asarray(value, dtype=np.uint8)
                elif isinstance(value[0], int):
                    value = np.asarray(value, dtype=np.int64)
                elif isinstance(value[0], float):
                    value = np.asarray(value, dtype=np.float64)
            elif isinstance(value, bool):
                value = bool(value)
            elif isinstance(value, int):
                # pybind's automatic integer conversion changes width at 256,
                # which ADIOS2 cannot accept for a modifiable step attribute.
                unsigned = key in {"eventIndex", "sourceEventIndex", "sourceFileIndex", "shotNumber", "runNumber", "sizeBytes"} or key.endswith("Count")
                value = np.uint64(value) if unsigned and value >= 0 else np.int64(value)
            elif isinstance(value, float):
                value = np.float64(value)
            target.set_attribute(name, value)


def _write_record(io: Any, iteration: Any, record_id: str, record: Record,
                  data: np.ndarray, attrs: dict[str, Any], row: int, f: Any,
                  metadata: Mapping[str, Any]) -> None:
    resolved = build_mesh_metadata(record, data, row, f, metadata)
    mesh = iteration.meshes[record_id]
    mesh.geometry = io.Geometry.cartesian
    mesh.data_order = "C"
    grid = resolved["grid"]
    mesh.axis_labels = grid["axis_labels"]
    mesh.grid_spacing = grid["grid_spacing"]
    mesh.grid_global_offset = grid["grid_global_offset"]
    mesh.grid_unit_SI = grid["grid_unit_SI"]
    mesh.time_offset = grid["time_offset"]
    enum = [io.Unit_Dimension.L, io.Unit_Dimension.M, io.Unit_Dimension.T, io.Unit_Dimension.I,
            io.Unit_Dimension.theta, io.Unit_Dimension.N, io.Unit_Dimension.J]
    mesh.unit_dimension = {k: float(v) for k, v in zip(enum, resolved["unitDimension"])}
    component = mesh["value"]
    component.unit_SI = resolved["unitSI"]
    component.position = [0.] * data.ndim
    component.reset_dataset(io.Dataset(data.dtype, list(data.shape)))
    component.store_chunk(data)
    _set_attrs(mesh, {**attrs, **resolved["attributes"]})


def write_series(sources: Sequence[Source], output_path: str | Path,
                 sections: Mapping[str, Any], metadata: Mapping[str, Any],
                 *, started_at: str) -> dict[str, Any]:
    """Write recorded events continuously; publish only after a successful close.

    No fixed number of iterations is allocated. Input source descriptors and
    assembled sections are supplied by the coordinator. Existing output is
    preserved; failed writes retain their unique partial output for diagnosis.
    """
    import openpmd_api as io

    started = started_at
    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    record_ids = _record_ids(sources)
    temporary = output.with_name(f".{output.stem}.partial-{uuid.uuid4().hex}.bp5")
    config = _json({"iteration_encoding": "variable_based", "adios2": {"engine": {"type": "bp5", "parameters": {"StatsLevel": "1"}}}})
    series = io.Series(str(temporary), io.Access_Type.create_linear, config)
    count = 0
    previous_time: float | None = None
    try:
        _set_attrs(series, build_root_attributes(metadata, started, {
            "openpmd_api": io.__version__, "h5py": h5py.__version__, "numpy": np.__version__,
        }))
        _set_attrs(series, sections)
        total = sum(len(s.rows) for s in sources)
        for source_index, source in enumerate(sources):
            with open_source(source.path) as f:
                for local_index, source_row in enumerate(source.rows):
                    iteration = series.write_iterations()[count]
                    event_time = float(source.times[local_index])
                    iteration.time = event_time
                    iteration.time_unit_SI = 1.
                    iteration.dt = 0. if previous_time is None else event_time - previous_time
                    _set_attrs(iteration, build_iteration(source, local_index, count, source_index, f))
                    # Keep chunks alive until close() flushes deferred stores.
                    chunks = []
                    for record in source.records:
                        result = build_record(record, source, int(source_row), f, metadata, sections["run"]["instruments"])
                        if result is None:
                            continue
                        data, attrs = result
                        chunks.append(data)
                        _write_record(io, iteration, record_ids[record.pv], record, data, attrs,
                                      int(source_row), f, metadata)
                    count += 1
                    if count == total:
                        series.set_attribute("provenance:transformation:completedAt", _now())
                    iteration.close()
                    previous_time = event_time
        series.close()
    except Exception as exc:
        try:
            series.close()
        except Exception:
            pass
        raise RuntimeError(f"Conversion failed; partial output retained at {temporary}: {exc}") from exc
    # Recheck to avoid replacing output created concurrently during conversion.
    if output.exists():
        raise FileExistsError(f"Output appeared during conversion; completed Series retained at {temporary}")
    os.rename(temporary, output)
    return {"output": str(output), "stream": sources[0].stream, "runNumber": sources[0].run_number,
            "sourceFileCount": len(sources), "recordedEventCount": count,
            "warnings": sections["provenance"]["transformation"]["warnings"], "validationStatus": "notValidated"}

