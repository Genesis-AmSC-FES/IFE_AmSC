# Phoenix laser and target conversion

Convert Phoenix HDF5 acquisitions to openPMD/ADIOS2 BP5 using **`convert_laser.py`**.
The same entrypoint handles laser and target data, individual files, and directories.

## Code structure

| File | Purpose |
| --- | --- |
| `convert_laser.py` | Command line entrypoint: discover inputs, identify acquisition type, group files by run, and start conversion. |
| `laser_shim.py` | Python API and coordinator: read a run, assemble its metadata, and write the output. |
| `conversion/reader.py` | Read HDF5 files, select recorded events, and order overflow segments. Edit source-format mappings here when saved data changes. |
| `conversion/schema.py` | Build the output metadata sections and apply field and unit mappings. |
| `conversion/writer.py` | Write events to BP5 and publish completed output. |
| `conversion/__init__.py` | Package version. |
| `convert_laser.slurm` | Run the converter in a Perlmutter Slurm allocation. |
| `tests/developer/test_*.py` | Automated converter and checker tests. |
| `tests/developer/acquisition_checks.py` | Compare an HDF5 acquisition with its converted BP5 output. |
| `tests/acquisition_validation.ipynb` | Compare one selected HDF5 file with its BP5 output, inspect metadata, and plot matching records. |

`legacy/` contains the earlier implementation; the converter does not import it.
`logs/` contains batch manifests, code snapshots, submission records, and job logs.
Both directories are excluded from Git.

## Environment

Use Python 3.10+ with `numpy`, `h5py`, and `openpmd-api` built with ADIOS2 BP5 support.
On Perlmutter, activate the existing environment:

```bash
module load python
conda activate IFE_AmSC
```

Run the commands below from `1_shim/`. Set the output location once:

```bash
export LASER_BP_OUT_DIR=/global/cfs/cdirs/m3239/2026_FES-AmSC/data/laser/bp_output
```

## Conversion examples

### One HDF5 file

```bash
python convert_laser.py /path/to/acquisition.h5 \
  --out-dir "$LASER_BP_OUT_DIR"
```

### Multiple HDF5 files

```bash
python convert_laser.py /path/to/acquisition.h5 /path/to/acquisition_1.h5 \
  --out-dir "$LASER_BP_OUT_DIR"
```

Files from the same run, date, and acquisition type are combined into one output.
Pass all overflow segments together. Files belonging to different runs produce
separate outputs. Only recorded events become iterations; unused preallocated
rows do not create output events.

### A directory containing HDF5 files

```bash
python convert_laser.py /path/to/acquisition_directory \
  --out-dir "$LASER_BP_OUT_DIR" --dry-run
```

`--dry-run` previews file grouping and recorded event counts without writing.
Remove it to convert. A directory can contain multiple runs and nested acquisition
folders. Use the preview to check input validity before submitting a batch.

The acquisition type is detected automatically when the file metadata, filename,
or directory identifies it. For ambiguous files, add `--stream laser` or
`--stream target` after confirming their type.

Outputs are named `laser-run-<id>-<date>.bp5` or
`targetDiagnostics-run-<id>-<date>.bp5`. Each BP5 directory is one logical output.
Existing outputs are never overwritten; add `--skip-existing` when resuming the
same conversion. Separate invocations do not append overflow segments to an
existing output. Optional metadata overrides can be supplied with
`--metadata /path/to/metadata.json`. See `python convert_laser.py --help` for options.

## Slurm jobs

Use a compute allocation for conversions. The batch script activates `IFE_AmSC`
and runs the same `convert_laser.py` entrypoint. For a directory conversion:

```bash
export LASER_DATA_ROOT=/path/to/acquisition_directory
mkdir -p logs
sbatch --output=logs/convert-%j.out --error=logs/convert-%j.err convert_laser.slurm
```

The script uses `LASER_BP_OUT_DIR` set above. Without overrides, its input is the
laser data root and its output is that root's `bp_output/` directory.
`LASER_SHIM_DIR` selects another converter location, and `LASER_CONDA_ENV` selects
another environment. Adjust the account, time limit, and resources for your allocation.

For prepared batches, `LASER_RUN_MANIFEST` selects a JSON manifest whose `runs`
list contains each run's `sourceFiles`. Submit it as a Slurm array; each task index
selects one logical run, including all its overflow segments. The submitted full
conversion batch uses this mode, with manifests and job records under `logs/`.

Check jobs with `squeue -u "$USER"` and read their `.out` and `.err` files for
progress or failures.

## Schema reference

The laser and target outlines are maintained in the two tabs of the
[schema design document](https://docs.google.com/document/d/1afJG_XUnUa_jOIDKMpQ9RwkARvQwvRgTSCxmgMvF2bc/edit?tab=t.acypkvuzhqht).

## Inspect a converted file

Open `tests/acquisition_validation.ipynb` with the `IFE_AmSC` kernel. Set only
`BP5_FILE` to one completed `.bp5` output and Run All. The notebook finds the
original HDF5 file(s) from its provenance, compares every recorded event, prints
the complete stored metadata/schema values, and plots source/output comparisons.
The recorded source paths must remain accessible. Developer checks live in
`tests/developer/`; old generated reports are kept under ignored `logs/`.
