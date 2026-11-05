# RHINO Feature Extraction Layer

Scientists edit **feature_spec.json** and run one file:

~~~bash
cd RHINO/AI_ready_workflow/3_feature_extraction
python build_features.py
~~~

The command validates the JSON, selects campaign runs, reads requested scalar
attributes and ADIOS values, joins them into a feature table, and writes a CSV
with a provenance manifest. No backend Python file needs to be edited or run.

To preview the configured inputs, feature selection, and output destination:

~~~bash
python build_features.py --dry-run
~~~

A dry run validates configuration, paths, and SQL result columns without reading
scientific arrays or writing outputs. It does not verify that every data replica
is accessible or that every selected run has every feature.

A separate JSON can be selected with --spec /path/to/feature_spec.json.
The default JSON is always the one beside build_features.py, regardless of the
shell's current working directory. Paths inside JSON resolve relative to that
JSON file, with ~ expanded. Absolute paths are also supported.

## Files

| File or directory | Role |
| --- | --- |
| build_features.py | The only public Python entry point |
| feature_spec.json | Execution settings and metadata/input/output definitions |
| _feature/ | Backend validation, SQL and ADIOS readers, table assembly, and provenance writers |
| README.md | Configuration and usage instructions |
| outputs/ | Existing explicit exports; new destinations are controlled by JSON |

## Configure the workflow

The workflow object contains the execution settings previously passed on the
command line. The checked-in example uses the published NERSC campaign store.
Change paths for your own account/computer; feature definitions remain below it.

~~~json
"workflow": {
  "campaign_index": "/path/to/published/IFE/rhino.acx",
  "campaign_store": "/path/to/published/IFE",
  "query_dir": "../2_campaign/queries",
  "archive_pattern": "rhino-20%.aca",
  "missing_values": "report",
  "output": {
    "mode": "versioned",
    "dataset_root": "/path/to/ml-datasets"
  }
}
~~~

| Setting | What to choose |
| --- | --- |
| campaign_index | Existing authoritative .acx from the campaign layer |
| campaign_store | Base directory resolving the ACA names stored in that index |
| query_dir | Directory containing the SQL files referenced by features |
| archive_pattern | SQL LIKE pattern selecting archives, e.g. rhino-2026-04-29.aca or rhino-20%.aca |
| missing_values | report: show missing values and save them; error: stop before writing if any table value is missing |
| output.mode | versioned for immutable canonical datasets; export for an explicitly replaceable CSV |
| output.dataset_root | Required for versioned mode; destination containing one directory per CSV content hash |
| output.path | Required for export mode; destination CSV filename |

For the current dated campaign layout, campaign_store is the directory containing
rhino-2026-04-29.aca, not its parent. If an older index stores names containing a
subdirectory, choose the base that resolves those recorded names correctly.
The default rhino-20%.aca pattern selects dated data ACAs and excludes the separate
model-training ACA. The index is opened read-only.

## Select the table columns

Keep schema_version at 1. The metadata, inputs, and outputs lists define the
columns and their order. Inputs and outputs must each contain at least one entry.
Every feature has a unique key, a role matching its list, and a supported source.
The keys archive, datasetid, and run_id are reserved for campaign identity.

SQL-backed entries select a column from a reusable query:

~~~json
{
  "key": "burn_fraction",
  "display_name": "Burn fraction [-]",
  "role": "input",
  "source": "campaign_sql",
  "query": "list_burn_fraction.sql",
  "column": "burn_fraction"
}
~~~

Every feature SQL query must return archive, datasetid, run_id, and the requested
column. The archive_name parameter is bound from workflow.archive_pattern; the
backend also applies that selection to returned rows. SQL queries stay within
query_dir, and duplicate campaign identities in a feature query stop the build.
At least one SQL-backed feature is required to establish the selected run rows.

ADIOS-backed entries read a variable through the corresponding ACA:

~~~json
{
  "key": "tritium_in_isotope_separation",
  "display_name": "Tritium in isotope separation [g]",
  "role": "output",
  "source": "campaign_adios",
  "variable": "/data/inventory/Tritium/mass_steady",
  "subsystem": "Isotope_Seperation",
  "index": 10
}
~~~

Campaign variables are addressed as <run_id>/<variable path>. The optional index
selects a zero-based element from the read value. In this example, index 10 refers
to isotope separation in the existing RHINO subsystem ordering. Confirm the
scientific meaning before changing it. Without index, the returned value is
retained as supplied by the ADIOS reader. Missing variables become missing table
values; out-of-range indexes stop the build.

The supplied feature definitions remain:

| Role | Columns |
| --- | --- |
| Metadata | simulation_date, simulation_time, simulation_datetime |
| Inputs | tritium_burning_rate, burn_fraction |
| Outputs | plant_doubling_time_days, minimum_startup_inventory_g, tritium_in_isotope_separation |

The backend outer-joins SQL features by archive + datasetid + run_id, adds the
requested ADIOS features, sorts rows deterministically, and reports missing
values. The output begins with those three identity columns, followed by metadata,
inputs, and outputs in JSON order. Metadata describes the run and is not a model
input. Keep feature keys aligned with the downstream training configuration.

## Output and provenance

In versioned mode, the selected dataset_root receives:

~~~text
<12-character CSV SHA-256>/
    rhino_features.csv
    dataset_manifest.json
~~~

Identical CSV content reuses the existing version. The manifest retains the full
SHA-256 digest, row count, columns, source index/hash, selected archives, feature
spec/hash, SQL query hashes, input/output keys, and generator identity. This layout
and manifest format remain compatible with the existing training dataset loader.
The checked-in dataset_root points to durable NERSC project storage; local users
should choose their own persistent location.

For a replaceable export, replace the output object with:

~~~json
"output": {
  "mode": "export",
  "path": "outputs/rhino_features.csv"
}
~~~

This writes the CSV plus outputs/rhino_features.manifest.json. Real export runs
replace files at those names. Do not include dataset_root in export mode or path
in versioned mode. The same python build_features.py command runs either mode.

## Simulation Datetime Provenance

The shim writes a series-level `/date` attribute by combining the source
scenario directory (`YYYY-MM-DD`) with the run filename prefix (`HH-MM-SS`). For
example:

```text
scenario directory: .../2026-04-29/
run filename:       14-24-04_IFE_...pkl
stored attribute:   date = 2026-04-29T14:24:04
```

During campaign ingestion this attribute is indexed in the `.acx`. The
`list_simulation_datetime.sql` query reads it and produces three CSV columns:
`simulation_date`, `simulation_time`, and `simulation_datetime`. Existing BP5
products created with the old hardcoded date must be regenerated and
re-ingested before these columns contain the corrected per-run values.
