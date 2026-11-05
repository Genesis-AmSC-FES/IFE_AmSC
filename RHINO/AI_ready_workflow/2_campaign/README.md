# RHINO Campaign Management Layer

This layer organizes the shim's openPMD/ADIOS BP5 datasets into dated HPC Campaign
metadata archives (.aca), publishes those archives, and builds a searchable
SQLite campaign index (.acx) for queries and feature extraction.

Use **campaign.py** as the single entry point. Implementation modules live under
_internal/; there are no separate Bash entry points or shell configuration files.
The shim is unchanged.

## Quick start

Activate the IFE environment described in the repository README, then run from
this directory:

```bash
cd RHINO/AI_ready_workflow/2_campaign
python campaign.py build --dry-run
python campaign.py build
```

**TAR creation is disabled by default.** The default build creates ACAs with live
BP5 references, publishes the generated ACAs, and rebuilds the shared index.
To choose explicitly:

```bash
python campaign.py build --no-tar   # ACAs, publication, and index only
python campaign.py build --tar      # Also create/check TARs and register replicas
```

Preview either choice by adding --dry-run. These are examples: a real build
replaces dated ACAs with the same names. Review the spec and dry run first.

## Artifact model and execution order

A .bp5 dataset contains the scientific data. A .aca is metadata pointing to
those datasets and their storage replicas; it does not embed the payload.
The .acx indexes the published ACAs for discovery and downstream analysis.

For each non-empty INPUT_DIRS entry, the workflow creates one ACA named
<ARCHIVE_PREFIX>-<directory-name>.aca. With --tar, it also creates
<TAR_PREFIX>-<directory-name>.tar from exactly that ACA's BP5 dataset list,
writes a SHA-256 checksum, creates a TAR index, and registers the TAR replica.
TAR members remain relative to RHINO_DATA_ROOT.

A build runs these stages in order and stops at the first failure:

1. Validate configuration, executables, input paths, and unique archive names.
2. Create dated ACAs. With --tar, create/check TARs and register their replicas.
3. Publish only the ACAs generated in this build using rsync --checksum, then
   verify the copied files with SHA-256.
4. Build an index of all published <ARCHIVE_PREFIX>-*.aca files, including any
   previously published dates and model-training ACA. Validate the new index
   before replacing CAMPAIGN_INDEX.

The first dataset in each dated ACA uses hpc_campaign's --truncate option.
Rebuilding an ACA replaces its prior metadata, including prior TAR registrations.
A later build with --no-tar leaves existing TAR files alone but does not register
them in the rebuilt ACA. Other published ACA files are retained.

A whole-build dry run carries planned ACA paths between stages, so it works
before the working store, published store, or index exists. It validates existing
inputs and tool availability and prints commands without creating artifacts.
It does not prove that the destination is writable or that a real command will succeed.

## Requirements

- Python 3.10 or newer.
- hpc_campaign on PATH with manager, taridx (for --tar), and index support.
  Use the source revision documented in the repository environment instructions;
  the version number alone does not establish index support.
- An ADIOS2 build with Campaign support, as documented for the IFE environment.
- rsync for build/publish; tar only when --tar is enabled.
- BP5 datasets in the configured input directories.
- sqlite3 CLI for running the supplied SQL queries (Python's SQLite module is
  used to validate generated indexes).

## Configuration

All commands read campaign_spec.json beside campaign.py by default. Override it
with --spec /path/to/campaign_spec.json after the subcommand. Edit the checked-in
NERSC paths to suit your own account, facility, or computer.

| Setting | Purpose |
| --- | --- |
| RHINO_DATA_ROOT | Existing root for BP5 input paths |
| INPUT_DIRS | Non-empty list of relative date directories under RHINO_DATA_ROOT |
| CAMPAIGN_STORE | Working directory for generated ACAs; created when needed |
| PUBLISH_CAMPAIGN_STORE | Separate publication directory for ACAs and the authoritative index |
| ARCHIVE_PREFIX | Dated ACA prefix, currently rhino |
| CAMPAIGN_INDEX | Index path, currently rhino.acx; relative paths resolve under PUBLISH_CAMPAIGN_STORE |
| TAR_OUTPUT_DIR | Only with --tar: absolute output directory or path relative to RHINO_DATA_ROOT |
| TAR_PREFIX | Only with --tar: daily TAR filename prefix |
| TAR_STORAGE_SYSTEM | Only with --tar: storage type (Kronos, HPSS, fs, https, or S3) |
| TAR_STORAGE_HOST | Only with --tar: stable host/site label recorded for the replica |
| MODEL_CAMPAIGN_ARCHIVE | For model: separate model provenance ACA filename |
| MODEL_PROVENANCE_ROOT | For model: root containing provenance JSON files |
| MODEL_RUN_RECORD_DIR | For model: directory of completed MLflow run records |

Only top-level *.bp5 entries are discovered; discovery is not recursive.
Input directories must stay under RHINO_DATA_ROOT, must not repeat, and must have
unique final directory names. TAR_OUTPUT_DIR must not be inside an input directory.
TAR settings are not required or validated when TAR creation is disabled.
Use absolute paths for portability; working/publication/model paths otherwise
resolve from the shell's current working directory.

The example spec uses a private ACA store at
/global/homes/b/bhowmic/campaign-store/IFE and a shared publication store at
/global/cfs/cdirs/m3239/2026_FES-AmSC/campaigns/IFE. When enabled, TAR products go
under /global/cfs/cdirs/m3239/2026_FES-AmSC/data/rhino by default. Publication
copies ACA metadata only; it does not transfer BP5 payloads or TAR files.

## Individual stages and TAR reuse

You can still run one stage for inspection or recovery through the same entry point:

```bash
python campaign.py archive --spec campaign_spec.json --dry-run
python campaign.py archive --spec campaign_spec.json --tar
python campaign.py publish --spec campaign_spec.json --dry-run
python campaign.py publish --spec campaign_spec.json
python campaign.py index --spec campaign_spec.json
```

Standalone publish selects all existing <ARCHIVE_PREFIX>-*.aca files in the working
store, including the model ACA. Standalone index selects all matching published
ACAs. Unlike a whole-build dry run, individual publish/index dry runs need their
existing source ACAs to discover what to process.

With --tar, an existing TAR is reused only after checksum verification and a
check that its members match the associated ACA dataset list. Missing or stale
TAR indexes are regenerated. To replace an existing TAR and its sidecars:

```bash
python campaign.py build --tar --rebuild-tars
```

--rebuild-tars requires --tar. Large daily TARs can be expensive to rebuild.
HPC Campaign records a replica location; it does not upload the TAR.

## Using the workflow at the RHINO facility

The same organization can manage new data where it is generated. At the
facility, scientists should configure:

- `RHINO_DATA_ROOT` for the facility's RHINO output root.
- `INPUT_DIRS` for the completed date directories.
- `CAMPAIGN_STORE` for the facility's working ACA metadata store.
- `PUBLISH_CAMPAIGN_STORE` for a separate published ACA store.
- `TAR_OUTPUT_DIR` for durable facility archive storage.
- `TAR_STORAGE_HOST` with a short, stable facility host or site label.

Running `python campaign.py build --tar` there creates one ACA and one local TAR per date and
register the facility TAR as the first archival replica. The facility can keep
this TAR as its retained copy.

To maintain a second copy at NERSC, the operational handoff is:

1. Transfer the TAR, `.sha256`, and `.idx` files to the designated NERSC
   project-data directory using the facility's approved transfer mechanism,
   such as Globus.
2. Verify the transferred TAR against its SHA-256 checksum at NERSC.
3. Register the verified NERSC TAR location in the same ACA as an additional
   archival-storage replica.
4. Publish or copy the final updated ACA to the location from which the
   campaign index will be built.

One ACA can describe both physical copies; a second ACA is not required. The
facility and NERSC copies should use the same TAR filename and content so the
same TAR index describes both. A NERSC location must not be registered before
the upload and checksum verification succeed, because registration records a
location but does not prove that the file exists there.

The current script automates the single local/NERSC registration used during
development. Automating the facility-to-NERSC transfer and adding the second
replica are handoff extensions and are intentionally not performed by the
current NERSC run.

## Campaign index

The index is built in a unique temporary directory beside CAMPAIGN_INDEX.
The workflow passes the published store explicitly to hpc_campaign and selects
archive filenames with wildcard matching. After index creation and listing
succeed, it checks SQLite integrity and the indexed archive count, then replaces
the authoritative index. An index-stage failure preserves the previous ACX.
Earlier successful stages remain in place; the build is not a transaction across
ACAs, publication, and indexing. Rebuild the index after republishing ACA metadata.

## SQL queries

The `queries/` directory contains reusable SQL for campaign inspection,
metadata discovery, scientific analysis, feature extraction, and surrogate
model dataset generation. For an index at
`<PUBLISH_CAMPAIGN_STORE>/rhino.acx`, a query can be run with:

```bash
sqlite3 /global/cfs/cdirs/m3239/2026_FES-AmSC/campaigns/IFE/rhino.acx < queries/list_archives.sql
```

See `queries/README.md` for available queries and their expected outputs.


## Model-training campaign

The trained model itself remains in MLflow; it is not copied into an ACA. After
`uploadRunToMlflow.py` successfully logs the model (and, unless disabled,
creates a registry version), it writes one immutable JSON provenance record to
`ML/surrogate_training/artifacts/mlflow_registry/<mlflow-run-id>.json`.

Each record contains:

- the clickable MLflow run URL;
- the MLflow model URI, registered-model name, and version;
- evaluation metrics;
- the original training manifest, including dataset and feature hashes,
  train/validation/test sizes, hyperparameters, source Git state, runtime, and
  artifact checksums.

`campaign.py model` validates every completed record and rebuilds the
separate `rhino-model-training.aca`. Each ACA dataset is named
`mlflow-run-<run-id>` and points to its JSON provenance record. Rebuilding from
all records keeps the result deterministic and avoids duplicate ACA entries.

Preview the operation first:

```bash
python campaign.py model --dry-run
```

After at least one MLflow upload has produced a record, create the ACA:

```bash
python campaign.py model
```

Then run the normal publication sequence:

```bash
python campaign.py publish --dry-run
python campaign.py publish
python campaign.py index
```

The existing publication glob includes `rhino-model-training.aca`, so it is
copied to the shared NERSC project campaign store with the date-based data ACAs.
The index also includes it, allowing the data archives and model-training
provenance to be discovered through the same `rhino.acx` index while remaining
separate ACA files.

The related settings in `campaign_spec.json` are
`MODEL_CAMPAIGN_ARCHIVE`, `MODEL_PROVENANCE_ROOT`, and
`MODEL_RUN_RECORD_DIR`.

## Interactive campaign checks

Open [tests/campaign_validation.ipynb](tests/campaign_validation.ipynb) in JupyterLab
and select a Python kernel from the IFE environment. Run the notebook cells in
order. The first cell finds campaign_spec.json; set SPEC_FILE explicitly if you
open the notebook from elsewhere. Review ARCHIVE_NAME, ACA_VARIABLE, STEP, and
the slice settings to inspect a specific run or quantity.

The notebook demonstrates:

- bpls metadata/attribute listings and small data dumps through an ACA;
- bounded Python reads and exact slice comparisons with source BP5 data;
- read-only SQL queries against the published ACX and archive/dataset counts;
- scientific query examples with the selected archive supplied as a parameter;
- working/published ACA checksum comparison and optional TAR verification.

It opens campaign data and SQLite files read-only and never creates or publishes
archives. TAR verification is disabled by default; enable VERIFY_TAR only when
TAR products exist and you intend to read the entire TAR for checksum validation.
Missing optional sources/checks are reported as SKIP; empty scientific queries
are reported as EMPTY. Neither is a PASS.

If the IFE kernel is not listed, run this once from the activated IFE environment,
then refresh JupyterLab's kernel list:

~~~bash
python -m ipykernel install --user --name IFE --display-name "Python (IFE)"
~~~

These are user-facing checks on existing campaign products. They do not
exhaustively verify every array or storage replica.
