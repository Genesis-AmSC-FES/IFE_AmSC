# RHINO Campaign Queries

This directory contains reusable SQL queries for RHINO campaign indexes.

The queries are designed to support:

- campaign inspection and validation
- metadata exploration
- scientific analysis
- feature extraction
- surrogate-model dataset generation

## Query Categories

Current queries include:

- archive and dataset inspection
- attribute discovery
- simulation date and time extraction
- Tritium inventory analysis
- steady-state analysis
- scenario filtering
- run selection

## Usage

Run queries directly against the RHINO campaign index. With the default
configuration, the index is `rhino.acx` inside `PUBLISH_CAMPAIGN_STORE`:

```bash
sqlite3 /path/to/published-store/IFE/rhino.acx < queries/list_archives.sql
```

Example:

```bash
sqlite3 /path/to/published-store/IFE/rhino.acx \
  < queries/steady_state_time_all_runs.sql
```


Use the campaign validation notebook in ../tests/campaign_validation.ipynb for interactive examples. It opens the published index read-only and binds archive_name to the selected ACA. Queries using :archive_name need that parameter; running them without a binding can return no rows.
