"""Execute a feature-table build using the JSON workflow settings."""
from pathlib import Path
import sqlite3
from .spec_loader import load_feature_spec, load_workflow
from .campaign_reader import build_feature_table, read_sql_file, IDENTITY_COLUMNS
from .dataset_provenance import persist_explicit_dataset, persist_versioned_dataset, sha256_file


def build(spec_path: str | Path, *, dry_run: bool = False):
    spec_path = Path(spec_path).expanduser().resolve()
    specification = load_feature_spec(spec_path)
    settings = load_workflow(specification, spec_path)
    acx = settings["campaign_index"]
    store = settings["campaign_store"]
    query_dir = settings["query_dir"]
    pattern = settings["archive_pattern"]
    if not acx.is_file():
        raise FileNotFoundError(f"Campaign index does not exist: {acx}")
    if not store.is_dir():
        raise FileNotFoundError(f"Campaign store does not exist: {store}")
    if not query_dir.is_dir():
        raise FileNotFoundError(f"Query directory does not exist: {query_dir}")
    print(f"Specification: {spec_path}")
    print(f"Campaign index: {acx}")
    print(f"Campaign store: {store}")
    print(f"Archive pattern: {pattern}")
    print(f"Output: {settings['output_mode']} — {settings['output_path']}")
    # Validate SQL syntax and required result columns before any array reads/writes.
    with sqlite3.connect(acx.as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        for feature in specification["features"]:
            if feature["source"] == "campaign_sql":
                query = read_sql_file(query_dir, feature["query"])
                cursor = connection.execute("SELECT * FROM (\n" + query.strip().rstrip(";") + "\n) LIMIT 0", {"archive_name": pattern})
                columns = {item[0] for item in cursor.description}
                missing = set(IDENTITY_COLUMNS + [feature["column"]]) - columns
                if missing:
                    raise ValueError(f"Query {feature['query']!r} is missing result columns: {', '.join(sorted(missing))}")
            print(f"  {feature['role']}: {feature['key']} <- {feature['source']}")
    if dry_run:
        print("Dry run complete: configuration and SQL validated; no arrays read or outputs written.")
        return None

    frame = build_feature_table(
        acx_path=acx, query_dir=query_dir, campaign_store=store,
        archive_name=pattern, feature_specs=specification["features"],
    )
    if frame.empty:
        raise ValueError(f"No campaign runs matched archive pattern {pattern!r}")
    missing = frame.isna().sum()
    missing = missing[missing > 0]
    print(frame.head().to_string(index=False))
    print(f"\nRows: {len(frame)}, columns: {len(frame.columns)}")
    if missing.empty:
        print("Missing values: none")
    else:
        print("Missing values:\n" + missing.to_string())
        if settings["missing_values"] == "error":
            raise ValueError("Missing feature values found; no dataset was written (workflow.missing_values='error')")
    sql_queries = sorted({feature["query"] for feature in specification["features"] if feature["source"] == "campaign_sql"})
    provenance = {
        "source": {
            "campaign_index": str(acx), "campaign_index_sha256": sha256_file(acx),
            "campaign_store": str(store), "archive_pattern": pattern,
            "archives": sorted(frame["archive"].dropna().astype(str).unique()),
        },
        "feature_spec": {
            "path": str(spec_path), "sha256": sha256_file(spec_path),
            "schema_version": specification["schema_version"],
            "inputs": [entry["key"] for entry in specification["inputs"]],
            "outputs": [entry["key"] for entry in specification["outputs"]],
        },
        "queries": [{"path": str((query_dir / query).resolve()), "sha256": sha256_file(query_dir / query)} for query in sql_queries],
        "generator": "RHINO/AI_ready_workflow/3_feature_extraction/build_features.py",
    }
    if settings["output_mode"] == "export":
        dataset, manifest, digest = persist_explicit_dataset(frame, settings["output_path"], provenance)
        reused = False
    else:
        dataset, manifest, digest, reused = persist_versioned_dataset(frame, settings["output_path"], provenance)
    print(f"\n{'Reused' if reused else 'Saved'} feature dataset: {dataset}")
    print(f"Dataset SHA-256: {digest}")
    print(f"Dataset manifest: {manifest}")
    return dataset, manifest
