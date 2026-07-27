"""Clean the raw DrugBank DDI export.

Reads  data/raw/DDI_data.csv        drug-drug interaction rows with columns
                                    drug1_id, drug2_id, drug1_name, drug2_name,
                                    interaction_type

Writes data/processed/interactions.csv     cleaned edge list, one row per edge
       data/processed/drugs.csv            unique drug nodes with degree
       data/processed/preprocess_report.json  row counts at every stage

The raw file is never modified. Rows with missing values are dropped, never
imputed -- a half-known interaction is not a usable training edge.

Run from the backend/ directory:
    python scripts/preprocess.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND_DIR / "data" / "raw"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

DDI_CSV = RAW_DIR / "DDI_data.csv"

REQUIRED_COLUMNS = [
    "drug1_id",
    "drug2_id",
    "drug1_name",
    "drug2_name",
    "interaction_type",
]

# DrugBank accession numbers are DB followed by five digits, e.g. DB00006.
DRUGBANK_ID_PATTERN = re.compile(r"^DB\d{5}$")


def load_raw_interactions() -> pd.DataFrame:
    """Read the raw CSV and confirm it has the schema we expect."""
    df = pd.read_csv(DDI_CSV, dtype=str)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{DDI_CSV.name} is missing columns: {missing}")
    return df[REQUIRED_COLUMNS]


def clean_interactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Normalize and drop unusable rows.

    Returns the cleaned frame plus a stage-by-stage record of how many rows
    each filter removed.
    """
    stages: dict[str, int] = {"raw_rows": len(df)}

    # Whitespace first: every later check (emptiness, duplicates) compares
    # strings, so they all need the same canonical form.
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].str.strip()
    df["drug1_id"] = df["drug1_id"].str.upper()
    df["drug2_id"] = df["drug2_id"].str.upper()

    # Treat empty strings as missing so they are dropped rather than becoming
    # a node with a blank name.
    df = df.replace("", pd.NA)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    stages["after_dropping_missing"] = len(df)

    valid_ids = df["drug1_id"].str.match(DRUGBANK_ID_PATTERN) & df["drug2_id"].str.match(
        DRUGBANK_ID_PATTERN
    )
    df = df[valid_ids]
    stages["after_dropping_malformed_ids"] = len(df)

    # A drug interacting with itself is not an edge in the knowledge graph.
    df = df[df["drug1_id"] != df["drug2_id"]]
    stages["after_dropping_self_loops"] = len(df)

    df = df.drop_duplicates(subset=REQUIRED_COLUMNS)
    stages["after_dropping_exact_duplicates"] = len(df)

    # Interactions are bidirectional, so (A, B) and (B, A) carrying the same
    # type are one edge. Sorting the ids gives each pair a single identity to
    # deduplicate on; the original drug1/drug2 order is preserved in the output
    # because Neo4j still stores the edge directed.
    pair = pd.DataFrame(
        {
            "pair_low": df[["drug1_id", "drug2_id"]].min(axis=1),
            "pair_high": df[["drug1_id", "drug2_id"]].max(axis=1),
        },
        index=df.index,
    )
    df = df[~pd.concat([pair, df["interaction_type"]], axis=1).duplicated()]
    stages["after_dropping_reversed_duplicates"] = len(df)

    stages["final_rows"] = len(df)
    return df.reset_index(drop=True), stages


def build_drug_nodes(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the edge list into unique drug nodes with their degree."""
    endpoints = pd.concat(
        [
            df[["drug1_id", "drug1_name"]].rename(
                columns={"drug1_id": "drug_id", "drug1_name": "drug_name"}
            ),
            df[["drug2_id", "drug2_name"]].rename(
                columns={"drug2_id": "drug_id", "drug2_name": "drug_name"}
            ),
        ],
        ignore_index=True,
    )

    degree = endpoints.groupby("drug_id").size().rename("degree")

    # One accession must resolve to one name, otherwise the graph would end up
    # with the same drug under two labels.
    names = endpoints.drop_duplicates(subset=["drug_id", "drug_name"])
    conflicts = names.loc[names["drug_id"].duplicated(keep=False)]
    if not conflicts.empty:
        raise ValueError(
            "Drug ids mapping to multiple names: "
            f"{conflicts.sort_values('drug_id').head(10).to_dict('records')}"
        )

    nodes = names.set_index("drug_id").join(degree)
    return nodes.reset_index().sort_values("drug_id", ignore_index=True)


def build_report(stages: dict, df: pd.DataFrame, nodes: pd.DataFrame) -> dict:
    """Summarize the run so the numbers can be quoted without rerunning it."""
    dropped = stages["raw_rows"] - stages["final_rows"]
    type_counts = df["interaction_type"].value_counts().rename_axis("interaction_type")
    return {
        "source_file": DDI_CSV.name,
        "stages": stages,
        "rows_dropped": dropped,
        "rows_dropped_pct": round(100 * dropped / stages["raw_rows"], 4),
        "drugs": len(nodes),
        "interactions": len(df),
        "interaction_types": int(df["interaction_type"].nunique()),
        "degree": {
            "min": int(nodes["degree"].min()),
            "median": float(nodes["degree"].median()),
            "mean": round(float(nodes["degree"].mean()), 2),
            "max": int(nodes["degree"].max()),
        },
        "graph_density": round(
            2 * len(df) / (len(nodes) * (len(nodes) - 1)),
            6,
        ),
        "edges_per_type": [
            {"interaction_type": t, "edges": int(n)} for t, n in type_counts.items()
        ],
    }


def main() -> int:
    if not DDI_CSV.exists():
        print(f"error: missing input {DDI_CSV}", file=sys.stderr)
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw_interactions()
    interactions, stages = clean_interactions(raw)
    drugs = build_drug_nodes(interactions)
    report = build_report(stages, interactions, drugs)

    interactions.to_csv(PROCESSED_DIR / "interactions.csv", index=False)
    drugs.to_csv(PROCESSED_DIR / "drugs.csv", index=False)
    (PROCESSED_DIR / "preprocess_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(f"raw rows              {stages['raw_rows']:>8,}")
    for stage, count in list(stages.items())[1:-1]:
        print(f"  {stage:<38}{count:>8,}")
    print(f"clean interactions    {report['interactions']:>8,}")
    print(f"drugs                 {report['drugs']:>8,}")
    print(f"interaction types     {report['interaction_types']:>8,}")
    print(f"dropped               {report['rows_dropped']:>8,} ({report['rows_dropped_pct']}%)")
    print(f"\nwrote 3 files to {PROCESSED_DIR.relative_to(BACKEND_DIR)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
