"""Load the processed DrugBank data into the Neo4j knowledge graph.
Builds (:Drug {id, name, degree}) nodes and
       (:Drug)-[:INTERACTS_WITH {type}]->(:Drug) relationships.

Every statement uses MERGE, so the loader is idempotent: running it a second
time leaves the graph unchanged rather than duplicating anything.

Run from the backend/ directory (Neo4j must be up -- `docker-compose up -d neo4j`):
    python scripts/load_graph.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

DRUGS_CSV = PROCESSED_DIR / "drugs.csv"
INTERACTIONS_CSV = PROCESSED_DIR / "interactions.csv"
REPORT_JSON = PROCESSED_DIR / "preprocess_report.json"

# The loader is the one script outside app/ that needs the driver, so make the
# backend package importable and reach it through the single sanctioned module.
sys.path.insert(0, str(BACKEND_DIR))
from app.db.neo4j import close_driver, run_read, run_write, run_write_batch

CONSTRAINT_CYPHER = (
    "CREATE CONSTRAINT drug_id_unique IF NOT EXISTS "
    "FOR (d:Drug) REQUIRE d.id IS UNIQUE"
)

LOAD_DRUGS_CYPHER = """
UNWIND $rows AS row
MERGE (d:Drug {id: row.drug_id})
SET d.name = row.drug_name,
    d.degree = toInteger(row.degree)
"""

LOAD_INTERACTIONS_CYPHER = """
UNWIND $rows AS row
MATCH (a:Drug {id: row.drug1_id})
MATCH (b:Drug {id: row.drug2_id})
MERGE (a)-[:INTERACTS_WITH {type: row.interaction_type}]->(b)
"""


def load_expected_counts() -> tuple[int, int]:
    """Pull the drug and interaction totals the preprocessing step recorded."""
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    return report["drugs"], report["interactions"]


def main() -> int:
    for path in (DRUGS_CSV, INTERACTIONS_CSV, REPORT_JSON):
        if not path.exists():
            print(f"error: missing input {path} -- run preprocess.py first", file=sys.stderr)
            return 1

    expected_drugs, expected_interactions = load_expected_counts()

    drugs = pd.read_csv(DRUGS_CSV, dtype={"drug_id": str, "drug_name": str, "degree": int})
    interactions = pd.read_csv(INTERACTIONS_CSV, dtype=str)

    try:
        run_write(CONSTRAINT_CYPHER)
        print("constraint            drug_id unique  ok")

        loaded = run_write_batch(LOAD_DRUGS_CYPHER, drugs.to_dict("records"))
        print(f"drugs merged          {loaded:>8,}")

        loaded = run_write_batch(LOAD_INTERACTIONS_CYPHER, interactions.to_dict("records"))
        print(f"interactions merged   {loaded:>8,}")

        node_count = run_read("MATCH (d:Drug) RETURN count(d) AS n")[0]["n"]
        rel_count = run_read("MATCH ()-[r:INTERACTS_WITH]->() RETURN count(r) AS n")[0]["n"]
    finally:
        close_driver()

    print(f"\ndrugs in graph        {node_count:>8,}  (expected {expected_drugs:,})")
    print(f"interactions in graph {rel_count:>8,}  (expected {expected_interactions:,})")

    if node_count != expected_drugs or rel_count != expected_interactions:
        print("\nerror: loaded counts do not match the processed data", file=sys.stderr)
        return 1

    print("\ngraph loaded and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
