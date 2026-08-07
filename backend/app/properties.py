from __future__ import annotations

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
FEATURES_CSV = PROCESSED_DIR / "drug_features.csv"
SMILES_CSV = PROCESSED_DIR / "drug_smiles.csv"

FLOAT_DESCRIPTORS = ["molecular_weight", "logp", "tpsa"]
INT_DESCRIPTORS = ["hbd", "hba", "rotatable_bonds"]
ALERT_PREFIX = "alert_"

_properties: dict[str, dict] | None = None


def _humanize_alert(column: str) -> str:
    """alert_carboxylic_acid -> 'Carboxylic acid'."""
    return column[len(ALERT_PREFIX):].replace("_", " ").capitalize()


def _load() -> dict[str, dict]:
    features = pd.read_csv(FEATURES_CSV)
    smiles = (
        pd.read_csv(SMILES_CSV, dtype=str).fillna("").set_index("drug_id")
        if SMILES_CSV.exists()
        else None
    )
    alert_columns = [c for c in features.columns if c.startswith(ALERT_PREFIX)]

    table: dict[str, dict] = {}
    for _, row in features.iterrows():
        drug_id = row["drug_id"]
        has_features = int(row.get("has_features", 1)) == 1
        alerts = [_humanize_alert(c) for c in alert_columns if has_features and row[c] == 1]
        record = {
            "name": row["drug_name"],
            "smiles": None,
            "cid": None,
            "structural_alerts": alerts,
        }
        for col in FLOAT_DESCRIPTORS:
            record[col] = round(float(row[col]), 3) if has_features and pd.notna(row[col]) else None
        for col in INT_DESCRIPTORS:
            record[col] = int(row[col]) if has_features and pd.notna(row[col]) else None
        if smiles is not None and drug_id in smiles.index:
            record["smiles"] = smiles.loc[drug_id, "smiles"] or None
            record["cid"] = smiles.loc[drug_id, "cid"] or None
        table[drug_id] = record
    return table


def get_properties(drug_id: str) -> dict | None:
    """Return the molecular property record for a drug id, or None if unknown."""
    global _properties
    if _properties is None:
        _properties = _load()
    return _properties.get(drug_id.upper())
