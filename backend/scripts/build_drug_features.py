from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
SMILES_CSV = PROCESSED_DIR / "drug_smiles.csv"
FEATURES_CSV = PROCESSED_DIR / "drug_features.csv"

DESCRIPTOR_COLUMNS = [
    "molecular_weight",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
]

# SMARTS for each structural alert. Kept as module-level config so the exact
# substructure definitions are visible and reviewable.
ALERT_SMARTS = {
    "alert_aromatic_amine": "[NX3;!$(N=O);!$(N-[#6]=[O,S,N])]-c",
    "alert_imidazole": "c1cnc[nH]1",
    "alert_methylenedioxy": "[OX2]([#6])[CH2][OX2][#6]",
    "alert_pyridine": "c1ccncc1",
    "alert_quinoline": "c1ccc2ncccc2c1",
    "alert_coumarin": "O=c1ccc2ccccc2o1",
    "alert_indole": "c1ccc2c(c1)cc[nH]2",
    "alert_phenol": "[OX2H]-c",
    "alert_carboxylic_acid": "[CX3](=O)[OX2H1]",
    "alert_sulfonamide": "[SX4](=O)(=O)[NX3]",
}
FEATURE_COLUMNS = DESCRIPTOR_COLUMNS + list(ALERT_SMARTS)


def _compile_alerts() -> dict:
    patterns = {name: Chem.MolFromSmarts(smarts) for name, smarts in ALERT_SMARTS.items()}
    invalid = [name for name, pat in patterns.items() if pat is None]
    if invalid:
        raise ValueError(f"Invalid SMARTS for alerts: {invalid}")
    return patterns


def compute_features(smiles: str, alerts: dict) -> dict | None:
    
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    features = {
        "molecular_weight": round(Descriptors.MolWt(mol), 4),
        "logp": round(Descriptors.MolLogP(mol), 4),
        "tpsa": round(Descriptors.TPSA(mol), 4),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
    }
    for name, pattern in alerts.items():
        features[name] = int(mol.HasSubstructMatch(pattern))
    return features


def main() -> int:
    if not SMILES_CSV.exists():
        print(f"error: missing {SMILES_CSV} -- run fetch_smiles.py first", file=sys.stderr)
        return 1

    alerts = _compile_alerts()
    smiles_df = pd.read_csv(SMILES_CSV, dtype=str).fillna("")

    records = []
    parsed = 0
    for _, row in smiles_df.iterrows():
        features = compute_features(row["smiles"], alerts)
        record = {"drug_id": row["drug_id"], "drug_name": row["drug_name"]}
        if features is None:
            record.update({col: pd.NA for col in FEATURE_COLUMNS})
            record["has_features"] = 0
        else:
            record.update(features)
            record["has_features"] = 1
            parsed += 1
        records.append(record)

    out = pd.DataFrame(records, columns=["drug_id", "drug_name", *FEATURE_COLUMNS, "has_features"])
    out.to_csv(FEATURES_CSV, index=False)

    total = len(out)
    print(f"drugs                 {total:>6,}")
    print(f"with features         {parsed:>6,}  ({100 * parsed / total:.1f}%)")
    print(f"missing structure     {total - parsed:>6,}")
    print(f"features per drug      {len(FEATURE_COLUMNS)}  ({len(DESCRIPTOR_COLUMNS)} descriptors + {len(ALERT_SMARTS)} alerts)")
    print(f"\nwrote {FEATURES_CSV.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
