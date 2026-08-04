from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
DRUGS_CSV = PROCESSED_DIR / "drugs.csv"
SMILES_CSV = PROCESSED_DIR / "drug_smiles.csv"

PUBCHEM_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/property/SMILES/JSON"
)
HEADERS = {"User": "DRIFT/0.1 (drug-interaction)"}

REQUEST_INTERVAL = 0.22  
MAX_RETRIES = 3
FLUSH_EVERY = 100
OUTPUT_COLUMNS = ["drug_id", "drug_name", "cid", "smiles", "status"]


def fetch_one(name: str) -> tuple[str | None, str, str]:
    
    url = PUBCHEM_URL.format(name=quote(name, safe=""))
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
        except requests.RequestException:
            time.sleep(0.5 * (attempt + 1))
            continue

        if resp.status_code == 200:
            props = resp.json().get("PropertyTable", {}).get("Properties", [])
            if props and props[0].get("SMILES"):
                return str(props[0].get("CID", "")), props[0]["SMILES"], "ok"
            return None, "", "not_found"
        if resp.status_code == 404:
            return None, "", "not_found"
        
        time.sleep(0.5 * (attempt + 1))

    return None, "", "error"


def load_cache() -> dict[str, dict]:
    
    if not SMILES_CSV.exists():
        return {}
    cached = pd.read_csv(SMILES_CSV, dtype=str).fillna("")
    return {row["drug_id"]: row.to_dict() for _, row in cached.iterrows()}


def save_cache(results: dict[str, dict]) -> None:
    rows = sorted(results.values(), key=lambda r: r["drug_id"])
    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(SMILES_CSV, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Fetch at most N drugs")
    args = parser.parse_args()

    if not DRUGS_CSV.exists():
        print(f"error: missing {DRUGS_CSV} -- run preprocess.py first", file=sys.stderr)
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    drugs = pd.read_csv(DRUGS_CSV, dtype=str)
    results = load_cache()

    # Only fetch drugs we have not already resolved successfully.
    todo = [
        r for _, r in drugs.iterrows()
        if results.get(r["drug_id"], {}).get("status") != "ok"
    ]
    if args.limit is not None:
        todo = todo[: args.limit]

    print(f"drugs total {len(drugs):,} | cached ok {sum(v['status']=='ok' for v in results.values()):,} | to fetch {len(todo):,}")

    counts = {"ok": 0, "not_found": 0, "error": 0}
    for i, drug in enumerate(todo, start=1):
        cid, smiles, status = fetch_one(drug["drug_name"])
        results[drug["drug_id"]] = {
            "drug_id": drug["drug_id"],
            "drug_name": drug["drug_name"],
            "cid": cid or "",
            "smiles": smiles,
            "status": status,
        }
        counts[status] += 1
        if i % FLUSH_EVERY == 0:
            save_cache(results)
            print(f"  {i:>5,}/{len(todo):,}  ok={counts['ok']} not_found={counts['not_found']} error={counts['error']}")
        time.sleep(REQUEST_INTERVAL)

    save_cache(results)
    resolved = sum(v["status"] == "ok" for v in results.values())
    print(f"\nthis run: ok={counts['ok']} not_found={counts['not_found']} error={counts['error']}")
    print(f"resolved {resolved:,}/{len(drugs):,} drugs -> {SMILES_CSV.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
