from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
CHECKPOINT_DIR = BACKEND_DIR / "ml" / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "graphsage.pt"
DRUGS_CSV = PROCESSED_DIR / "drugs.csv"
INTERACTIONS_CSV = PROCESSED_DIR / "interactions.csv"
VALIDATION_JSON = PROCESSED_DIR / "literature_validation.json"

CONFIDENCE_THRESHOLD = 0.8  
MAX_ARTICLES = 15  
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
HEADERS = {"User-Agent": "DRIFT-portfolio-project/0.1 (drug-interaction research)"}
REQUEST_INTERVAL = 0.4  # ~2.5 req/s, under NCBI's 3/s unauthenticated limit

# Interpretable evidence cues. Negation phrases are interaction-specific so an
# unrelated "no effect on blood pressure" does not flip an article to conflicting.
INTERACTION_TERMS = [
    "interaction",
    "co-administration",
    "coadministration",
    "concomitant",
    "concurrent use",
    "potentiat",
    "contraindicated",
    "increased risk",
    "increased plasma",
    "increased serum",
    "decreased plasma",
    "decreased serum",
    "increased exposure",
    "reduced clearance",
    "inhibits the metabolism",
    "pharmacokinetic interaction",
    "drug-drug interaction",
    "when combined",
    "in combination with",
]
NEGATION_TERMS = [
    "no interaction",
    "no significant interaction",
    "no clinically significant interaction",
    "no drug-drug interaction",
    "no drug interaction",
    "no evidence of interaction",
    "lack of interaction",
    "did not interact",
    "no significant pharmacokinetic",
    "no clinically relevant",
]

sys.path.insert(0, str(BACKEND_DIR))
from ml.gnn_data import full_graph_edge_index, load_graph_data  
from ml.model import GraphSAGELinkPredictor  


def resolve_drug(query: str, drugs: pd.DataFrame) -> tuple[str, str] | None:
    """Match a query to (drug_id, drug_name) by DrugBank id or exact name."""
    q = query.strip()
    by_id = drugs[drugs["drug_id"].str.upper() == q.upper()]
    if not by_id.empty:
        row = by_id.iloc[0]
        return row["drug_id"], row["drug_name"]
    by_name = drugs[drugs["drug_name"].str.lower() == q.lower()]
    if not by_name.empty:
        row = by_name.iloc[0]
        return row["drug_id"], row["drug_name"]
    return None


def gnn_confidence(id1: str, id2: str, data, model) -> float:
    """Model's predicted interaction probability for the drug pair."""
    z = model.encode(data.x, full_graph_edge_index(data.index_of))
    pair = torch.tensor([[data.index_of[id1]], [data.index_of[id2]]], dtype=torch.long)
    return torch.sigmoid(model.decode(z, pair)).item()


def _eutils_get(endpoint: str, params: dict) -> requests.Response:
    # limit requests to ~2.5/s to stay under NCBI's 3/s unauthenticated limit
    time.sleep(REQUEST_INTERVAL)
    return requests.get(
        f"{EUTILS}/{endpoint}", params={**params, "tool": "DRIFT"}, headers=HEADERS, timeout=30
    )


def pubmed_search(name1: str, name2: str) -> tuple[int, list[str]]:
    """Return (total co-mentioning article count, top PMIDs)."""
    term = f'"{name1}" AND "{name2}"'
    resp = _eutils_get(
        "esearch.fcgi",
        {"db": "pubmed", "term": term, "retmax": MAX_ARTICLES, "retmode": "json", "sort": "relevance"},
    )
    result = resp.json().get("esearchresult", {})
    return int(result.get("count", 0)), result.get("idlist", [])


def pubmed_fetch(pmids: list[str]) -> list[dict]:
    """Fetch title + abstract text for each PMID."""
    if not pmids:
        return []
    resp = _eutils_get(
        "efetch.fcgi",
        {"db": "pubmed", "id": ",".join(pmids), "rettype": "abstract", "retmode": "xml"},
    )
    root = ET.fromstring(resp.text)
    articles = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID", default="")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        abstract = " ".join(
            "".join(node.itertext()) for node in art.findall(".//Abstract/AbstractText")
        )
        articles.append({"pmid": pmid, "title": title, "abstract": abstract})
    return articles


def classify(articles: list[dict], name1: str, name2: str, total_count: int) -> dict:
    """Classify the pair's literature evidence as supported / conflicting / absent."""
    d1, d2 = name1.lower(), name2.lower()
    evidence, positive, negative, comention = [], 0, 0, 0

    for art in articles:
        text = f"{art['title']} {art['abstract']}".lower()
        if d1 not in text or d2 not in text:
            continue  # not a genuine co-mention
        has_neg = any(term in text for term in NEGATION_TERMS)
        has_pos = any(term in text for term in INTERACTION_TERMS)
        if has_neg:
            label, negative = "conflicting", negative + 1
        elif has_pos:
            label, positive = "supported", positive + 1
        else:
            label, comention = "co_mention_only", comention + 1
        evidence.append({"pmid": art["pmid"], "title": art["title"], "label": label})

    if negative > 0:
        classification = "conflicting"
    elif positive > 0:
        classification = "supported"
    else:
        classification = "absent"

    return {
        "classification": classification,
        "articleCount": total_count,
        "examined": len(articles),
        "supportingArticles": positive,
        "conflictingArticles": negative,
        "coMentionOnly": comention,
        "evidence": evidence,
    }


def _save(record: dict, id1: str, id2: str) -> None:
    store = json.loads(VALIDATION_JSON.read_text()) if VALIDATION_JSON.exists() else {}
    lo, hi = sorted([id1, id2])
    store[f"{lo}__{hi}"] = record
    VALIDATION_JSON.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug1", required=True, help="DrugBank id or exact name")
    parser.add_argument("--drug2", required=True, help="DrugBank id or exact name")
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument("--force", action="store_true", help="Validate even below threshold")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print(f"error: no checkpoint at {MODEL_PATH} -- run train.py first", file=sys.stderr)
        return 1

    drugs = pd.read_csv(DRUGS_CSV, dtype=str)
    r1, r2 = resolve_drug(args.drug1, drugs), resolve_drug(args.drug2, drugs)
    for query, resolved in ((args.drug1, r1), (args.drug2, r2)):
        if resolved is None:
            print(f"error: '{query}' is not a drug in the dataset", file=sys.stderr)
            return 1
    (id1, name1), (id2, name2) = r1, r2
    if id1 == id2:
        print("error: the two drugs must be different", file=sys.stderr)
        return 1

    checkpoint = torch.load(MODEL_PATH, weights_only=True)
    data = load_graph_data()
    model = GraphSAGELinkPredictor(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with torch.no_grad():
        confidence = gnn_confidence(id1, id2, data, model)

    inter = pd.read_csv(INTERACTIONS_CSV, usecols=["drug1_id", "drug2_id"], dtype=str)
    known_pairs = set(zip(inter[["drug1_id", "drug2_id"]].min(axis=1), inter[["drug1_id", "drug2_id"]].max(axis=1)))
    is_known = tuple(sorted([id1, id2])) in known_pairs

    print(f"{name1} + {name2}")
    print(f"  GNN confidence   {confidence:.4f}  (threshold {args.threshold})")
    print(f"  known in dataset {'yes (not novel)' if is_known else 'no (novel candidate)'}")

    if confidence < args.threshold and not args.force:
        print("  below threshold -- skipping PubMed lookup (use --force to override)")
        return 0

    total, pmids = pubmed_search(name1, name2)
    articles = pubmed_fetch(pmids)
    result = classify(articles, name1, name2, total)

    record = {
        "drug1Id": id1,
        "drug1Name": name1,
        "drug2Id": id2,
        "drug2Name": name2,
        "gnnConfidence": round(confidence, 4),
        "threshold": args.threshold,
        "isKnownInteraction": is_known,
        **result,
    }
    _save(record, id1, id2)

    print(f"  PubMed articles  {total:,} co-mentioning (examined top {result['examined']})")
    print(f"  classification   {result['classification'].upper()}"
          f"  (support {result['supportingArticles']}, conflict {result['conflictingArticles']}, co-mention {result['coMentionOnly']})")
    for e in result["evidence"][:5]:
        print(f"    [{e['label']}] PMID {e['pmid']}: {e['title'][:80]}")
    print(f"\nsaved -> {VALIDATION_JSON.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
