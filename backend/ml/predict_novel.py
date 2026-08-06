from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
CHECKPOINT_DIR = BACKEND_DIR / "ml" / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "graphsage.pt"
DRUGS_CSV = PROCESSED_DIR / "drugs.csv"
INTERACTIONS_CSV = PROCESSED_DIR / "interactions.csv"
PREDICTIONS_JSON = PROCESSED_DIR / "novel_predictions.json"

CONFIDENCE_THRESHOLD = 0.8  
TOP_K = 1000  
SCORE_BATCH = 200_000  

sys.path.insert(0, str(BACKEND_DIR))
from ml.gnn_data import full_graph_edge_index, load_graph_data  
from ml.model import GraphSAGELinkPredictor  


@torch.no_grad()
def main() -> int:
    if not MODEL_PATH.exists():
        print(f"error: no checkpoint at {MODEL_PATH} -- run train.py first", file=sys.stderr)
        return 1

    checkpoint = torch.load(MODEL_PATH, weights_only=True)
    data = load_graph_data()
    model = GraphSAGELinkPredictor(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # Embed every drug over the full known interaction graph.
    edge_index = full_graph_edge_index(data.index_of)
    z = model.encode(data.x, edge_index)

    n = z.size(0)
    # Candidate pairs: upper triangle (undirected, no self-pairs) minus knowns.
    candidate_mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    inter = pd.read_csv(INTERACTIONS_CSV, usecols=["drug1_id", "drug2_id"], dtype=str)
    known_i = inter["drug1_id"].map(data.index_of).to_numpy()
    known_j = inter["drug2_id"].map(data.index_of).to_numpy()
    lo = torch.tensor(known_i.clip(max=known_j), dtype=torch.long)
    hi = torch.tensor(known_j.clip(min=known_i), dtype=torch.long)
    candidate_mask[lo, hi] = False

    rows, cols = candidate_mask.nonzero(as_tuple=True)

    # Score candidate pairs through the MLP decoder in batches (the decoder is
    # not a plain dot product, so there is no single-matmul shortcut).
    scores = torch.empty(rows.size(0))
    for start in range(0, rows.size(0), SCORE_BATCH):
        end = start + SCORE_BATCH
        batch = torch.stack([rows[start:end], cols[start:end]])
        scores[start:end] = torch.sigmoid(model.decode(z, batch))

    keep = scores >= CONFIDENCE_THRESHOLD
    rows, cols, scores = rows[keep], cols[keep], scores[keep]
    above_count = int(keep.sum().item())

    order = torch.argsort(scores, descending=True)
    names = pd.read_csv(DRUGS_CSV, dtype=str).set_index("drug_id")["drug_name"].to_dict()

    predictions = []
    for idx in order[:TOP_K].tolist():
        i, j = rows[idx].item(), cols[idx].item()
        a, b = data.node_ids[i], data.node_ids[j]
        predictions.append(
            {
                "drug1Id": a,
                "drug1Name": names[a],
                "drug2Id": b,
                "drug2Name": names[b],
                "confidence": round(scores[idx].item(), 4),
            }
        )

    total_pairs = int(candidate_mask.sum().item())
    output = {
        "confidenceThreshold": CONFIDENCE_THRESHOLD,
        "candidatePairsScored": total_pairs,
        "aboveThreshold": above_count,
        "returned": len(predictions),
        "predictions": predictions,
    }
    PREDICTIONS_JSON.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print(f"candidate non-edges scored {total_pairs:,}")
    print(f"above {CONFIDENCE_THRESHOLD} confidence     {output['aboveThreshold']:,}")
    print(f"written to JSON (top {TOP_K}) {len(predictions):,}")
    if predictions:
        print("\ntop 5 novel candidates:")
        for p in predictions[:5]:
            print(f"  {p['confidence']:.4f}  {p['drug1Name']}  +  {p['drug2Name']}")
    print(f"\nsaved -> {PREDICTIONS_JSON.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
