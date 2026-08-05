from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import average_precision_score, roc_auc_score

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
CHECKPOINT_DIR = BACKEND_DIR / "ml" / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "graphsage.pt"
BASELINE_JSON = PROCESSED_DIR / "baseline_metrics.json"
METRICS_JSON = PROCESSED_DIR / "gnn_metrics.json"

sys.path.insert(0, str(BACKEND_DIR))
from ml.gnn_data import load_graph_data  
from ml.model import GraphSAGELinkPredictor  


def load_model(config: dict) -> GraphSAGELinkPredictor:
    model = GraphSAGELinkPredictor(**config)
    checkpoint = torch.load(MODEL_PATH, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def score(model, x, edge_index, pairs) -> torch.Tensor:
    return torch.sigmoid(model(x, edge_index, pairs))


def main() -> int:
    if not MODEL_PATH.exists():
        print(f"error: no checkpoint at {MODEL_PATH} -- run train.py first", file=sys.stderr)
        return 1

    checkpoint = torch.load(MODEL_PATH, weights_only=True)
    data = load_graph_data()
    model = load_model(checkpoint["config"])

    test_scores = score(model, data.x, data.train_edge_index, data.pairs["test"]).numpy()
    test_labels = data.labels["test"].numpy()
    test_auroc = roc_auc_score(test_labels, test_scores)
    test_ap = average_precision_score(test_labels, test_scores)

    baseline = json.loads(BASELINE_JSON.read_text()) if BASELINE_JSON.exists() else {}
    baseline_auroc = baseline.get("test_auroc")
    delta = round(test_auroc - baseline_auroc, 4) if baseline_auroc is not None else None

    metrics = {
        "model": "graphsage",
        "test_auroc": round(float(test_auroc), 4),
        "test_ap": round(float(test_ap), 4),
        "baseline_test_auroc": baseline_auroc,
        "auroc_improvement": delta,
        "best_epoch": checkpoint.get("best_epoch"),
        "config": checkpoint["config"],
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"GraphSAGE  test AUROC {test_auroc:.4f}  AP {test_ap:.4f}")
    if baseline_auroc is not None:
        print(f"XGBoost    test AUROC {baseline_auroc:.4f}")
        print(f"delta      {delta:+.4f} AUROC ({'GNN better' if delta > 0 else 'baseline better'})")
    print(f"\nsaved metrics -> {METRICS_JSON.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
