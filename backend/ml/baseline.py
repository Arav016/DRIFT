"""XGBoost non-graph baseline for drug-drug interaction link prediction.

This is the yardstick the GraphSAGE GNN is measured against: the AUROC delta
between this baseline and the GNN is a core project deliverable. The baseline
deliberately uses only simple pair features derived from the training graph --
no learned embeddings, no message passing -- so that any lift the GNN shows is
attributable to graph representation learning rather than to these features.

Edge features (6), computed on the training graph only (see dataset.py):
    degree_A, degree_B          endpoint degrees
    abs(degree_A - degree_B)    degree disparity
    degree_A * degree_B         preferential attachment
    common_neighbors            shared-neighbour count
    jaccard_coefficient         |N(A) ∩ N(B)| / |N(A) ∪ N(B)|

Outputs:
    data/processed/baseline_metrics.json   test AUROC / AP and run metadata
    ml/checkpoints/xgboost_baseline.json   trained model (gitignored)

Run from the backend/ directory (after preprocess.py):
    python ml/baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
CHECKPOINT_DIR = BACKEND_DIR / "ml" / "checkpoints"
METRICS_JSON = PROCESSED_DIR / "baseline_metrics.json"
MODEL_PATH = CHECKPOINT_DIR / "xgboost_baseline.json"

sys.path.insert(0, str(BACKEND_DIR))
from ml.dataset import RANDOM_SEED, load_splits, train_adjacency  # noqa: E402

FEATURE_NAMES = [
    "degree_a",
    "degree_b",
    "abs_degree_diff",
    "pref_attachment",
    "common_neighbors",
    "jaccard",
]

XGB_PARAMS = {
    "n_estimators": 400,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}


def build_features(edges: pd.DataFrame, adjacency: dict[str, set[str]]) -> np.ndarray:
    """Compute the 6 pair features for every row against the training graph."""
    empty: set[str] = set()
    rows = np.empty((len(edges), len(FEATURE_NAMES)), dtype=np.float64)
    for k, (a, b) in enumerate(zip(edges["drug1_id"], edges["drug2_id"])):
        na = adjacency.get(a, empty)
        nb = adjacency.get(b, empty)
        deg_a, deg_b = len(na), len(nb)
        shared = len(na & nb)
        union = len(na | nb)
        jaccard = shared / union if union else 0.0
        rows[k] = (deg_a, deg_b, abs(deg_a - deg_b), deg_a * deg_b, shared, jaccard)
    return rows


def _split_xy(edges: pd.DataFrame, features: np.ndarray, split: str):
    mask = (edges["split"] == split).to_numpy()
    return features[mask], edges.loc[mask, "label"].to_numpy()


def main() -> int:
    edges = load_splits()
    adjacency = train_adjacency(edges)
    features = build_features(edges, adjacency)

    X_train, y_train = _split_xy(edges, features, "train")
    X_val, y_val = _split_xy(edges, features, "val")
    X_test, y_test = _split_xy(edges, features, "test")

    print(f"train {len(y_train):>7,}   val {len(y_val):>7,}   test {len(y_test):>7,}")

    model = XGBClassifier(**XGB_PARAMS, early_stopping_rounds=30)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_scores = model.predict_proba(X_val)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]
    val_auroc = roc_auc_score(y_val, val_scores)
    test_auroc = roc_auc_score(y_test, test_scores)
    test_ap = average_precision_score(y_test, test_scores)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)

    importances = dict(zip(FEATURE_NAMES, model.feature_importances_.round(4).tolist()))
    metrics = {
        "model": "xgboost",
        "features": FEATURE_NAMES,
        "seed": RANDOM_SEED,
        "split_sizes": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "best_iteration": int(model.best_iteration),
        "val_auroc": round(float(val_auroc), 4),
        "test_auroc": round(float(test_auroc), 4),
        "test_ap": round(float(test_ap), 4),
        "feature_importance": importances,
        "params": XGB_PARAMS,
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"val AUROC             {val_auroc:.4f}")
    print(f"test AUROC            {test_auroc:.4f}")
    print(f"test AP               {test_ap:.4f}")
    print(f"best iteration        {model.best_iteration}")
    print("feature importance    " + ", ".join(f"{k}={v}" for k, v in importances.items()))
    print(f"\nsaved metrics -> {METRICS_JSON.relative_to(BACKEND_DIR)}")
    print(f"saved model   -> {MODEL_PATH.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
