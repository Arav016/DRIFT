from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

DRUGS_CSV = PROCESSED_DIR / "drugs.csv"
INTERACTIONS_CSV = PROCESSED_DIR / "interactions.csv"
SPLITS_CSV = PROCESSED_DIR / "edge_splits.csv"

RANDOM_SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.10, "test": 0.20}
NEGATIVE_RATIO = 1  # negatives per positive


def _load_positive_pairs() -> pd.DataFrame:
    """Unique undirected interacting pairs, canonicalized to (a_id <= b_id)."""
    df = pd.read_csv(INTERACTIONS_CSV, usecols=["drug1_id", "drug2_id"], dtype=str)
    a = np.minimum(df["drug1_id"], df["drug2_id"])
    b = np.maximum(df["drug1_id"], df["drug2_id"])
    pairs = pd.DataFrame({"a_id": a, "b_id": b}).drop_duplicates(ignore_index=True)
    return pairs


def _sample_negatives(n: int, positives: set[tuple[int, int]], n_nodes: int, rng) -> list:
    """Sample ``n`` unique non-edge index pairs not present in ``positives``."""
    negatives: set[tuple[int, int]] = set()
    while len(negatives) < n:
        deficit = n - len(negatives)
        # Oversample to absorb self-pairs, positives and collisions in one pass.
        a = rng.integers(0, n_nodes, size=deficit * 2)
        b = rng.integers(0, n_nodes, size=deficit * 2)
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        for i, j in zip(lo.tolist(), hi.tolist()):
            if i == j:
                continue
            pair = (i, j)
            if pair in positives or pair in negatives:
                continue
            negatives.add(pair)
            if len(negatives) == n:
                break
    return list(negatives)


def _assign_splits(count: int, rng) -> np.ndarray:
    """Return a length-``count`` array of split labels in the locked ratios."""
    order = rng.permutation(count)
    n_train = int(count * SPLIT_FRACTIONS["train"])
    n_val = int(count * SPLIT_FRACTIONS["val"])
    labels = np.empty(count, dtype=object)
    labels[order[:n_train]] = "train"
    labels[order[n_train : n_train + n_val]] = "val"
    labels[order[n_train + n_val :]] = "test"
    return labels


def build_splits(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Build the labelled edge split and persist it to ``edge_splits.csv``."""
    nodes = pd.read_csv(DRUGS_CSV, usecols=["drug_id"], dtype=str)["drug_id"].tolist()
    index_of = {drug_id: i for i, drug_id in enumerate(nodes)}

    pos_pairs = _load_positive_pairs()
    pos_idx = [(index_of[a], index_of[b]) for a, b in zip(pos_pairs["a_id"], pos_pairs["b_id"])]
    pos_set = set(pos_idx)

    rng = np.random.default_rng(seed)
    neg_idx = _sample_negatives(len(pos_idx) * NEGATIVE_RATIO, pos_set, len(nodes), rng)

    frames = []
    for label, pairs in (("pos", pos_idx), ("neg", neg_idx)):
        arr = np.array(pairs, dtype=int)
        frames.append(
            pd.DataFrame(
                {
                    "drug1_id": [nodes[i] for i in arr[:, 0]], #takes first column of every row
                    "drug2_id": [nodes[j] for j in arr[:, 1]],
                    "label": 1 if label == "pos" else 0,
                    "split": _assign_splits(len(arr), rng),
                }
            )
        )

    edges = pd.concat(frames, ignore_index=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    edges.to_csv(SPLITS_CSV, index=False)
    return edges


def load_splits(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Load the persisted split, building it on first use."""

    if not SPLITS_CSV.exists():
        return build_splits(seed)
    return pd.read_csv(SPLITS_CSV, dtype={"drug1_id": str, "drug2_id": str})


def train_adjacency(edges: pd.DataFrame) -> dict[str, set[str]]:
   
    train_pos = edges[(edges["split"] == "train") & (edges["label"] == 1)]
    adjacency: dict[str, set[str]] = {}
    for a, b in zip(train_pos["drug1_id"], train_pos["drug2_id"]):
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    return adjacency
