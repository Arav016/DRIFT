from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from ml.dataset import load_splits

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
DRUGS_CSV = PROCESSED_DIR / "drugs.csv"
FEATURES_CSV = PROCESSED_DIR / "drug_features.csv"

# The 16 molecular node features. The 6 continuous descriptors are standardized;
# the 10 structural alerts are already 0/1 and left as-is.
CONTINUOUS_FEATURES = [
    "molecular_weight",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
]
ALERT_FEATURES = [
    "alert_aromatic_amine",
    "alert_imidazole",
    "alert_methylenedioxy",
    "alert_pyridine",
    "alert_quinoline",
    "alert_coumarin",
    "alert_indole",
    "alert_phenol",
    "alert_carboxylic_acid",
    "alert_sulfonamide",
]
FEATURE_COLUMNS = CONTINUOUS_FEATURES + ALERT_FEATURES
NUM_FEATURES = len(FEATURE_COLUMNS)


@dataclass
class GraphData:

    x: torch.Tensor  # [N, 16] node features
    train_edge_index: torch.Tensor  # [2, 2*E_train] undirected message-passing graph, for learning
    pairs: dict[str, torch.Tensor]  # split -> [2, P] for each data category (train/val/test) where P = #pairs in that split
    labels: dict[str, torch.Tensor]  # split -> [P] 0/1 labels
    node_ids: list[str]  # index -> drug_id
    index_of: dict[str, int]  # index for drug_id


def _load_features(node_ids: list[str]) -> torch.Tensor:
    """Load and standardize the 16 features, aligned to ``node_ids`` order.

    creates vector for each drug based on chemical features
    """
    df = pd.read_csv(FEATURES_CSV).set_index("drug_id").reindex(node_ids)
    if df[FEATURE_COLUMNS].isna().any().any():
        missing = df.index[df[FEATURE_COLUMNS].isna().any(axis=1)].tolist()
        raise ValueError(f"{len(missing)} drugs are missing features, e.g. {missing[:5]}")

    continuous = torch.tensor(df[CONTINUOUS_FEATURES].to_numpy(), dtype=torch.float32)
    mean = continuous.mean(dim=0, keepdim=True)
    std = continuous.std(dim=0, keepdim=True).clamp_min(1e-8)
    continuous = (continuous - mean) / std

    alerts = torch.tensor(df[ALERT_FEATURES].to_numpy(), dtype=torch.float32)
    return torch.cat([continuous, alerts], dim=1)


def load_graph_data() -> GraphData:
    """Build the node features, training graph and per-split supervision pairs."""
    node_ids = pd.read_csv(DRUGS_CSV, dtype=str)["drug_id"].tolist()
    index_of = {drug_id: i for i, drug_id in enumerate(node_ids)}
    x = _load_features(node_ids)

    edges = load_splits()
    src = edges["drug1_id"].map(index_of).to_numpy()
    dst = edges["drug2_id"].map(index_of).to_numpy()

    pairs: dict[str, torch.Tensor] = {}
    labels: dict[str, torch.Tensor] = {}
    for split in ("train", "val", "test"):
        mask = (edges["split"] == split).to_numpy()
        pairs[split] = torch.tensor([src[mask], dst[mask]], dtype=torch.long)
        labels[split] = torch.tensor(edges.loc[mask, "label"].to_numpy(), dtype=torch.float32)

    # Message-passing graph: training positives only, made bidirectional so
    # SAGE aggregates neighbours regardless of the stored edge direction.
    train_pos = (edges["split"] == "train") & (edges["label"] == 1)
    pos_src = torch.tensor(src[train_pos.to_numpy()], dtype=torch.long)
    pos_dst = torch.tensor(dst[train_pos.to_numpy()], dtype=torch.long)
    train_edge_index = torch.stack(
        [torch.cat([pos_src, pos_dst]), torch.cat([pos_dst, pos_src])]
    )

    return GraphData(
        x=x,
        train_edge_index=train_edge_index,
        pairs=pairs,
        labels=labels,
        node_ids=node_ids,
        index_of=index_of,
    )


def full_graph_edge_index(index_of: dict[str, int]) -> torch.Tensor:
    """Bidirectional edge_index over all known interactions."""
    inter = pd.read_csv(PROCESSED_DIR / "interactions.csv", usecols=["drug1_id", "drug2_id"], dtype=str)
    src = torch.tensor(inter["drug1_id"].map(index_of).to_numpy(), dtype=torch.long)
    dst = torch.tensor(inter["drug2_id"].map(index_of).to_numpy(), dtype=torch.long)
    return torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
