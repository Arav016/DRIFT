from __future__ import annotations

import sys
from pathlib import Path
import torch  

from ml.gnn_data import full_graph_edge_index, load_graph_data
from ml.model import GraphSAGELinkPredictor

BACKEND_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT = BACKEND_DIR / "ml" / "checkpoints" / "graphsage.pt"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

_state: dict | None = None


def is_ready() -> bool:
    """True if a trained checkpoint exists to score with."""
    return CHECKPOINT.exists()


def _load() -> dict:

    checkpoint = torch.load(CHECKPOINT, weights_only=True)
    data = load_graph_data()
    model = GraphSAGELinkPredictor(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        embeddings = model.encode(data.x, full_graph_edge_index(data.index_of))
    return {"model": model, "embeddings": embeddings, "index_of": data.index_of}


def predict_pair(drug1_id: str, drug2_id: str) -> float | None:
    """Return the model's interaction probability for a pair, or None if unknown."""

    global _state
    if _state is None:
        _state = _load()

    index_of = _state["index_of"]
    i = index_of.get(drug1_id.upper())
    j = index_of.get(drug2_id.upper())
    if i is None or j is None:
        return None

    with torch.no_grad():
        pair = torch.tensor([[i], [j]], dtype=torch.long)
        logit = _state["model"].decode(_state["embeddings"], pair)
        return float(torch.sigmoid(logit).item())
