from __future__ import annotations

import sys
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from torch import nn

BACKEND_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = BACKEND_DIR / "ml" / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "graphsage.pt"

sys.path.insert(0, str(BACKEND_DIR))
from ml.dataset import RANDOM_SEED  # noqa: E402
from ml.gnn_data import NUM_FEATURES, load_graph_data  # noqa: E402
from ml.model import GraphSAGELinkPredictor  # noqa: E402

# Training hyperparameters.
HIDDEN_CHANNELS = 128
OUT_CHANNELS = 64
DROPOUT = 0.3
LEARNING_RATE = 0.005
WEIGHT_DECAY = 5e-4
MAX_EPOCHS = 600
PATIENCE = 50  # stop after this many epochs without val-AUROC improvement


@torch.no_grad()
def auroc(model, x, edge_index, pairs, labels) -> float:
    model.eval()
    scores = torch.sigmoid(model(x, edge_index, pairs))
    return roc_auc_score(labels.numpy(), scores.numpy())


def main() -> int:
    torch.manual_seed(RANDOM_SEED)
    data = load_graph_data()
    print(f"nodes {data.x.size(0):,}  features {data.x.size(1)}")

    model = GraphSAGELinkPredictor(
        in_channels=NUM_FEATURES,
        hidden_channels=HIDDEN_CHANNELS,
        out_channels=OUT_CHANNELS,
        dropout=DROPOUT,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()

    train_pairs, train_labels = data.pairs["train"], data.labels["train"]
    best_val, best_state, best_epoch, stale = 0.0, None, 0, 0
    prev_loss, worst_jump, worst_jump_epoch = None, 0.0, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.train_edge_index, train_pairs)
        loss = loss_fn(logits, train_labels)
        loss.backward()
        optimizer.step()

        # making sure there are no sudden jumps in loss
        if prev_loss is not None and loss.item() - prev_loss > worst_jump:
            worst_jump, worst_jump_epoch = loss.item() - prev_loss, epoch
        prev_loss = loss.item()

        val_auroc = auroc(model, data.x, data.train_edge_index, data.pairs["val"], data.labels["val"])
        if val_auroc > best_val:
            best_val, best_epoch, stale = val_auroc, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:>3}  loss {loss.item():.4f}  val AUROC {val_auroc:.4f}  best {best_val:.4f}")
        if stale >= PATIENCE:
            print(f"early stop at epoch {epoch} (no val gain for {PATIENCE} epochs)")
            break

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "config": model.config, "seed": RANDOM_SEED, "best_epoch": best_epoch},
        MODEL_PATH,
    )
    print(f"\nbest val AUROC {best_val:.4f} at epoch {best_epoch}")
    print(f"largest single-epoch loss jump {worst_jump:+.4f} at epoch {worst_jump_epoch}")
    print(f"saved model -> {MODEL_PATH.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
