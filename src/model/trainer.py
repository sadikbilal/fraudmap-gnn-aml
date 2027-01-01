"""
FraudMap model trainer.

Trains any model that maps (x, edge_index) to a probability per node. Each batch is a
PyG ``Data`` object with ``y`` (0/1) and ``labeled_mask``. Nodes outside the mask pass
messages but never count in the loss or the metrics.
"""

import copy
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data

from src.core.constants import EARLY_STOPPING_PATIENCE, LEARNING_RATE, MAX_EPOCHS, WEIGHT_DECAY
from src.core.logger import get_logger
from src.model.metrics import classification_metrics

logger = get_logger(__name__)


class FraudMapTrainer:
    """Training loop with class-weighted BCE and early stopping on validation PR-AUC.

    Args:
        model: Model that returns probabilities of shape [num_nodes, 1].
        device: Training device; picks CUDA when available.
        lr: Learning rate.
        weight_decay: L2 regularization.
        pos_weight: Weight of the illicit class in the loss.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str | None = None,
        lr: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        pos_weight: float = 10.0,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="max", factor=0.5, patience=10)
        self.pos_weight = pos_weight
        self.best_epoch = 0
        self.best_score = -1.0

    def train(
        self,
        train_batches: Sequence[Data],
        val_batches: Sequence[Data],
        max_epochs: int = MAX_EPOCHS,
        patience: int = EARLY_STOPPING_PATIENCE,
        checkpoint_path: Path | None = None,
    ) -> dict[str, list[float]]:
        """Train, then restore the weights of the best validation epoch."""
        train_batches = [b.to(self.device) for b in train_batches]
        val_batches = [b.to(self.device) for b in val_batches]
        history: dict[str, list[float]] = {"train_loss": [], "val_pr_auc": []}
        best_state = copy.deepcopy(self.model.state_dict())

        for epoch in range(1, max_epochs + 1):
            loss = self._train_epoch(train_batches)
            metrics = classification_metrics(*self.predict(val_batches))
            history["train_loss"].append(loss)
            history["val_pr_auc"].append(metrics["pr_auc"])
            self.scheduler.step(metrics["pr_auc"])
            logger.debug("epoch", epoch=epoch, train_loss=round(loss, 4), **metrics)

            if metrics["pr_auc"] > self.best_score:
                self.best_score, self.best_epoch = metrics["pr_auc"], epoch
                best_state = copy.deepcopy(self.model.state_dict())
            elif epoch - self.best_epoch >= patience:
                break

        self.model.load_state_dict(best_state)
        logger.info("training_complete", best_epoch=self.best_epoch, val_pr_auc=self.best_score)
        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path)
        return history

    def _train_epoch(self, batches: list[Data]) -> float:
        self.model.train()
        total = 0.0
        for batch in random.sample(batches, len(batches)):
            self.optimizer.zero_grad()
            probability = self.model(batch.x, batch.edge_index).squeeze(1)[batch.labeled_mask]
            target = batch.y[batch.labeled_mask].float()
            weight = torch.where(target == 1, self.pos_weight, 1.0)
            loss = F.binary_cross_entropy(probability, target, weight=weight)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total += loss.item()
        return total / len(batches)

    @torch.no_grad()
    def predict(self, batches: Sequence[Data]) -> tuple[np.ndarray, np.ndarray]:
        """Return labels and scores of the labeled nodes, in batch order."""
        self.model.eval()
        labels, scores = [], []
        for batch in batches:
            batch = batch.to(self.device)
            mask = batch.labeled_mask
            labels.append(batch.y[mask])
            scores.append(self.model(batch.x, batch.edge_index).squeeze(1)[mask])
        return torch.cat(labels).cpu().numpy(), torch.cat(scores).cpu().numpy()

    def save_checkpoint(self, path: Path) -> None:
        """Save the model weights and the validation score."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "best_epoch": self.best_epoch,
                "val_pr_auc": self.best_score,
            },
            path,
        )

    def load_checkpoint(self, path: Path) -> None:
        """Load weights saved by :meth:`save_checkpoint`."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.best_epoch = checkpoint["best_epoch"]
        self.best_score = checkpoint["val_pr_auc"]
