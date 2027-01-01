import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from src.model.baselines import MLP, GraphSAGE
from src.model.fraudmap import FraudMapGNN
from src.model.metrics import best_f1_threshold, classification_metrics
from src.model.trainer import FraudMapTrainer


def toy_graph(seed: int, nodes: int = 200) -> Data:
    """Graph where the first feature decides the label; a third of nodes are unlabeled."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(nodes, 8, generator=g)
    return Data(
        x=x,
        edge_index=torch.randint(nodes, (2, 2 * nodes), generator=g),
        y=(x[:, 0] > 0.8).long(),
        labeled_mask=torch.rand(nodes, generator=g) > 0.33,
    )


@pytest.mark.parametrize("model_class", [FraudMapGNN, GraphSAGE, MLP])
def test_model_learns_and_checkpoint_round_trips(model_class, tmp_path):
    torch.manual_seed(0)
    train, val = [toy_graph(s) for s in range(4)], [toy_graph(10)]
    trainer = FraudMapTrainer(model_class(in_channels=8, hidden_channels=32), device="cpu", lr=0.01)
    trainer.train(train, val, max_epochs=40, checkpoint_path=tmp_path / "m.pt")
    y, scores = trainer.predict(val)
    assert len(y) == val[0].labeled_mask.sum()
    assert classification_metrics(y, scores)["pr_auc"] > 0.8

    restored = FraudMapTrainer(model_class(in_channels=8, hidden_channels=32), device="cpu")
    restored.load_checkpoint(tmp_path / "m.pt")
    np.testing.assert_allclose(restored.predict(val)[1], scores, rtol=1e-5)


def test_unknown_labels_do_not_change_training():
    def weights(flip: bool):
        torch.manual_seed(0)
        graph = toy_graph(0)
        if flip:
            graph.y = torch.where(graph.labeled_mask, graph.y, 1 - graph.y)
        trainer = FraudMapTrainer(MLP(in_channels=8, hidden_channels=16), device="cpu")
        trainer.train([graph], [toy_graph(1)], max_epochs=3)
        return trainer.predict([toy_graph(2)])[1]

    np.testing.assert_allclose(weights(False), weights(True))


def test_best_threshold_separates_classes():
    y, scores = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.9])
    threshold = best_f1_threshold(y, scores)
    assert classification_metrics(y, scores, threshold)["f1"] == 1.0


def test_metrics_with_one_class():
    assert classification_metrics(np.zeros(3), np.zeros(3))["pr_auc"] == 0.0
