# FraudMap: GNN-based AML detection

FraudMap treats a set of financial transactions as a directed graph: accounts are nodes and transfers are edges. A hybrid GraphSAGE + GAT model then scores each account for fraud or money-laundering risk. The aim is to catch network-level patterns such as smurfing, layering and round-tripping, which rule-based systems miss because they look at one transaction at a time.

> **Status: research prototype.** Training and evaluation on the Elliptic Bitcoin dataset work end to end, and the results are below. In short, **XGBoost beats every graph model here, including FraudMap**. Everything listed under *Planned* is design work, not working code.

The project started in team GraphSentinel's TEKNOFEST 2026 AI work, and I continued it as a course project. This is a curated public version of a private team repository.

## Architecture

```mermaid
flowchart LR
    A[Transactions<br/>source, target, amount, timestamp] --> B[TransactionGraphBuilder<br/>24-dim node features<br/>4-dim edge features]
    E[Elliptic dataset<br/>203k nodes, 165 features] --> F[download_elliptic.py<br/>preprocess to tensors]
    B --> G[PyG Data]
    F --> G
    G --> H[GraphSAGE x3<br/>max aggregation]
    H --> I[GAT<br/>8 heads]
    H --> J[Concat]
    G -->|raw features| J
    I --> J
    J --> K[MLP 256 → 128 → 1<br/>BatchNorm + Dropout]
    K --> L[Fraud probability]
```

## Results

Node classification on Elliptic: is a Bitcoin transaction illicit? The split follows time. Models train on steps 1–29, use 30–34 for early stopping and the decision threshold, and are tested on 35–49. Values are mean ± standard deviation over 5 seeds.

| Model | Test PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| **XGBoost** | **0.789 ± 0.007** | 0.608 ± 0.102 | 0.741 ± 0.005 | **0.663 ± 0.062** |
| Random forest | 0.771 ± 0.001 | 0.365 ± 0.043 | 0.751 ± 0.005 | 0.490 ± 0.039 |
| GraphSAGE, 2 layers | 0.668 ± 0.029 | 0.588 ± 0.071 | 0.649 ± 0.021 | 0.615 ± 0.043 |
| FraudMap (GraphSAGE + GAT) | 0.635 ± 0.029 | 0.502 ± 0.037 | 0.675 ± 0.003 | 0.575 ± 0.025 |
| MLP, no graph | 0.577 ± 0.049 | 0.552 ± 0.104 | 0.587 ± 0.055 | 0.559 ± 0.037 |
| FraudMap without input skip | 0.542 ± 0.043 | 0.448 ± 0.048 | 0.593 ± 0.048 | 0.509 ± 0.042 |

What this shows:

- **Tree models win.** 72 of the 165 features already summarise each transaction's neighbours, so a tree model sees much of the graph without message passing.
- **The graph helps neural networks.** GraphSAGE beats the MLP, which gets the same features but no edges.
- **More architecture did not help.** The 2-layer GraphSAGE beats the larger hybrid. Feeding the raw features to the classification head helped FraudMap; the last table row is the same setup without it.
- **Every model fails from step 43 on.** Average F1 per step falls from 0.58–0.78 (steps 35–42) to below 0.07 (43–49). A large dark market closed at that point, and the fraud patterns learned before it no longer apply. Any real system would need regular retraining.
- **Thresholds do not transfer well.** XGBoost reaches F1 0.793 with a fixed threshold of 0.5, but 0.663 with the one tuned on validation data. PR-AUC does not depend on a threshold, so it is the fairer comparison.

Learning rate, dropout and edge direction of the neural models were tuned on validation data only. Tree models used fixed settings. All runs, including the metrics per time step, are in [`results/elliptic.json`](results/elliptic.json).

## Implemented

| Component | File | Description |
|---|---|---|
| Hybrid GNN | `src/model/fraudmap.py` | 3-layer GraphSAGE (max aggregation), then a multi-head GAT. Both outputs and the raw features go to an MLP head. Can return attention weights and node embeddings. |
| Baselines | `src/model/baselines.py` | 2-layer GraphSAGE and a feature-only MLP. |
| Trainer | `src/model/trainer.py` | Class-weighted BCE, gradient clipping, `ReduceLROnPlateau`, early stopping on validation PR-AUC, checkpoints. |
| Benchmark | `src/benchmark.py` | Trains all models on the same temporal split with several seeds and writes the metrics to JSON. |
| Elliptic pipeline | `src/data/elliptic.py`, `data/scripts/download_elliptic.py` | Downloads the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) from the PyTorch Geometric mirror and splits it into one graph per time step. Scaling uses training steps only. |
| Graph builder | `src/graph/builder.py` | Turns a transaction DataFrame into a PyG graph with 24 node features and 4 edge features. Handles 1M transactions in about 1.3 s on a desktop CPU. Not used for Elliptic. |
| API skeleton | `src/api/main.py` | FastAPI app with a health check. The stats endpoint returns placeholder values. |

## Planned (not implemented)

- Synthetic Turkish-banking scenarios built with AMLSim: smurfing, layering, structuring, round-trip.
- Explainability with GNNExplainer.
- Streaming ingestion (Kafka), a graph store (Neo4j) and an alert dashboard.
- Draft generation for suspicious-transaction reports.

## Tech stack

Python, PyTorch, PyTorch Geometric, XGBoost, scikit-learn, pandas, FastAPI, Pydantic, structlog.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python data/scripts/download_elliptic.py   # 150 MB download, no account needed
python -m src.benchmark --seeds 5          # all models; uses the GPU if there is one
python -m src.benchmark --models fraudmap --val-only --lr 3e-4   # tuning, never touches the test set

pytest
```

## My role

I designed the system and wrote the code: the model architecture, the feature design, the graph builder, the data pipeline and the training loop.

## License

MIT
