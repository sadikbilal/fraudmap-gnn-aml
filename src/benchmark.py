"""
Compare FraudMap with baselines on Elliptic, using a temporal split.

Train: steps 1-29. Validation: 30-34 (early stopping and decision threshold).
Test: 35-49, used only for the final numbers. Every model gets the same split.

Run with: python -m src.benchmark --seeds 5
"""

import argparse
import json
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.core.config import ROOT_DIR, settings
from src.data.elliptic import (
    TEST_STEPS,
    TRAIN_STEPS,
    VAL_STEPS,
    build_step_graphs,
    labeled_arrays,
    load_tensors,
    select,
)
from src.model.baselines import MLP, GraphSAGE
from src.model.fraudmap import FraudMapGNN
from src.model.metrics import best_f1_threshold, classification_metrics
from src.model.trainer import FraudMapTrainer

NEURAL = {
    "fraudmap": FraudMapGNN,
    "fraudmap_no_skip": partial(FraudMapGNN, input_skip=False),
    "graphsage": GraphSAGE,
    "mlp": MLP,
}
TREES = ("xgboost", "random_forest")
MODELS = (*NEURAL, *TREES)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def neural_scores(name, splits, seed, args):
    model = NEURAL[name](in_channels=splits["train"][0].num_features, dropout=args.dropout)
    trainer = FraudMapTrainer(model, device=args.device, lr=args.lr, pos_weight=args.pos_weight)
    checkpoint = settings.model_checkpoint_dir / f"{name}_seed{seed}.pt"
    trainer.train(
        splits["train"], splits["val"], max_epochs=args.epochs, checkpoint_path=checkpoint
    )
    return trainer.predict(splits["val"])[1], trainer.predict(splits["test"])[1]


def tree_scores(name, splits, seed, args):
    x_train, y_train = labeled_arrays(splits["train"])
    x_val, y_val = labeled_arrays(splits["val"])
    x_test, _ = labeled_arrays(splits["test"])
    if name == "xgboost":
        model = XGBClassifier(
            n_estimators=1000,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            early_stopping_rounds=50,
            random_state=seed,
            n_jobs=args.jobs,
        )
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    else:
        model = RandomForestClassifier(
            n_estimators=300, max_features=50, random_state=seed, n_jobs=args.jobs
        )
        model.fit(x_train, y_train)
    return model.predict_proba(x_val)[:, 1], model.predict_proba(x_test)[:, 1]


def run(name, splits, seed, args) -> dict:
    """Train one model with one seed and return validation and test metrics."""
    seed_everything(seed)
    started = time.time()
    score = neural_scores if name in NEURAL else tree_scores
    val_scores, test_scores = score(name, splits, seed, args)
    y_val, y_test = labeled_arrays(splits["val"])[1], labeled_arrays(splits["test"])[1]
    threshold = best_f1_threshold(y_val, val_scores)
    result = {
        "seed": seed,
        "seconds": round(time.time() - started, 1),
        "threshold": threshold,
        "val": classification_metrics(y_val, val_scores, threshold),
    }
    if args.val_only:
        return result

    per_step, start = {}, 0
    for step, graph in zip(TEST_STEPS, splits["test"]):
        end = start + int(graph.labeled_mask.sum())
        metrics = classification_metrics(y_test[start:end], test_scores[start:end], threshold)
        per_step[step] = {"f1": metrics["f1"], "illicit": int(y_test[start:end].sum())}
        start = end

    return result | {
        "test": classification_metrics(y_test, test_scores, threshold),
        "test_at_half": classification_metrics(y_test, test_scores, 0.5),
        "test_per_step": per_step,
    }


def summarize(runs: list[dict], split: str) -> dict:
    return {
        metric: {
            "mean": float(np.mean([r[split][metric] for r in runs])),
            "std": float(np.std([r[split][metric] for r in runs])),
        }
        for metric in runs[0][split]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pos-weight", type=float, default=10.0)
    parser.add_argument("--directed", action="store_true", help="keep the original edge direction")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument(
        "--val-only", action="store_true", help="skip the test set; use this for tuning"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--jobs", type=int, default=4, help="CPU threads for tree models")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "results" / "elliptic.json")
    args = parser.parse_args()

    tensors = load_tensors(settings.data_processed_dir / "elliptic")
    graphs = build_step_graphs(tensors, undirected=not args.directed)
    splits = {
        "train": select(graphs, TRAIN_STEPS),
        "val": select(graphs, VAL_STEPS),
        "test": select(graphs, TEST_STEPS),
    }

    parts = ("val",) if args.val_only else ("val", "test", "test_at_half")
    results = {}
    for name in args.models:
        runs = [run(name, splits, seed, args) for seed in range(args.seeds)]
        results[name] = {part: summarize(runs, part) for part in parts} | {"runs": runs}
        line = "  ".join(
            f"{part} {m}={results[name][part][m]['mean']:.3f}±{results[name][part][m]['std']:.3f}"
            for part in parts
            for m in ("f1", "pr_auc")
        )
        print(f"{name:14s} {line}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
