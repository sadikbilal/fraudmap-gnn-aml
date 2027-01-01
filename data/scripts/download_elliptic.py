"""
Download and prepare the Elliptic Bitcoin dataset.

Dataset: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
- 203,769 transaction nodes with 165 features each
- 234,355 directed edges
- 49 time steps
- Labels: illicit, licit, unknown

The files come from the PyTorch Geometric mirror, so no Kaggle account is needed.
CSV files placed in data/raw/elliptic/ by hand are used as they are.

Run with: python data/scripts/download_elliptic.py
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.elliptic import ILLICIT, LICIT, UNKNOWN, preprocess  # noqa: E402

MIRROR = "https://data.pyg.org/datasets/elliptic"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "elliptic"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "elliptic"
FILES = ("elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv")


def download(name: str) -> None:
    """Download and extract one CSV file unless it is already there."""
    if (RAW_DIR / name).exists():
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / f"{name}.zip"
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(f"{MIRROR}/{name}.zip", archive)
    with zipfile.ZipFile(archive) as z:
        z.extract(name, RAW_DIR)
    archive.unlink()


def main() -> None:
    for name in FILES:
        download(name)
    tensors = preprocess(RAW_DIR, PROCESSED_DIR)
    labels = tensors["labels"]
    print(f"nodes:    {len(labels):,} with {tensors['node_features'].shape[1]} features")
    print(f"edges:    {tensors['edge_index'].shape[1]:,}")
    print(f"illicit:  {(labels == ILLICIT).sum().item():,}")
    print(f"licit:    {(labels == LICIT).sum().item():,}")
    print(f"unknown:  {(labels == UNKNOWN).sum().item():,}")
    print(f"saved to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
