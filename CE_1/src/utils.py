"""Command-line settings and common output helpers."""
import argparse
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def arguments():
    parser = argparse.ArgumentParser(description="Fashion-MNIST deep learning lab")
    for name, default in (
        ("epochs", 4), ("reg-epochs", 40), ("train-size", 5000), ("val-size", 1000),
        ("test-size", 1000), ("reg-train-size", 256), ("batch-size", 64),
        ("patience", 5), ("threads", 2),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if any(value < 1 for value in vars(args).values() if isinstance(value, int)):
        parser.error("numeric settings must be positive")
    if args.train_size + args.val_size > 60000 or args.test_size > 10000:
        parser.error("subsets exceed the official Fashion-MNIST partition sizes")
    args.output_dir = args.output_dir.resolve()
    return args


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def choose_device(requested, sample_updates=False):
    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        # Individual tiny updates generally perform better on CPU.
        requested = next(name for name in ("cuda", "mps", "cpu")
                         if available[name] and (not sample_updates or name == "cpu"))
    if not available[requested]:
        raise RuntimeError(f"Requested device {requested} is unavailable")
    return torch.device(requested)


def plot_curves(history, destination, panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), squeeze=False)
    for ax, (title, fields) in zip(axes[0], panels):
        for name, rows in history.groupby("configuration", sort=False):
            for field, style in fields:
                label = f"{name} ({field.replace('_', ' ')})" if len(fields) > 1 else name
                ax.plot(rows["epoch"], rows[field], style, label=label)
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)
