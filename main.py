"""Optimizer Bake-Off: compare SGD vs Adam on MNIST.

Workflow:
1. Train a fresh model with each optimizer (same seed -> fair comparison).
2. Track train/validation loss and accuracy per epoch.
3. Pick the optimizer with the best validation accuracy.
4. Retrain a final model with the winner and evaluate it ONCE on the test set.

Usage:
    python main.py
    python main.py --epochs 5 --batch-size 128
"""

import argparse
import json
import os

import torch.nn as nn

from src.config import Config
from src.data import get_dataloaders
from src.model import SimpleMLP
from src.optimizers import make_optimizer
from src.plot import plot_histories
from src.train import evaluate, train_one_epoch
from src.utils import get_device, set_seed


def parse_args() -> Config:
    """Allow overriding the default config from the command line."""
    cfg = Config()
    parser = argparse.ArgumentParser(description="Compare PyTorch optimizers on MNIST")
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--data-dir", default=cfg.data_dir)
    parser.add_argument("--output-dir", default=cfg.output_dir)
    args = parser.parse_args()

    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.seed = args.seed
    cfg.data_dir = args.data_dir
    cfg.output_dir = args.output_dir
    return cfg


def run_experiment(opt_name, cfg, device, train_loader, val_loader, criterion):
    """Train a brand-new model with one optimizer and return its metric history."""
    print(f"\n=== Training with {opt_name.upper()} ===")

    # Reset the seed so both optimizers start from identical weights.
    set_seed(cfg.seed)
    model = SimpleMLP().to(device)
    optimizer = make_optimizer(opt_name, model.parameters(), cfg.optim_configs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(1, cfg.epochs + 1):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl, va = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)

        print(
            f"Epoch {epoch:02d} | train loss {tl:.4f} acc {ta:.4f} "
            f"| val loss {vl:.4f} acc {va:.4f}"
        )
    return history


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(
        cfg.data_dir, cfg.batch_size, cfg.val_ratio, cfg.seed
    )

    # CrossEntropyLoss = softmax + negative log-likelihood, standard for classification.
    criterion = nn.CrossEntropyLoss()

    # 1-2. Train one model per optimizer and record its metrics.
    histories = {
        name: run_experiment(name, cfg, device, train_loader, val_loader, criterion)
        for name in cfg.optim_configs
    }

    plot_path = plot_histories(histories, cfg.output_dir)
    print(f"\nSaved plot to {plot_path}")

    # 3. Select the winner using VALIDATION accuracy (never the test set!).
    best_name = max(histories, key=lambda n: max(histories[n]["val_acc"]))
    print(f"Best optimizer by validation accuracy: {best_name.upper()}")

    # 4. Retrain from scratch with the winner, then evaluate once on the test set.
    print("\nTraining final model...")
    set_seed(cfg.seed)
    best_model = SimpleMLP().to(device)
    best_opt = make_optimizer(best_name, best_model.parameters(), cfg.optim_configs)
    for _ in range(cfg.epochs):
        train_one_epoch(best_model, train_loader, criterion, best_opt, device)

    test_loss, test_acc = evaluate(best_model, test_loader, criterion, device)
    print(f"\nFinal Test Accuracy with {best_name.upper()}: {test_acc:.4f}")

    # Save all metrics so results can be compared across runs.
    os.makedirs(cfg.output_dir, exist_ok=True)
    metrics_path = os.path.join(cfg.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "config": {k: v for k, v in vars(cfg).items()},
                "histories": histories,
                "best_optimizer": best_name,
                "test_loss": test_loss,
                "test_accuracy": test_acc,
            },
            f,
            indent=2,
        )
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
