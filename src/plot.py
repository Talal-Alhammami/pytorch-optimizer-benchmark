"""Plotting helpers for comparing optimizer runs."""

import os

import matplotlib

matplotlib.use("Agg")  # render to file; works without a display (CI, servers)
import matplotlib.pyplot as plt  # noqa: E402


def plot_histories(histories: dict, output_dir: str) -> str:
    """Plot validation accuracy and loss per epoch for every optimizer."""
    os.makedirs(output_dir, exist_ok=True)
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 4.5))

    for name, h in histories.items():
        epochs = range(1, len(h["val_acc"]) + 1)
        ax_acc.plot(epochs, h["val_acc"], marker="o", label=name.upper())
        ax_loss.plot(epochs, h["val_loss"], marker="o", label=name.upper())

    ax_acc.set_title("Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    ax_loss.set_title("Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(output_dir, "optimizer_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
