"""Helper utilities: seeding and device selection."""

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix all random number generators so results are reproducible.

    Python, NumPy and PyTorch each have their own random generator,
    so all of them must be seeded.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Force cuDNN to use deterministic algorithms (slightly slower on GPU,
    # but guarantees identical results between runs).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the GPU if available, otherwise fall back to the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
