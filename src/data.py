"""Data loading: download MNIST, split it, and wrap it in DataLoaders."""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# MNIST-specific mean and standard deviation (computed over the training set).
# Normalizing inputs to ~zero mean / unit variance helps training converge faster.
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def get_transforms() -> transforms.Compose:
    """Convert PIL images to tensors in [0, 1], then normalize them."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )


def get_dataloaders(data_dir: str, batch_size: int, val_ratio: float, seed: int):
    """Create train / validation / test DataLoaders.

    - train: used to update the weights
    - val:   used to compare optimizers (model never trains on it)
    - test:  touched only once at the very end for an unbiased final score
    """
    tfms = get_transforms()

    train_full = datasets.MNIST(root=data_dir, train=True, download=True, transform=tfms)
    test_ds = datasets.MNIST(root=data_dir, train=False, download=True, transform=tfms)

    # Split the original 60k training images into train + validation.
    val_size = int(len(train_full) * val_ratio)
    train_size = len(train_full) - val_size

    # A seeded generator makes the split identical on every run.
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(train_full, [train_size, val_size], generator=generator)

    # Shuffle only the training data; evaluation order does not matter.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}, Test size: {len(test_ds)}")
    return train_loader, val_loader, test_loader
