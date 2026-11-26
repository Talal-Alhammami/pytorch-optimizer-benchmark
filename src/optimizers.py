"""Factory for creating optimizers by name."""

import torch.optim as optim


def make_optimizer(name: str, params, optim_configs: dict) -> optim.Optimizer:
    """Build an optimizer from its name and the hyperparameters in the config.

    `params` must be model.parameters() of a *fresh* model, so every
    optimizer starts from the same point.
    """
    name = name.lower()
    if name == "sgd":
        return optim.SGD(params, **optim_configs["sgd"])
    if name == "adam":
        return optim.Adam(params, **optim_configs["adam"])
    raise ValueError(f"Unknown optimizer: {name}")
