"""Central configuration for the optimizer bake-off experiment.

Keeping all hyperparameters in one place makes experiments easy to
reproduce and to modify without touching the training logic.
"""

from dataclasses import dataclass, field


@dataclass
class Config:
    # Reproducibility: the same seed gives every optimizer the same
    # initial weights and the same data order -> a fair comparison.
    seed: int = 1234

    # Data settings
    data_dir: str = "./data"
    batch_size: int = 64
    val_ratio: float = 0.1  # 10% of the training set is used for validation

    # Training settings
    epochs: int = 3

    # Where plots and metrics are saved
    output_dir: str = "./results"

    # Optimizer hyperparameters.
    # SGD usually needs a larger learning rate plus momentum,
    # while Adam adapts the step size per parameter and works well with 1e-3.
    optim_configs: dict = field(
        default_factory=lambda: {
            "sgd": {"lr": 1e-2, "momentum": 0.9},
            "adam": {"lr": 1e-3},
        }
    )
