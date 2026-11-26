"""Fast unit tests that do not need to download MNIST."""

import pytest
import torch
import torch.nn as nn

from src.config import Config
from src.model import SimpleMLP
from src.optimizers import make_optimizer
from src.train import accuracy_from_logits, evaluate, train_one_epoch
from src.utils import set_seed


def test_model_output_shape():
    """A batch of 8 images must produce 8 rows of 10 logits."""
    model = SimpleMLP()
    x = torch.randn(8, 1, 28, 28)
    assert model(x).shape == (8, 10)


def test_accuracy_from_logits():
    """Two of three predictions are correct -> accuracy 2/3."""
    logits = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    y = torch.tensor([1, 0, 0])
    assert accuracy_from_logits(logits, y) == pytest.approx(2 / 3)


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_make_optimizer(name):
    model = SimpleMLP()
    opt = make_optimizer(name, model.parameters(), Config().optim_configs)
    assert isinstance(opt, torch.optim.Optimizer)


def test_unknown_optimizer_raises():
    with pytest.raises(ValueError):
        make_optimizer("rmsprop", SimpleMLP().parameters(), Config().optim_configs)


def test_seed_gives_identical_weights():
    """Same seed -> same initial weights -> fair optimizer comparison."""
    set_seed(1)
    w1 = SimpleMLP().fc1.weight.clone()
    set_seed(1)
    w2 = SimpleMLP().fc1.weight.clone()
    assert torch.equal(w1, w2)


def test_training_reduces_loss():
    """Training on a tiny fake dataset should lower the loss."""
    set_seed(0)
    x = torch.randn(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=16
    )
    model = SimpleMLP()
    criterion = nn.CrossEntropyLoss()
    opt = make_optimizer("adam", model.parameters(), Config().optim_configs)

    loss_before, _ = evaluate(model, loader, criterion, "cpu")
    for _ in range(5):
        train_one_epoch(model, loader, criterion, opt, "cpu")
    loss_after, _ = evaluate(model, loader, criterion, "cpu")

    assert loss_after < loss_before
