"""Training and evaluation loops."""

import torch


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Fraction of correct predictions in a batch.

    The predicted class is the index of the highest logit.
    """
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one full pass over the training data and update the weights.

    Returns the average loss and accuracy over all samples.
    """
    model.train()  # enables training behavior (e.g. dropout, if present)
    running_loss, running_acc, n = 0.0, 0.0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # The 5 core steps of every PyTorch training loop:
        optimizer.zero_grad()          # 1. clear gradients from the previous batch
        logits = model(x)              # 2. forward pass -> predictions
        loss = criterion(logits, y)    # 3. measure how wrong the predictions are
        loss.backward()                # 4. backpropagation -> compute gradients
        optimizer.step()               # 5. update weights using the gradients

        # Weight by batch size because the last batch can be smaller.
        batch_size = x.size(0)
        running_loss += loss.item() * batch_size
        running_acc += accuracy_from_logits(logits, y) * batch_size
        n += batch_size

    return running_loss / n, running_acc / n


@torch.no_grad()  # no gradients needed -> faster and uses less memory
def evaluate(model, loader, criterion, device):
    """Measure loss and accuracy without updating the weights."""
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_acc += accuracy_from_logits(logits, y) * batch_size
        n += batch_size

    return total_loss / n, total_acc / n
