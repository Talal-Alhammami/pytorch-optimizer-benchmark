"""Model definition: a simple Multi-Layer Perceptron (MLP)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleMLP(nn.Module):
    """Architecture: 784 -> 128 (ReLU) -> 10.

    - Input:  a 28x28 grayscale image, flattened to 784 numbers
    - Hidden: 128 neurons with ReLU activation
    - Output: 10 raw scores (logits), one per digit 0-9
    """

    def __init__(self, input_size: int = 28 * 28, hidden_size: int = 128, num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [batch, 1, 28, 28] -> [batch, 784]; dim 0 (the batch) is kept.
        x = torch.flatten(x, 1)
        # Non-linearity lets the network learn more than a linear function.
        x = F.relu(self.fc1(x))
        # No softmax here: CrossEntropyLoss expects raw logits.
        return self.fc2(x)
