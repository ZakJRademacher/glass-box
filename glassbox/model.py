"""The network: 784 pixels -> 128 -> 64 -> 10 digit scores.

The browser redoes this exact maths in web/src/net.ts, so keep the layer
names (fc1, fc2, fc3) and the order of operations simple and explicit.
"""

import torch
from torch import nn


class GlassBoxNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def activations(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the network and return every layer's values.

        x: [N, 784] normalised pixels.
        Returns h1 [N, 128], h2 [N, 64], logits [N, 10], probs [N, 10].
        """
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(h1))
        logits = self.fc3(h2)
        probs = torch.softmax(logits, dim=1)
        return {"h1": h1, "h2": h2, "logits": logits, "probs": probs}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits only. Training uses this (the loss applies softmax itself)."""
        return self.activations(x)["logits"]
