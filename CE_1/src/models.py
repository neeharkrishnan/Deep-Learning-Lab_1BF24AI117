"""MLPs for Fashion-MNIST's 784 inputs and ten classes."""
from torch import nn


class MLP(nn.Sequential):
    def __init__(self, width=128, dropout=0.0):
        super().__init__(
            nn.Flatten(), nn.Linear(784, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 10),
        )


class DeepMLP(nn.Module):
    def __init__(self, residual=False, width=128):
        super().__init__()
        self.input = nn.Linear(784, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(3)
        ])
        self.output = nn.Linear(width, 10)
        self.residual = residual

    def forward(self, images):
        x = self.input(images.flatten(1)).relu()
        for block in self.blocks:
            transformed = block(x)
            x = (transformed + x if self.residual else transformed).relu()
        return self.output(x)
