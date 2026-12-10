"""Reference for the isolated model; architecture mirrors the requested branch."""
from torch import nn


class CNN3D(nn.Sequential):
    def __init__(self):
        def block(cin, cout, pool=True):
            layers = [nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU()]
            if pool:
                layers.append(nn.MaxPool3d(2))
            return layers
        super().__init__(
            *block(1, 16), *block(16, 32), *block(32, 64, pool=False),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(64, 1),
        )

    def forward(self, x):
        return super().forward(x).reshape(-1)


def build_model(model_name, dropout=0.0):
    if model_name != "cnn3d" or dropout != 0:
        raise ValueError("Expected cnn3d with no dropout, matching the branch architecture")
    return CNN3D()


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
