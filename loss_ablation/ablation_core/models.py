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



def conv_block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                         nn.ReLU(), nn.MaxPool2d(kernel_size=2))


class CNN2D(nn.Module):
    def __init__(self, in_channels, dropout=0.2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 16),  # (B,16,14,14)
            conv_block(16, 32),           # (B,32,7,7)
            conv_block(32, 64),           # (B,64,3,3)
            nn.AdaptiveAvgPool2d(1),      # (B,64,1,1)
            nn.Flatten(),                # (B,64)
        )
        self.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):
        # Preserve the batch dimension even for a batch of one.
        return self.classifier(self.features(x)).reshape(-1)


class SingleViewCNN(CNN2D):
    def __init__(self, dropout=0.2):
        super().__init__(in_channels=1, dropout=dropout)


class MultiViewCNN(CNN2D):
    def __init__(self, dropout=0.2):
        super().__init__(in_channels=3, dropout=dropout)



def build_model(model_name, dropout=0.2):
    if model_name == "single2d":
        return SingleViewCNN(dropout)
    if model_name == "multiview2d":
        return MultiViewCNN(dropout)
    if model_name == "cnn3d" and dropout == 0:
        return CNN3D()
    raise ValueError("Expected known model; cnn3d has no dropout")


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
