"""The two CNNs share their architecture; only input-channel count differs."""
from torch import nn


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
    raise ValueError(model_name)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
