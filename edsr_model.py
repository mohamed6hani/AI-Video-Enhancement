"""The layout of the EDSR-base network, so its published weights can be loaded.

Design: Lim et al., "Enhanced Deep Residual Networks for Single Image
Super-Resolution" (2017). Weights: eugenesiow/edsr-base on Hugging Face.
"""

import torch
from torch import nn


def conv(inputs, outputs):
    return nn.Conv2d(inputs, outputs, 3, padding=1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(conv(64, 64), nn.ReLU(), conv(64, 64))

    def forward(self, x):
        return x + self.body(x)


class Edsr(nn.Module):
    """Takes and returns RGB pictures with values from 0 to 1, 4x larger."""

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(conv(3, 64))
        self.body = nn.Sequential(*(Block() for _ in range(16)), conv(64, 64))
        double = [conv(64, 256), nn.PixelShuffle(2)]
        double_again = [conv(64, 256), nn.PixelShuffle(2)]
        self.tail = nn.Sequential(nn.Sequential(*double, *double_again), conv(64, 3))

    def forward(self, x):
        x = self.head(x)
        return self.tail(x + self.body(x))


def load_edsr(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    weights = {
        name.removeprefix("module."): values
        for name, values in saved.items()
        if "_mean." not in name  # stored in the file, but this model does not use them
    }
    model = Edsr()
    model.load_state_dict(weights)  # fails if any part does not match
    return model.eval()
