"""Selected Siamese ocular encoder (`siamese_pull8`)."""
import torch
from torch import nn

from src.criterion.benchmark import spatial_code


def device_for(name):
    if name == "dml":
        import torch_directml as dml
        print(dml.device_name(0).strip(chr(0)), flush=True)
        return dml.device(0)
    return torch.device(name)


def normalize_eye(gray):
    centered = gray - gray.mean((2, 3), keepdim=True)
    return centered / (centered.square().mean((2, 3), keepdim=True) + .0025).sqrt()


def eye_input(x):
    b, g, r = x.split(1, 1)
    return normalize_eye(.114 * b + .587 * g + .299 * r)


def eye_cells(z):
    """Stride-four cell centres in face rows [10,38) and columns [8,56)."""
    if z.shape[-2:] != (16, 16):
        raise ValueError("Expected a full 16 by 16 feature grid")
    return z[..., 3:10, 2:14]


class EyeEncoder(nn.Module):
    """One spatial vector per 4x4 region. No pooling across the two eyes."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2), nn.LeakyReLU(.1),
            nn.Conv2d(16, 24, 3, 2, 1), nn.LeakyReLU(.1),
            nn.Conv2d(24, 16, 3, padding=1))

    def forward(self, x):
        return spatial_code(self.net(x))
