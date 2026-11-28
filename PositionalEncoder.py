import numpy as np
import torch

class PositionalEncoder:
    """Released NeRF encoding: raw coordinates plus sin/cos at frequencies 2**k.

    For a 3D input, the output dimension is 3 + 6*L. Raw coordinates keep
    distinct world positions distinguishable even when periodic features repeat.
    """
    def __init__(self, point, L):
        self.point = point
        self.L = L

    def encode(self):
        point = np.asarray(self.point)
        features = [point]

        for i in range(self.L):
            scaled_point = (2 ** i) * point
            features.append(np.sin(scaled_point))
            features.append(np.cos(scaled_point))
        return np.concatenate(features)

    @staticmethod
    def encode_tensor(points: torch.Tensor, L: int) -> torch.Tensor:
        """Return (..., 3 + 6*L): raw xyz, then sin/cos for each frequency."""
        frequencies = 2.0 ** torch.arange(L, device=points.device, dtype=points.dtype)
        angles = points[..., None, :] * frequencies[:, None]
        periodic = torch.stack([angles.sin(), angles.cos()], dim=-2).flatten(-3)
        return torch.cat([points, periodic], dim=-1)
