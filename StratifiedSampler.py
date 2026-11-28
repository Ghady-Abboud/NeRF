import numpy as np
import torch

class StratifiedSampler:
    def __init__(
            self,
            origins,
            directions,
            N_samples = 64,
            near = 2.,
            far = 6.):
        self.N_samples = N_samples
        self.origins = origins
        self.directions = directions
        self.near = near
        self.far = far

    def sample(self):
        """Return sample parameters and 3D points for one ray."""

        bin_width = (self.far - self.near) / self.N_samples
        t_values = []
        points = []

        for i in range(self.N_samples):
            lower_bound = self.near + i * bin_width
            upper_bound = self.near + (i + 1) * bin_width

            t = np.random.uniform(lower_bound, upper_bound)
            point = self.origins + t * self.directions

            t_values.append(t)
            points.append(point)

        return np.asarray(t_values), np.asarray(points)

    @staticmethod
    def sample_tensor(
        directions: torch.Tensor,
        num_samples: int = 64,
        near: float = 2.0,
        far: float = 6.0,
        randomized: bool = True,
    ) -> torch.Tensor:
        """Return (..., N) parameters for rays shaped (..., 3)."""
        if num_samples < 1 or not 0 <= near < far:
            raise ValueError("Require num_samples >= 1 and 0 <= near < far.")
        edges = torch.linspace(near, far, num_samples + 1,
                               device=directions.device, dtype=directions.dtype)
        shape = (*directions.shape[:-1], num_samples)
        offsets = (torch.rand(shape, device=directions.device, dtype=directions.dtype)
                   if randomized else directions.new_full(shape, 0.5))
        return edges[:-1] + offsets * (edges[1:] - edges[:-1])
