import torch


class VolumeRenderer:
    """Composite NeRF predictions along one ray or a batch of rays."""

    def __init__(self, white_background: bool = False):
        self.white_background = white_background

    def render(
        self,
        raw_predictions: torch.Tensor,
        t_values: torch.Tensor,
        ray_direction: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Render samples ordered from near to far along r(t) = origin + t * d.

        Inputs are floating-point tensors on the same device and with the
        same dtype: predictions (..., N, 4), parameters (..., N),
        directions (..., 3). Leading dimensions identify rays.
        Use the original sampling direction, which need not have unit length.

        Returns RGB (..., 3), opacity (...,), weights (..., N), depth (...,).
        Depth is the unnormalized weighted sum of sample parameters t, rather
        than Euclidean distance when the direction is not a unit vector.
        """
        if raw_predictions.ndim < 2 or raw_predictions.shape[-1] != 4:
            raise ValueError("raw_predictions must have shape (..., N, 4).")
        if raw_predictions.shape[-2] == 0 or t_values.shape != raw_predictions.shape[:-1]:
            raise ValueError("t_values must have shape (..., N) with N >= 1.")
        if ray_direction.shape != (*raw_predictions.shape[:-2], 3):
            raise ValueError("ray_direction must have shape (..., 3).")

        # Keep the large terminal interval representable under mixed precision.
        if raw_predictions.dtype in (torch.float16, torch.bfloat16):
            raw_predictions = raw_predictions.float()
            t_values = t_values.float()
            ray_direction = ray_direction.float()

        rgb = torch.sigmoid(raw_predictions[..., :3])
        density = torch.relu(raw_predictions[..., 3])

        intervals = t_values[..., 1:] - t_values[..., :-1]
        if torch.any(intervals < 0):
            raise ValueError("t_values must be ordered from near to far.")
        # Original NeRF convention: the final sample extends to infinity,
        # approximated by a large finite interval to avoid 0 * infinity.
        terminal = torch.full_like(t_values[..., :1], 1e10)
        intervals = torch.cat([intervals, terminal], dim=-1)
        distances = intervals * torch.linalg.vector_norm(ray_direction, dim=-1, keepdim=True)

        optical_thickness = density * distances
        alpha = -torch.expm1(-optical_thickness)

        # Visibility at sample i depends only on samples BEFORE i.
        thickness_before = torch.cat(
            [torch.zeros_like(optical_thickness[..., :1]),
             optical_thickness[..., :-1].cumsum(dim=-1)], dim=-1
        )
        transmittance = torch.exp(-thickness_before)
        weights = transmittance * alpha

        pixel_rgb = (weights[..., None] * rgb).sum(dim=-2)
        opacity = weights.sum(dim=-1)
        if self.white_background:
            pixel_rgb = pixel_rgb + (1.0 - opacity[..., None])

        return {
            "rgb": pixel_rgb,
            "opacity": opacity,
            "weights": weights,
            "depth": (weights * t_values).sum(dim=-1),
        }
