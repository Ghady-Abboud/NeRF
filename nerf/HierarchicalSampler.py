import torch


class HierarchicalSampler:
    """Draw fine samples from the coarse ray's piecewise-constant PDF."""

    def __init__(self, num_samples: int = 128):
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        self.num_samples = num_samples

    @torch.no_grad()
    def sample(
        self,
        t_values: torch.Tensor,
        weights: torch.Tensor,
        randomized: bool = True,
    ) -> torch.Tensor:
        """Return sorted coarse + fine parameters, shaped (..., Nc + Nf).

        Inputs have matching shape (..., Nc), with Nc >= 3. As in original
        NeRF, use midpoint bin edges and discard the first and last weights
        (the last weight includes the artificial infinite terminal interval).
        Sampling is detached: coarse and fine networks get their own RGB loss.
        """
        if t_values.shape != weights.shape or t_values.shape[-1] < 3:
            raise ValueError("t_values and weights must match, with >= 3 samples.")
        bins = 0.5 * (t_values[..., 1:] + t_values[..., :-1])
        # Epsilon gives a uniform fallback when a ray has no coarse density.
        pdf = weights[..., 1:-1].detach().clamp_min(0) + 1e-5
        pdf = pdf / pdf.sum(dim=-1, keepdim=True)
        cdf = pdf.cumsum(dim=-1)
        cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
        cdf[..., -1] = 1.0

        shape = (*t_values.shape[:-1], self.num_samples)
        if randomized:
            u = torch.rand(shape, device=t_values.device, dtype=t_values.dtype)
        else:
            # Fixed quantile midpoints make evaluation repeatable.
            u = (torch.arange(self.num_samples, device=t_values.device,
                              dtype=t_values.dtype) + 0.5) / self.num_samples
            u = u.expand(shape).contiguous()

        upper = torch.searchsorted(cdf.contiguous(), u.contiguous(), right=True)
        lower = (upper - 1).clamp(min=0)
        upper = upper.clamp(max=cdf.shape[-1] - 1)
        cdf_low, cdf_high = cdf.gather(-1, lower), cdf.gather(-1, upper)
        bin_low, bin_high = bins.gather(-1, lower), bins.gather(-1, upper)
        fraction = (u - cdf_low) / (cdf_high - cdf_low).clamp_min(1e-8)
        fine_t = bin_low + fraction * (bin_high - bin_low)
        return torch.cat([t_values, fine_t], dim=-1).sort(dim=-1).values
