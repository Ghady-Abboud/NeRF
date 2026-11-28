import torch
from torch import nn

class NeRF(nn.Module):
    """Predict raw RGB and density from encoded positions and directions."""

    def __init__(
        self,
        position_dim: int = 63,
        direction_dim: int = 27,
        skips=(4,),
        D: int = 8,
        W: int = 256,
    ):
        super().__init__()
        self.skips = skips
        self.D = D
        self.W = W

        # Create the eight position layers once, when the model is created.
        self.position_layers = nn.ModuleList()
        for i in range(D):
            if i == 0:
                input_dim = position_dim
            elif i - 1 in skips:
                # The previous layer concatenates the original position.
                input_dim = W + position_dim
            else:
                input_dim = W

            self.position_layers.append(nn.Linear(input_dim, W))

        # Separate projections from the position features.
        self.density_head = nn.Linear(W, 1)
        self.feature_head = nn.Linear(W, W)

        # With the defaults: 256 features + 27 direction features -> 128 -> 3.
        self.color_hidden = nn.Linear(W + direction_dim, W // 2)
        self.color_head = nn.Linear(W // 2, 3)

    def forward(self, encoded_points, encoded_directions):
        """Map (N, position_dim) and (N, direction_dim) tensors to (N, 4).

        Each output row contains raw [R, G, B, density]. Output activations
        will be applied by the renderer, as in the original NeRF code.
        """
        features = encoded_points

        for i, layer in enumerate(self.position_layers):
            features = torch.relu(layer(features))
            if i in self.skips and i < self.D - 1:
                features = torch.cat([encoded_points, features], dim=-1)

        # Density depends on position alone.
        raw_density = self.density_head(features)
        position_features = self.feature_head(features)

        # Color also depends on the viewing direction.
        color_input = torch.cat(
            [position_features, encoded_directions], dim=-1
        )
        color_features = torch.relu(self.color_hidden(color_input))
        raw_rgb = self.color_head(color_features)

        return torch.cat([raw_rgb, raw_density], dim=-1)
