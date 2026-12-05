"""Spatial neural temperature field for each backward-Euler time increment.

Input: dimensionless spatial coordinates (x/lc, y/lc, z/lc).
Output: dimensionless temperature excess theta = (T - Tamb)/Tc.

The quadratic output ensures nonnegative temperature excess within the domain, while the spatial prefactor enforces the prescribed bottom temperature (Hard enforcement of Dirichlet BC).
"""

import torch
from torch import nn


class ThermalEnergyPINN(nn.Module):
    def __init__(self, layers=(3, 50, 50, 50, 50, 1),
                 bounds_mm=((0., 40.), (0., 8.), (0., 4.)), lc_mm=1.5,
                 initial_raw_bias=0.02):
        super().__init__()
        if layers[0] != 3 or layers[-1] != 1 or len(layers) < 2:
            raise ValueError('Architecture must have 3 spatial inputs and 1 output.')
        bounds = torch.tensor(bounds_mm, dtype=torch.get_default_dtype()) / lc_mm
        if torch.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError('Invalid spatial bounds.')
        self.register_buffer('center', bounds.mean(dim=1))
        self.register_buffer('inverse_half_width', 2 / (bounds[:, 1] - bounds[:, 0]))
        self.register_buffer('z_min', bounds[2, 0].clone())
        self.register_buffer('z_height', (bounds[2, 1] - bounds[2, 0]).clone())
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(layers[:-1], layers[1:]))
        for layer in self.layers[:-1]:
            nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain('tanh'))
            nn.init.zeros_(layer.bias)
        # Initialize near ambient and warm start subsequent time increments.
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.constant_(self.layers[-1].bias, initial_raw_bias)

    def forward(self, X_star):
        h = (X_star - self.center) * self.inverse_half_width
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
        raw = self.layers[-1](h)
        z_fraction = (X_star[:, 2:3] - self.z_min) / self.z_height
        return z_fraction * raw.square()
