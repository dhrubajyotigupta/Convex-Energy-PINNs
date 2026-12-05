"""Fully connected network for the strong-form Vanilla thermal PINN.
The network maps dimensionless spatial and temporal coordinates todimensionless temperature excess."""

import torch
import torch.nn as nn

class VanillaPINN(nn.Module):
    """Fully connected 4D tanh network with internal input normalization."""

    def __init__(self, layers, xmin, xmax, ymin, ymax, zmin, zmax,
                 tmin, tmax, final_act=None):
        super().__init__()

        if len(layers) < 2 or layers[0] != 4 or layers[-1] != 1:
            raise ValueError("layers must have 4 inputs and 1 output.")

        ## Network architecture
        self.linears = nn.ModuleList(
            nn.Linear(layers[i], layers[i + 1])
            for i in range(len(layers) - 1)
        )
        self.act = nn.Tanh()
        self.final_act = final_act

        ## Input normalization
        # Map dimensionless coordinates to [-1, 1].
        bounds_min = torch.tensor(
            [xmin, ymin, zmin, tmin],
            dtype=torch.get_default_dtype()
        )
        bounds_max = torch.tensor(
            [xmax, ymax, zmax, tmax],
            dtype=torch.get_default_dtype()
        )

        if torch.any(bounds_max <= bounds_min):
            raise ValueError("Each maximum must exceed its minimum.")

        self.register_buffer(
            "input_center", 0.5 * (bounds_min + bounds_max)
        )
        self.register_buffer(
            "input_scale", 2.0 / (bounds_max - bounds_min)
        )

        ## Xavier initialization
        for i, layer in enumerate(self.linears):
            gain = (
                nn.init.calculate_gain("tanh")
                if i < len(self.linears) - 1 else 1.0
            )
            nn.init.xavier_normal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, X):
        """Predict dimensionless temperature excess from dimensionless coordinates."""

        h = (X - self.input_center) * self.input_scale

        for layer in self.linears[:-1]:
            h = self.act(layer(h))

        h = self.linears[-1](h)

        return self.final_act(h) if self.final_act is not None else h
