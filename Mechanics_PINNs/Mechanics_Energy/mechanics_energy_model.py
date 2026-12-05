"""Displacement networks for incremental thermo-elastoplastic modeling.

The clamped network satisfies zero displacement at the bottom surface.
During clamp release, a trainable correction is added to the frozen clamped solution while removing rigid-body modes.

Inputs are normalized coordinates xyz/lc and outputs are normalized displacements u/uc.
"""
from __future__ import annotations
import torch
from torch import nn
import copy

## Clamped displacement network
class MechanicsEnergyPINN(nn.Module):
    def __init__(self, hidden_width=48, hidden_layers=5,
                 lc=1.5e-3, uc=1.0e-4, dimensions_m=(0.040, 0.008, 0.004),
                 zero_last_layer=True):
        super().__init__()
        self.lc, self.uc = float(lc), float(uc)
        dims = torch.as_tensor(dimensions_m, dtype=torch.float64)
        if len(dims) != 3 or torch.any(dims <= 0):
            raise ValueError('dimensions_m must contain three positive lengths')
        self.register_buffer('dimensions_star', dims / self.lc)
        modules = []
        previous = 3
        for _ in range(int(hidden_layers)):
            modules.extend([nn.Linear(previous, int(hidden_width)), nn.Tanh()])
            previous = int(hidden_width)
        modules.append(nn.Linear(previous, 3))
        self.net = nn.Sequential(*modules)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        # Start from zero displacement.
        if zero_last_layer:
            nn.init.zeros_(modules[-1].weight)
            nn.init.zeros_(modules[-1].bias)

    def forward(self, Xstar):
        dims = self.dimensions_star.to(device=Xstar.device, dtype=Xstar.dtype)
        raw = self.net(2.0 * Xstar / dims - 1.0)
        # Enforce zero displacement at the bottom surface.
        return (Xstar[:, 2:3] / dims[2]) * raw

    def displacement_m(self, Xstar):
        return self.forward(Xstar) * self.uc

## Clamp release network
class ReleaseCorrectionPINN(nn.Module):
    def __init__(self, clamped_model: MechanicsEnergyPINN, hidden_width=48,
                 hidden_layers=5):
        super().__init__()
        # Freeze the displacement solution obtained after ambient closure.
        self.base = copy.deepcopy(clamped_model)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.eval()
        self.lc = float(clamped_model.lc)
        self.uc = float(clamped_model.uc)
        self.register_buffer('dims', clamped_model.dimensions_star.detach().clone())
        blocks=[]; prev=3
        for _ in range(int(hidden_layers)):
            l=nn.Linear(prev, int(hidden_width))
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias)
            blocks.extend([l,nn.Tanh()]); prev=int(hidden_width)
        # Initialize the release correction to zero.
        out=nn.Linear(prev,3)
        nn.init.zeros_(out.weight); nn.init.zeros_(out.bias)
        blocks.append(out)
        self.corrector=nn.Sequential(*blocks)

    def _raw(self, x):
        return self.corrector(2.0*x/self.dims.to(x.dtype)-1.0)

    def forward(self, x):
        # Remove six rigid-body modes using the 3-2-1 gauge constraints at corners A=(0,0,0), B=(Lx,0,0) and C=(0,Ly,0).
        dim=self.dims.to(device=x.device,dtype=x.dtype)
        A=x.new_zeros((1,3))
        B=torch.stack((dim[0],dim.new_zeros(()),dim.new_zeros(())))[None,:]
        C=torch.stack((dim.new_zeros(()),dim[1],dim.new_zeros(())))[None,:]
        a,b,c=self._raw(A)[0],self._raw(B)[0],self._raw(C)[0]
        omega=torch.stack((-(c[2]-a[2])/dim[1],
                            (b[2]-a[2])/dim[0],
                           -(b[1]-a[1])/dim[0]))
        omega=omega[None,:].expand(x.shape[0],-1)
        correction=self._raw(x)-a[None,:]+torch.cross(omega,x,dim=1)
        return self.base(x)+correction

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()  # immutable, including its behavior
        return self

    def correction_parameters(self):
        return self.corrector.parameters()
