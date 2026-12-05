"""Mixed displacement/stress networks for incremental mechanical modeling.

Inputs are X = xyz_m / lc. Outputs are u / uc and sigma / stress_scale.
Kelvin stress order: xx, yy, zz, sqrt(2)*yz, sqrt(2)*xz, sqrt(2)*xy.
The clamped network enforces zero bottom displacement and zero auxiliary traction on the five free faces.
The release corrector retains the frozen clamped field and removes six rigid-body modes.
Returned constitutive stress is evaluated separately by the physics module.
"""
from __future__ import annotations

import torch
from torch import nn


## Mixed network
class MixedMechanicsPINN(nn.Module):
    def __init__(self, hidden_width=48, hidden_layers=3,
                 lc=1.5e-3, uc=1.e-4, stress_scale=2.e8,
                 dimensions_m=(.040,.008,.004), zero_last_layer=True):
        super().__init__()
        self.lc, self.uc, self.stress_scale = map(float, (lc,uc,stress_scale))
        self.register_buffer('dims_star', torch.tensor(dimensions_m, dtype=torch.float64) / self.lc)
        modules=[]; d=3
        for _ in range(hidden_layers):
            modules += [nn.Linear(d,hidden_width),nn.Tanh()]
            d=hidden_width
        modules.append(nn.Linear(d,9))
        self.net=nn.Sequential(*modules)
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        if zero_last_layer:
            nn.init.zeros_(modules[-1].weight)
            nn.init.zeros_(modules[-1].bias)

    def forward(self, Xstar):
        dims=self.dims_star.to(dtype=Xstar.dtype,device=Xstar.device)
        features=self.net(2.0*Xstar/dims-1.0)
        # z=0 exactly clamped; top is z=LZ.
        ustar=(Xstar[:,2:3]/dims[2])*features[:,:3]
        return ustar,features[:,3:]

    def u_m(self,Xstar):
        return self.forward(Xstar)[0]*self.uc

    def stress_Pa(self,Xstar):
        return self.forward(Xstar)[1]*self.stress_scale


## Clamped network with hard auxiliary traction
class HardTractionMixedPINN(MixedMechanicsPINN):
    def forward(self, Xstar):
        dims = self.dims_star.to(dtype=Xstar.dtype, device=Xstar.device)
        q = Xstar / dims
        u, stress = super().forward(Xstar)
        x, y, z = q.unbind(1)
        bx = 4.0*x*(1.0-x)
        by = 4.0*y*(1.0-y)
        bz = 1.0-z
        # xx, yy, zz, sqrt(2)*yz, sqrt(2)*xz, sqrt(2)*xy.
        # No z=0 factor: bottom reaction is not a prescribed zero traction.
        factors = torch.stack((bx, by, bz, by*bz, bx*bz, bx*by), dim=1)
        return u, factors*stress

## Release corrector
class ReleaseModel(MixedMechanicsPINN):
    def __init__(self, clamped, width, depth, **kwargs):
        super().__init__(width, depth, **kwargs)
        self.clamped = clamped.requires_grad_(False)
        # A=(0,0,0), B=(Lx,0,0), C=(0,Ly,0).
        self.register_buffer('gauge', self.dims_star.new_tensor([[0,0,0],[1,0,0],[0,1,0]]) * self.dims_star)

    def forward(self, X):
        dims = self.dims_star.to(X)
        gauge = self.gauge.to(X)
        raw = self.net(2*torch.cat((X,gauge),dim=0)/dims-1)
        a,b,c = raw[-3:,:3]
        # subtract exact infinitesimal rigid displacement (no strain change).
        omega = torch.stack(((c[2]-a[2])/dims[1], -(b[2]-a[2])/dims[0], (b[1]-a[1])/dims[0]))
        du = raw[:-3,:3]-a-torch.linalg.cross(omega.expand_as(X),X,dim=1)
        x,y,z=(X/dims).unbind(1); bx=4*x*(1-x); by=4*y*(1-y); bz=1-z
        fac=torch.stack((bx,by,bz,by*bz,bx*bz,bx*by),dim=1)
        u,s=self.clamped(X)
        return u+du, s+fac*raw[:-3,3:]

## Release scaling
class ScaledRelease(ReleaseModel):
    def __init__(self,clamped,width,depth,*,ratio,**kw):
        super().__init__(clamped,width,depth,**kw);self.ratio=float(ratio)
    def forward(self,X):
        # Scale only the displacement correction.
        dims=self.dims_star.to(X);gauge=self.gauge.to(X)
        raw=self.net(2*torch.cat((X,gauge),dim=0)/dims-1)
        a,b,c=raw[-3:,:3]
        omega=torch.stack(((c[2]-a[2])/dims[1],-(b[2]-a[2])/dims[0],(b[1]-a[1])/dims[0]))
        du=raw[:-3,:3]-a-torch.linalg.cross(omega.expand_as(X),X,dim=1)
        x,y,z=(X/dims).unbind(1);bx=4*x*(1-x);by=4*y*(1-y);bz=1-z
        fac=torch.stack((bx,by,bz,by*bz,bx*bz,bx*by),dim=1)
        u,s=self.clamped(X)
        return u+self.ratio*du,s+fac*raw[:-3,3:]
