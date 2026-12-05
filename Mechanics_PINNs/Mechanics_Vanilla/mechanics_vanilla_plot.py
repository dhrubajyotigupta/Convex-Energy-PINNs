"""Plot saved training diagnostics and displacement predictions (600 dpi PNG).

No constitutive replay is needed for displacement-only predictions. All
coordinates are undeformed; no FEM comparison or stress contours are included.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from mechanics_vanilla_model import HardTractionMixedPINN, ScaledRelease

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BEST = HERE/'best_run'
OUT = ROOT/'_local_runs/mechanics_vanilla/plots/best_run'


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out/name, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out/name)


class Displacement:
    def __init__(self, best, device):
        self.best = best
        self.device = torch.device(device)
        c = json.loads((best/'selected_seed.json').read_text())['config']
        self.width, self.depth = c['width'], c['depth']
        self.kw = {k: c[k] for k in ('lc','uc','stress_scale')}
        self.model = None

    def load(self, level):
        release = level > 381
        if self.model is None or release != isinstance(self.model, ScaledRelease):
            base = HardTractionMixedPINN(self.width, self.depth, **self.kw)
            self.model = (ScaledRelease(base,self.width,self.depth,ratio=1.5e-6/self.kw['uc'],**self.kw)
                          if release else base).to(self.device, dtype=torch.float32)
        ck = torch.load(self.best/'checkpoints'/f'level_{level:03d}.pt',map_location='cpu',weights_only=True)
        assert ck['level'] == level and ck['committed']
        self.model.load_state_dict(ck['model_state_dict'], strict=True)
        self.model.eval()

    @torch.no_grad()
    def predict(self, xyz_m, level):
        self.load(level)
        x = torch.as_tensor(xyz_m, device=self.device, dtype=torch.float32)/self.kw['lc']
        return (self.model.u_m(x)*1e6).cpu().numpy()


def diagnostics(best, out):
    with (best/'increment_metrics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    levels = np.array([int(r['level']) for r in rows])
    assert np.array_equal(levels, np.arange(1,402))
    def col(k):
        return np.array([float(r[k]) for r in rows])
    fig, ax = plt.subplots(figsize=(6.4,3.5))
    ax.plot(levels,col('monitor_score'),lw=1.3)
    ax.set(xlabel='Mechanical increment',ylabel='Selected monitor score')
    for n in (240,381): ax.axvline(n,color='.6',ls='--',lw=.8)
    ax.grid(alpha=.2)
    save(fig,out,'monitor_score.png')

    fig, ax = plt.subplots(figsize=(6.4,3.5))
    ax.plot(levels,col('A_eq_pred_rms_MPa_mm'),label='Auxiliary stress',lw=1.3)
    ax.plot(levels,col('A_eq_J2_rms_MPa_mm'),label='J2 returned stress',lw=1.3)
    ax.axhline(10.,color='.45',ls=':',label='Original screen threshold')
    for n in (240,381): ax.axvline(n,color='.6',ls='--',lw=.8)
    ax.set(xlabel='Mechanical increment',ylabel='Equilibrium RMS (MPa/mm)')
    ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig,out,'equilibrium_residual.png')


def displacement_plots(predictor, out):
    # Fixed top-center probe, in meters. The horizontal axis is increment
    # index because the closure and release stages share the same time.
    probe = np.array([[.020,.004,.004]])
    u = np.vstack([np.zeros((1,3))]+[predictor.predict(probe,n) for n in range(1,402)])
    fig, ax = plt.subplots(figsize=(6.4,3.5))
    for j, label in enumerate(('u_x','u_y','u_z')):
        ax.plot(np.arange(402),u[:,j],label=label,lw=1.3)
    for n in (240,381): ax.axvline(n,color='.6',ls='--',lw=.8)
    ax.set(xlabel='Mechanical increment',ylabel='Displacement (um)',title='Top-center probe (20, 4, 4 mm)')
    ax.legend(); ax.grid(alpha=.2)
    save(fig,out,'probe_displacement.png')

    # Sample all six faces without amplifying the deformation. The colors
    # represent displacement magnitude on the undeformed substrate.
    axes = [np.linspace(0,.040,81),np.linspace(0,.008,25),np.linspace(0,.004,17)]
    faces = []
    for axis in range(3):
        other = [j for j in range(3) if j!=axis]
        a,b = np.meshgrid(axes[other[0]],axes[other[1]],indexing='ij')
        for q in (axes[axis][0],axes[axis][-1]):
            x = np.zeros((a.size,3)); x[:,axis]=q
            x[:,other[0]]=a.ravel(); x[:,other[1]]=b.ravel(); faces.append(x)
    xyz = np.unique(np.vstack(faces),axis=0)
    cases = [(240,'3 s','displacement_level_240.png'),
             (381,'Ambient closure','displacement_clamped_close.png'),
             (401,'Fully released','displacement_release_20.png')]
    mags = [np.linalg.norm(predictor.predict(xyz,n),axis=1) for n,_,_ in cases]
    vmax = max(max(m) for m in mags) or 1.
    for (_, title, name), mag in zip(cases,mags):
        fig = plt.figure(figsize=(6.6,3.6)); ax = fig.add_subplot(projection='3d')
        x,y,z = (xyz*1000).T
        im = ax.scatter(x,y,z,c=mag,s=5,cmap='viridis',vmin=0,vmax=vmax,depthshade=False)
        ax.set(xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',title=title)
        ax.set_box_aspect((40,8,4)); ax.view_init(elev=25,azim=-60)
        fig.colorbar(im,ax=ax,shrink=.65,pad=.08,label='Displacement magnitude (um)')
        save(fig,out,name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    diagnostics(BEST,OUT)
    displacement_plots(Displacement(BEST,a.device),OUT)
