"""Load saved spatial networks and evaluate the transient temperature field.

Temperatures between saved time nodes are reconstructed using linear temporal interpolation.

The initial temperature is prescribed exactly. Two spatial networks are reused to evaluate adjacent time nodes.
"""

from pathlib import Path
import json
import numpy as np
import torch

from thermal_energy_model import ThermalEnergyPINN


class SavedTemperatureHistory:
    """Evaluate the saved time-marching neural temperature history."""

    def __init__(self, run_dir, device='cpu', batch_size=65536):
        self.run_dir = Path(run_dir).resolve()
        manifest_path = self.run_dir / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        config = json.loads(manifest_path.read_text())
        self.nodes = np.asarray(config['time_nodes_s'], dtype=float)
        self.layers = tuple(config['architecture'])
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.lc_mm, self.Tc, self.Tamb = 1.5, 3000., 298.

        # Two spatial networks represent the adjacent time nodes.
        self.left = ThermalEnergyPINN(
            self.layers, lc_mm=self.lc_mm, initial_raw_bias=.02
        ).to(device=self.device, dtype=torch.float32).eval()
        self.right = ThermalEnergyPINN(
            self.layers, lc_mm=self.lc_mm, initial_raw_bias=.02
        ).to(device=self.device, dtype=torch.float32).eval()
        self.cache = None

    def _load(self, mdl, step):
        """Load the selected neural state at a saved time node."""
        # The initial temperature is prescribed rather than predicted.
        if step == 0:
            return
        p = self.run_dir / 'checkpoints' / f'step_{step:04d}.pt'
        cp = torch.load(p, map_location='cpu', weights_only=True)
        if int(cp['step']) != step:
            raise ValueError(f'Checkpoint step mismatch {p}')
        mdl.load_state_dict(cp['model_state_dict'])
        mdl.eval()

    @torch.inference_mode()
    def predict_kelvin(self, xyz_mm, t):
        """Predict temperature in kelvin at spatial coordinates in millimeters."""
        t = float(t)
        # Reject extrapolation beyond the saved temporal domain.
        if t < self.nodes[0]-1e-9 or t > self.nodes[-1]+1e-9:
            raise ValueError(f'Requested t={t} outside saved run time domain')
        t = float(np.clip(t, self.nodes[0], self.nodes[-1]))

        # Identify the saved time nodes surrounding the requested time.
        i = int(np.searchsorted(self.nodes, t, side='right')-1)
        i = max(0, min(i, len(self.nodes)-1))
        j = min(i+1, len(self.nodes)-1)

        # Reuse loaded network states for repeated queries within the same slab.
        if self.cache != (i, j):
            self._load(self.left, i)
            self._load(self.right, j)
            self.cache = (i, j)

        # Linear temporal interpolation coefficient.
        fraction = 0. if i == j else float(np.clip(
            (t-self.nodes[i])/(self.nodes[j]-self.nodes[i]), 0, 1))
        points = np.asarray(xyz_mm, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('xyz_mm must have shape [N,3], coordinates in millimeters')
        result = np.empty(len(points), dtype=np.float32)

        # Evaluate spatial predictions in batches to limit memory usage.
        for a in range(0, len(points), self.batch_size):
            b = min(len(points), a+self.batch_size)
            x = torch.as_tensor(points[a:b]/self.lc_mm, device=self.device,
                                dtype=torch.float32)
            # Use the exact ambient initial state at the first time node.
            left = (torch.full((len(x), 1), self.Tamb, device=self.device)
                    if i == 0 else self.Tamb+self.Tc*self.left(x))
            right = left if j == i else self.Tamb+self.Tc*self.right(x)
            result[a:b] = ((1-fraction)*left+fraction*right).reshape(-1).cpu().numpy()
        return result


def load_run(run_dir, device='cpu', batch_size=65536):
    """Load a saved thermal history for temperature prediction."""
    return SavedTemperatureHistory(run_dir, device=device, batch_size=batch_size)
