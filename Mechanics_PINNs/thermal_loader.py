"""Frozen Thermal Energy PINN temperature history for mechanics.

Temperatures are evaluated from the saved spatial networks and interpolated linearly between thermal time nodes.
Coordinates are supplied in meters, time in seconds, and temperature is returned in K.

Temperature gradients are available when required by the mechanical model.
"""

from pathlib import Path
import importlib.util

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent.parent
THERMAL_DIR = ROOT / "Thermal_PINNs" / "Proposed_Thermal_Energy"
BEST_RUN = THERMAL_DIR / "best_run"
LC_M = 1.5e-3
TC_K = 3000.0
T_AMB_K = 298.0

## Thermal time grid
def _time_nodes():
    """Time nodes of the 210-increment thermal history."""
    segments = ((0.0, 3.0, 0.025),
                (3.0, 3.5, 0.0125),
                (3.5, 5.0, 0.1),
                (5.0, 12.0, 0.2))
    nodes = [0.0]
    for start, end, dt in segments:
        if not np.isclose(nodes[-1], start, atol=1e-12):
            raise ValueError("Noncontiguous thermal time segments")
        count = int(round((end - start) / dt))
        nodes.extend(np.linspace(start + dt, end, count).tolist())
    nodes = np.asarray(nodes, dtype=np.float64)
    if len(nodes) != 211 or not np.all(np.diff(nodes) > 0):
        raise RuntimeError("Expected 210 thermal time slabs")
    return nodes

## Thermal model loading
def _load_model_class(path):
    """Import the exact thermal model source without changing sys.path."""
    spec = importlib.util.spec_from_file_location("studyb_frozen_thermal_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import thermal model: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ThermalEnergyPINN


def _architecture(state):
    """Infer network sizes from the saved Linear weights, not guessed defaults."""
    weights = []
    i = 0
    while f"layers.{i}.weight" in state:
        weights.append(state[f"layers.{i}.weight"])
        i += 1
    if not weights:
        raise ValueError("Checkpoint has no 'layers.N.weight' tensors")
    layers = [int(weights[0].shape[1])]
    for weight in weights:
        if weight.ndim != 2 or weight.shape[1] != layers[-1]:
            raise ValueError("Inconsistent thermal checkpoint layer shapes")
        layers.append(int(weight.shape[0]))
    if layers[0] != 3 or layers[-1] != 1:
        raise ValueError(f"Unexpected thermal model architecture: {layers}")
    return tuple(layers)

## Temperature evaluation
class ThermalPINNLoader:
    """Evaluate the frozen thermal solution using two cached spatial networks."""

    def __init__(self, best_run=None, device="cpu", batch_size=65536,
                 model_source=None):
        self.best_run = Path(best_run or BEST_RUN).resolve()
        self.checkpoints = self.best_run / "checkpoints"
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.times_s = _time_nodes()

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self.checkpoints.is_dir():
            raise FileNotFoundError(f"Thermal checkpoints directory not found: {self.checkpoints}")
        missing = [n for n in range(1, 211)
                   if not (self.checkpoints / f"step_{n:04d}.pt").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing thermal slab checkpoints: {missing[:10]}")
        # Load the released thermal network architecture.
        source = (Path(model_source).resolve() if model_source is not None else
                THERMAL_DIR / "thermal_energy_model.py")
        if not source.is_file():
            raise FileNotFoundError(f"Thermal model source not found: {source}")
        self.model_source = source
        Model = _load_model_class(source)

        first = self._checkpoint(1)
        self.layers = _architecture(first["model_state_dict"])
        if "layers" in first and tuple(first["layers"]) != self.layers:
            raise ValueError("First checkpoint metadata and layer weights disagree")
        self.dtype = first["model_state_dict"]["layers.0.weight"].dtype
        self.models = [Model(layers=self.layers, lc_mm=LC_M * 1000).to(
            device=self.device, dtype=self.dtype).eval() for _ in range(2)]
        for model in self.models:
            model.requires_grad_(False)
        self.loaded_indices = [None, None]

    def _checkpoint(self, index):
        path = self.checkpoints / f"step_{index:04d}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(f"Missing model_state_dict in {path}")
        if "step" in checkpoint and int(checkpoint["step"]) != index:
            raise ValueError(f"Wrong step recorded in {path}")
        for key, expected in (("t0", self.times_s[index - 1]),
                              ("t1", self.times_s[index])):
            if key in checkpoint and not np.isclose(float(checkpoint[key]), expected,
                                                      rtol=0, atol=1e-9):
                raise ValueError(f"{path}: {key} does not match the 210-slab time grid")
        if "layers" in checkpoint and tuple(checkpoint["layers"]) != getattr(
                self, "layers", tuple(checkpoint["layers"])):
            raise ValueError(f"Inconsistent architecture at thermal step {index}")
        return checkpoint

    def _ensure_loaded(self, indices):
        """Keep requested nodes and evict only a node not needed right now."""
        for index in indices:
            if index in self.loaded_indices:
                continue
            slot = next((k for k, old in enumerate(self.loaded_indices)
                         if old not in indices), None)
            if slot is None:
                raise RuntimeError("Two-node thermal cache is full")
            state = self._checkpoint(index)["model_state_dict"]
            self.models[slot].load_state_dict(state, strict=True)
            self.loaded_indices[slot] = index

    def _bracket(self, time_s):
        t = float(time_s)
        if not np.isfinite(t) or not self.times_s[0] <= t <= self.times_s[-1]:
            raise ValueError(f"time_s must be in [0, 12] s; got {time_s}")
        k = int(np.searchsorted(self.times_s, t, side="left"))
        if k < len(self.times_s) and abs(self.times_s[k] - t) <= 1e-10:
            return k, k, 0.0
        left, right = k - 1, k
        alpha = (t - self.times_s[left]) / (self.times_s[right] - self.times_s[left])
        return left, right, float(alpha)

    def temperature(self, xyz_m, time_s, *, with_grad=False):
        """Return T in kelvin, shape (N,1), as a tensor on self.device.

        xyz_m: (N,3) torch tensor or NumPy array of physical coordinates in m.
        For with_grad=True, supply a torch tensor with requires_grad=True,
        already on self.device and using the checkpoint dtype. The output then
        remains differentiable wrt those coordinates.
        """
        i, j, alpha = self._bracket(time_s)
        if with_grad:
            if not torch.is_tensor(xyz_m) or not xyz_m.requires_grad:
                raise ValueError("with_grad=True requires a torch tensor with requires_grad=True")
            if xyz_m.device != self.device:
                raise ValueError("Differentiable coordinates must be on the loader device")
        if torch.is_tensor(xyz_m):
            xyz = xyz_m.to(self.device, dtype=self.dtype)
        else:
            if with_grad:
                raise ValueError("with_grad=True requires a torch tensor")
            xyz = torch.as_tensor(xyz_m, device=self.device, dtype=self.dtype)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("xyz_m must have shape (N,3)")

        indices = tuple(index for index in (i, j) if index != 0)
        self._ensure_loaded(indices)
        left_model = None if i == 0 else self.models[self.loaded_indices.index(i)]
        right_model = None if j == 0 else self.models[self.loaded_indices.index(j)]

        def one_node(model, coords):
            if model is None:
                return torch.full((len(coords), 1), T_AMB_K,
                                  device=self.device, dtype=self.dtype)
            return T_AMB_K + TC_K * model(coords / LC_M)

        # Use no_grad, NOT inference_mode: mechanics autograd must be able to
        # save these frozen temperatures while differentiating its own weights.
        context = torch.enable_grad() if with_grad else torch.no_grad()
        outputs = []
        with context:
            for start in range(0, len(xyz), self.batch_size):
                chunk = xyz[start:start + self.batch_size]
                left = one_node(left_model, chunk)
                if i == j:
                    result = left
                else:
                    right = one_node(right_model, chunk)
                    result = (1.0 - alpha) * left + alpha * right
                outputs.append(result)
        if not outputs:
            return torch.empty((0, 1), dtype=self.dtype, device=self.device)
        result = torch.cat(outputs, dim=0)
        # Match mechanics precision if the caller supplies a PyTorch tensor.
        return result.to(dtype=xyz_m.dtype) if torch.is_tensor(xyz_m) else result

    def temperature_numpy(self, xyz_m, time_s):
        """Convenience for postprocessing; returns a 1D NumPy array in kelvin."""
        return self.temperature(xyz_m, time_s).cpu().numpy().ravel()

## Loader verification
if __name__ == "__main__":
    loader = ThermalPINNLoader(device="cpu")
    probes_m = np.array([[0.005, 0.004, 0.004],
                         [0.020, 0.004, 0.004],
                         [0.035, 0.004, 0.004]])
    for time_s in (0.0, 0.5, 1.5, 2.5, 3.0, 3.5, 12.0):
        values = loader.temperature_numpy(probes_m, time_s)
        print(f"t={time_s:5.2f} s | T(K)={np.round(values, 2).tolist()}")
