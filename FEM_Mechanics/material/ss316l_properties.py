"""Temperature-dependent mechanical properties of SS316L.

Material data: Ozcan et al., Tables 1 and 2.
https://arxiv.org/pdf/1809.07663

Temperatures are in K, stresses and moduli in Pa, and strains are dimensionless.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np

## Material constants
DATA_DIR = Path(__file__).resolve().parent
T_REF_K = 293.15  # Reference temperature for secant thermal expansion
T_INITIAL_K = 298.0  # Stress-free initial temperature
T_CUTOFF_K = 1673.15  # Mechanical property cutoff at 1400 deg C
POISSON_RATIO = 0.294
# Tabulated accumulated plastic strain values
PLASTIC_STRAIN_KNOTS = np.array([0.0, 0.002, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40], dtype=np.float64)

## Data utilities
def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read tabulated material data, ignoring comment lines."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(line for line in handle if line.strip() and not line.startswith("#"))
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No data rows in {path}")
    return rows

def _validate_finite_nonnegative(value, label: str) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if np.any(~np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{label} must be finite and nonnegative")
    return a

def _as_output(value):
    a = np.asarray(value, dtype=np.float64)
    return float(a) if a.ndim == 0 else a

## Material property evaluation
class SS316LProperties:
    """Temperature-dependent elasticity, thermal strain and isotropic hardening.
    Scalar and broadcastable array inputs are supported. Plastic history is
    managed separately by the constitutive model. Creep, annealing,
    viscoplasticity and melting-induced history reset are not considered.
    """

    def __init__(self,
        table1: str | Path | None = None,
        table2: str | Path | None = None,) -> None:
        table1 = Path(table1) if table1 is not None else DATA_DIR / "ozcan_table1.csv"
        table2 = Path(table2) if table2 is not None else DATA_DIR / "ozcan_table2.csv"
        # Young's modulus (Pa) and thermal expansion coefficient (1/K)
        elastic_rows = _read_csv(table1)
        self.elastic_temperature_C = np.array(
            [float(row["temperature_C"]) for row in elastic_rows], dtype=np.float64
        )
        self.elastic_modulus_pa = np.array(
            [float(row["elastic_modulus_GPa"]) * 1e9 for row in elastic_rows], dtype=np.float64
        )
        self.alpha_secant_per_K = np.array(
            [float(row["thermal_expansion_micro_per_K"]) * 1e-6 for row in elastic_rows],
            dtype=np.float64,
        )
        if len(elastic_rows) != 15 or not np.all(np.diff(self.elastic_temperature_C) > 0):
            raise ValueError("Unexpected or unordered Table 1 temperatures")
        if not np.all(self.elastic_modulus_pa > 0):
            raise ValueError("Young's modulus must be positive")
        if not np.all(self.alpha_secant_per_K > 0):
            raise ValueError("Thermal expansion coefficients must be positive")
        if self.elastic_temperature_C[-1] != 1400.0:
            raise ValueError("Table 1 must terminate at the 1400 deg C cutoff")
        # Construct the flow stress table on common plastic strain knots
        flow_rows = _read_csv(table2)
        self.flow_temperature_C = np.array(
            [float(row["temperature_C"]) for row in flow_rows], dtype=np.float64)
        if not np.all(np.diff(self.flow_temperature_C) > 0):
            raise ValueError("Flow-curve temperatures must strictly increase")
        field_names = [
            "stress_MPa_at_0pct", "stress_MPa_at_0p2pct", "stress_MPa_at_1pct",
            "stress_MPa_at_2pct", "stress_MPa_at_5pct", "stress_MPa_at_10pct",
            "stress_MPa_at_20pct", "stress_MPa_at_30pct", "stress_MPa_at_40pct",
        ]
        if len(flow_rows) != 8:
            raise ValueError("Expected 8 temperature-dependent flow curves")

        stress_grid = np.empty((len(flow_rows), len(PLASTIC_STRAIN_KNOTS)), dtype=np.float64)
        self.last_measured_strain = np.empty(len(flow_rows), dtype=np.float64)
        for i, row in enumerate(flow_rows):
            source_values = np.array([float(row[key]) if row[key].strip() else np.nan for key in field_names], dtype=np.float64)
            finite = np.isfinite(source_values)
            n = int(finite.sum())
            if n == 0 or not np.all(finite[:n]) or np.any(finite[n:]):
                raise ValueError(f"Invalid/internally missing flow data at row {i}")
            if np.any(np.diff(source_values[:n]) < 0):
                raise ValueError(f"Non-monotone hardening data at {self.flow_temperature_C[i]} C")
            self.last_measured_strain[i] = PLASTIC_STRAIN_KNOTS[n - 1]
            # Extend incomplete curves using the last available flow stress
            stress_grid[i] = np.where(finite, source_values, source_values[n - 1]) * 1e6

        if self.flow_temperature_C[-1] != 1400.0:
            raise ValueError("Flow table must terminate at the 1400 deg C cutoff")
        self._flow_grid_pa = stress_grid
        # Piecewise linear hardening slopes
        self._flow_slopes_pa = np.diff(stress_grid, axis=1) / np.diff(PLASTIC_STRAIN_KNOTS)
        # Cumulative integral of flow stress with respect to plastic strain (J/m^3)
        self._flow_integral_j_m3 = np.zeros_like(stress_grid)
        self._flow_integral_j_m3[:, 1:] = np.cumsum(
            0.5 * (stress_grid[:, :-1] + stress_grid[:, 1:])
            * np.diff(PLASTIC_STRAIN_KNOTS)[None, :],
            axis=1)

        self.nu = POISSON_RATIO
        self.t_initial_K = T_INITIAL_K
        self.t_cutoff_K = T_CUTOFF_K

    ## Elastic properties and thermal strain
    @staticmethod
    def effective_temperature(T_K):
        """Apply the mechanical temperature cutoff without modifying the thermal field."""
        T = _validate_finite_nonnegative(T_K, "Temperature in kelvin")
        # Mechanical properties remain constant above the cutoff temperature
        return _as_output(np.minimum(T, T_CUTOFF_K))

    def youngs_modulus(self, T_K):
        """Temperature-dependent Young's modulus E(T) in Pa."""
        t_C = np.asarray(self.effective_temperature(T_K)) - 273.15
        return _as_output(np.interp(t_C, self.elastic_temperature_C, self.elastic_modulus_pa))

    def alpha_secant(self, T_K):
        """Secant thermal expansion coefficient in 1/K."""
        # The tabulated coefficient is interpreted as secant alpha relative to
        # 20 deg C; this convention is not explicitly established by the source.
        # Reference for mean thermal expansion data: https://bssa.org.uk/bssa_articles/elevated-temperature-physical-properties-of-stainless-steels/
        t_C = np.asarray(self.effective_temperature(T_K)) - 273.15
        return _as_output(np.interp(t_C, self.elastic_temperature_C, self.alpha_secant_per_K))

    def thermal_strain(self, T_K):
        """Isotropic thermal strain relative to the initial temperature of 298 K."""
        t = np.asarray(self.effective_temperature(T_K))
        a = np.asarray(self.alpha_secant(t))
        a0 = float(self.alpha_secant(T_INITIAL_K))
        # Subtract the expansion at the initial temperature to obtain zero initial strain
        epsilon = a * (t - T_REF_K) - a0 * (T_INITIAL_K - T_REF_K)
        return _as_output(epsilon)

    def elastic_moduli(self, T_K):
        """Return the bulk modulus K and shear modulus G in Pa."""
        E = np.asarray(self.youngs_modulus(T_K))
        # Isotropic linear elastic moduli
        K = E / (3.0 * (1.0 - 2.0 * self.nu))
        G = E / (2.0 * (1.0 + self.nu))
        return _as_output(K), _as_output(G)

    ## Plastic flow and isotropic hardening
    def _curve_indices(self, T_K, kappa):
        """Locate the interpolation intervals in temperature and plastic strain."""
        t = np.asarray(self.effective_temperature(T_K), dtype=np.float64) - 273.15
        k = _validate_finite_nonnegative(kappa, "Accumulated plastic strain")
        t, k = np.broadcast_arrays(t, k)
        # Temperature interval and interpolation weight
        ti = np.clip(np.searchsorted(self.flow_temperature_C, t, side="right") - 1,
                     0, len(self.flow_temperature_C) - 2)
        denom_t = self.flow_temperature_C[ti + 1] - self.flow_temperature_C[ti]
        wt = np.clip((t - self.flow_temperature_C[ti]) / denom_t, 0.0, 1.0)
        # Plastic strain interval with constant flow stress beyond the final knot
        kn = np.minimum(k, PLASTIC_STRAIN_KNOTS[-1])
        ki = np.clip(np.searchsorted(PLASTIC_STRAIN_KNOTS, kn, side="right") - 1,
                     0, len(PLASTIC_STRAIN_KNOTS) - 2)
        dk = kn - PLASTIC_STRAIN_KNOTS[ki]
        return t, k, ti, wt, ki, dk

    def yield_stress(self, T_K, kappa):
        """Flow stress sigma_Y(T, kappa) in Pa."""
        _, _, ti, wt, ki, dk = self._curve_indices(T_K, kappa)
        # Interpolate along the two neighboring flow stress curves
        f0 = self._flow_grid_pa[ti, ki] + self._flow_slopes_pa[ti, ki] * dk
        f1 = self._flow_grid_pa[ti + 1, ki] + self._flow_slopes_pa[ti + 1, ki] * dk
        # Linear interpolation in temperature
        return _as_output((1.0 - wt) * f0 + wt * f1)

    def hardening_slope(self, T_K, kappa):
        """Local hardening modulus d(sigma_Y)/d(kappa) in Pa.
        The right derivative is used at tabulated knots. The hardening
        modulus is zero beyond the final plastic strain knot.
        """
        _, k, ti, wt, ki, _ = self._curve_indices(T_K, kappa)
        H = ((1.0 - wt) * self._flow_slopes_pa[ti, ki]
             + wt * self._flow_slopes_pa[ti + 1, ki])
        return _as_output(np.where(k >= PLASTIC_STRAIN_KNOTS[-1], 0.0, H))

    ## Plastic work and hardening energy
    def flow_work(self, T_K, kappa):
        """Integral of sigma_Y(T, s) from s = 0 to kappa (J/m^3)."""
        _, k, ti, wt, ki, dk = self._curve_indices(T_K, kappa)
        def primitive(row):
            # Exact integral of the piecewise linear flow stress
            val = (self._flow_integral_j_m3[row, ki]
                   + self._flow_grid_pa[row, ki] * dk
                   + 0.5 * self._flow_slopes_pa[row, ki] * dk * dk)
            # Include the constant-stress extension beyond the final knot
            return val + self._flow_grid_pa[row, -1] * np.maximum(k - PLASTIC_STRAIN_KNOTS[-1], 0.0)
        return _as_output((1.0 - wt) * primitive(ti) + wt * primitive(ti + 1))

    def plastic_work_increment(self, T_K, kappa_old, delta_gamma):
        """Plastic work over an increment delta_gamma (J/m^3).
        Includes plastic dissipation and the increment of stored hardening energy.
        """
        ko = _validate_finite_nonnegative(kappa_old, "Old plastic strain")
        dg = _validate_finite_nonnegative(delta_gamma, "Plastic multiplier")
        return _as_output(
            np.asarray(self.flow_work(T_K, ko + dg))
            - np.asarray(self.flow_work(T_K, ko))
        )

    def hardening_energy(self, T_K, kappa):
        """Stored isotropic hardening energy in J/m^3."""
        kk = _validate_finite_nonnegative(kappa, "Accumulated plastic strain")
        # Subtract the contribution from the initial yield stress
        return _as_output(
            np.asarray(self.flow_work(T_K, kk))
            - np.asarray(self.yield_stress(T_K, 0.0)) * kk)

## Material property verification
def _self_test():
    """Verify material interpolation, thermal strain and plastic work."""
    p = SS316LProperties()
    # Initial thermal strain, tabulated properties and plateau extensions
    assert abs(p.thermal_strain(298.0)) < 1e-15
    assert np.isclose(p.youngs_modulus(293.15), 195.6e9, rtol=1e-13)
    assert np.isclose(p.youngs_modulus(1900.0), 2.0e9, rtol=1e-13)
    assert np.isclose(p.alpha_secant(1673.15), 20.21e-6, rtol=1e-13)
    assert np.isclose(p.yield_stress(296.15, 0.0), 210e6, rtol=1e-13)
    assert np.isclose(p.yield_stress(296.15, 0.002), 238e6, rtol=1e-13)
    assert np.isclose(p.yield_stress(296.15, 0.4), 880e6, rtol=1e-13)
    assert np.isclose(p.yield_stress(296.15, 0.8), 880e6, rtol=1e-13)
    assert np.isclose(p.yield_stress(1673.15, 0.25), 2.7e6, rtol=1e-13)
    assert p.hardening_slope(1673.15, 0.01) == 0.0

    # Exact plastic work over the first segment of the 23 deg C flow curve
    expected = 0.5 * (210e6 + 238e6) * 0.002
    assert np.isclose(p.flow_work(296.15, 0.002), expected, rtol=1e-13)
    assert p.hardening_energy(296.15, 0.10) >= 0.0

    # Verify that the derivative of plastic work equals the flow stress
    for T in (298.0, 650.0, 1173.15, 1673.15):
        for k in (0.006, 0.035, 0.155, 0.45):
            h = 1e-6
            deriv = (p.flow_work(T, k + h) - p.flow_work(T, k - h)) / (2*h)
            np.testing.assert_allclose(deriv, p.yield_stress(T, k), rtol=1e-9, atol=0.05)

    # Consistency between scalar and vectorized evaluations
    t = np.array([298.0, 773.15, 1373.15, 1900.0])
    k = np.array([0.0, 0.008, 0.035, 0.10])
    np.testing.assert_allclose(
        p.yield_stress(t, k), [p.yield_stress(ti, ki) for ti, ki in zip(t, k)])
    print("PASS: SS316L property table, thermal strain, plateau, and work-integral tests")
    print(f"E(298 K) = {p.youngs_modulus(298.0)/1e9:.6f} GPa")
    print(f"eps_th(1400 C) = {p.thermal_strain(1673.15):.8f}")
    print(f"sigma_Y(298 K, kappa=0) = {p.yield_stress(298.0, 0.0)/1e6:.5f} MPa")
    print(f"sigma_Y(1400 C, kappa=0.05) = {p.yield_stress(1673.15, 0.05)/1e6:.5f} MPa")

if __name__ == "__main__":
    _self_test()