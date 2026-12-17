"""Scalar BPM sweep kernel used for the four device curves in Figure 4.

The production propagation uses the original Fig. 4 step counts and endpoint
projection. The reduced grid is only used for the optional software smoke run.
"""

from dataclasses import replace
import time

import numpy as np


PRIMARY_DX_NM = 2.5
WINDOW_UM = 80.0
THRESHOLD = 0.99
NOMINAL = {"spacing": 0.0, "contrast": 0.0, "wavelength": 1.55, "length": 1.0}
DESIGNS = ("target", "birobust", "reference", "joint")

def simulate(job, evaluate, base, solver, scan_axes, *, smoke=False):
    axis, design, parameter, dx_nm = job
    started = time.perf_counter()
    cfg, offset, length_scale = solver.perturbation_configuration(base, scan_axes[axis], parameter)
    nominal_steps = 8000
    steps = round((160 if smoke else nominal_steps) * length_scale)
    cfg = replace(cfg, device_length=base.device_length * length_scale,
                  transverse_step=dx_nm * 1e-9, transverse_window=WINDOW_UM * 1e-6)
    dz = cfg.device_length / steps
    t = np.linspace(0, 1, steps + 1)
    gap, half_width = evaluate(t)
    gap = gap + offset
    if not (np.all(gap > cfg.nominal_width) and np.all(abs(half_width) < cfg.nominal_width)):
        raise ValueError(f"Overlapping or nonpositive waveguide at {job}")
    midpoint_gap = float(evaluate(np.array([.5]))[0][0]) + offset
    left = np.where(t < .5, -midpoint_gap / 2, midpoint_gap / 2 - gap)
    centers = np.stack((left, left + gap))
    widths = np.stack((cfg.nominal_width + half_width, cfg.nominal_width - half_width))
    xmax = cfg.transverse_window / 2
    x = np.linspace(-xmax, xmax, round(cfg.transverse_window / cfg.transverse_step) + 1)
    if np.max(abs(centers) + widths / 2) >= xmax:
        raise ValueError(f"Waveguide outside the transverse window at {job}")
    low = np.searchsorted(x, centers - widths / 2, side="left")
    high = np.searchsorted(x, centers + widths / 2, side="right")

    def profile(node, sides=(0, 1)):
        index = np.full(x.shape, cfg.cladding_index)
        for side in sides:
            index[low[side, node]:high[side, node]] = cfg.core_index
        return index

    field = solver.fundamental_mode(profile(0, (0,)), cfg)[1].astype(complex)
    input_power = float(np.trapezoid(abs(field)**2))
    previous = profile(0)
    for node in range(1, steps + 1):
        current = profile(node)
        field = solver.fd_bpm_tbc_step(field, .5 * (previous + current), dz, cfg)
        previous = current
    target_mode = solver.fundamental_mode(profile(-1, (1,)), cfg)[1]
    target = float(abs(np.trapezoid(target_mode.conj() * field))**2 / input_power)
    window_norm = float(np.trapezoid(abs(field)**2) / input_power)
    if not (np.isfinite((target, window_norm)).all()
            and 0 <= target <= window_norm + 1e-9 and 0 <= window_norm <= 1.002):
        raise ArithmeticError(f"Invalid target power or field norm at {job}: {target}, {window_norm}")
    return dict(axis=axis, design=design, parameter=parameter, dx_nm=dx_nm, dz_um=dz * 1e6,
                steps=steps, target=target, window_norm=window_norm,
                seconds=time.perf_counter() - started)
