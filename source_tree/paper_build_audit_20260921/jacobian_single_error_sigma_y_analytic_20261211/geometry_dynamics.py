"""Build the PINN Hamiltonian from the same interpolated geometry as Fig. 4."""

from __future__ import annotations

import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
ROOT = AUDIT.parent / "two_level_flip_robust"
GEOMETRY = HERE / "phase_aware_pinn_20261103"
sys.path[:0] = [str(path) for path in (
    GEOMETRY / "loss_aligned_20261103" / "src", GEOMETRY / "src", HERE,
    ROOT, ROOT / "waveguide_parameter_robustness", AUDIT / "sigma_y_birobust_pinn_20261203",
)]
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "matplotlib_cache"))

import torch

from analytic_geometry import AnalyticGeometryLayer
from geometry_layer import DECAY, LENGTH, MEAN_WIDTH, OFFSET, REFERENCE_D, REFERENCE_KAPPA, WIDTH_G
from matlab_aligned_torch_bpm import pchip_midpoint_resample
import run_four_output_residual as nominal
import run_four_output_robust_100k as original
import two_level_symmetric_robust as core


TABLE_POINTS = original.EXPORT_POINTS


def derivative(value, coordinate, *, scale=1.0):
    return torch.autograd.grad(value.sum(), coordinate, create_graph=True)[0] / scale


def midpoint_coordinate(config):
    return ((torch.arange(TABLE_POINTS) + 0.5) * config.T / TABLE_POINTS).reshape(-1, 1)


def interpolated_controls(omega, delta, xi):
    return tuple(pchip_midpoint_resample(value.flatten(), xi) for value in (omega, delta))


class Waveguide(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = AnalyticGeometryLayer()

    def forward(self, omega, delta, xi):
        real_anchor = omega.detach()
        if not bool(torch.isfinite(real_anchor).all() and (real_anchor > 0).all()):
            raise ValueError("Mapped controls require positive, finite real coupling on the export grid")
        center_gap = REFERENCE_D - torch.log(real_anchor / (2 * LENGTH * REFERENCE_KAPPA)) / DECAY
        half_width = (delta.detach() / (2 * LENGTH) + OFFSET) / WIDTH_G
        if not bool(torch.isfinite(half_width).all() and (half_width.abs() < MEAN_WIDTH).all()
                    and (center_gap > MEAN_WIDTH).all()):
            raise ValueError("The export grid contains a nonpositive waveguide width or edge gap")
        k, detuning = interpolated_controls(omega, delta, xi)
        # Taking the derivative of the interpolant makes both terminal clamps
        # and the interior interpolation identical to the BPM input geometry.
        distance = REFERENCE_D - torch.log(k / (2 * LENGTH * REFERENCE_KAPPA)) / DECAY
        half_width = (detuning / (2 * LENGTH) + OFFSET) / WIDTH_G
        return self.layer.from_geometry(distance, half_width, derivative(distance, xi),
                                        derivative(half_width, xi), xi)


def dynamics(fields, theta_prime, beta_prime, real, detuning, imaginary, form):
    theta, beta = fields["theta"], fields["beta"]
    sin_theta, cos_theta = torch.sin(theta), torch.cos(theta)
    transverse_along = real * torch.cos(beta) - imaginary * torch.sin(beta)
    transverse_across = real * torch.sin(beta) + imaginary * torch.cos(beta)
    r_theta = theta_prime + transverse_across
    # These are the off-diagonal and diagonal projections of the same spinor
    # equation in the invariant basis. Their pointwise forms have no pole.
    r_beta_regular = (beta_prime - detuning) * sin_theta + transverse_along * cos_theta
    gamma_regular = (beta_prime - detuning) * cos_theta - transverse_along * sin_theta
    if form == "angular":
        r_beta = beta_prime - detuning + transverse_along * cos_theta / sin_theta
        gamma_prime = -transverse_along / sin_theta
    elif form == "regular":
        r_beta = r_beta_regular
        gamma_prime = gamma_regular
    else:
        raise ValueError(f"Unknown residual form: {form}")
    return dict(theta=r_theta, beta=r_beta, gamma_prime=gamma_prime,
                beta_regular=r_beta_regular, gamma_regular=gamma_regular)


def evaluate(model, waveguide, s, config, form):
    size = len(s)
    # A joint evaluation reuses the original hard construction and area
    # normalizer for both the collocation and physical export grids.
    joint = nominal.build(model, torch.cat((s, midpoint_coordinate(config))), config)
    fields = {key: joint[key][:size] for key in ("theta", "beta", "omega", "delta", "t_phys")}
    fields["scale"] = joint["scale"]
    export_omega, export_delta = (joint[name][size:] for name in ("omega", "delta"))
    projected = waveguide(config.tf * export_omega, config.tf * export_delta, s / config.T)
    real = projected["kx"] / config.tf
    detuning = projected["Delta"] / config.tf
    imaginary = projected["ky"] / config.tf
    theta_prime = derivative(fields["theta"], s, scale=fields["scale"])
    beta_prime = derivative(fields["beta"], s, scale=fields["scale"])
    residuals = dynamics(fields, theta_prime, beta_prime, real, detuning, imaginary, form)
    gamma = core.integrate_gamma_trapz(fields["t_phys"], residuals["gamma_prime"], gamma0=0.0)
    return fields, residuals, gamma, projected, theta_prime, beta_prime


def residual_loss(residual, use_huber):
    square = residual.square()
    if not use_huber:
        return square.mean() + square.max()
    huber = core._huber(residual, 1.0e-3)
    scale = square.mean().detach() / (huber.mean().detach() + 1e-12)
    return scale * (huber.mean() + huber.max())


def objective(model, waveguide, s, config, form):
    fields, residuals, gamma, _, theta_prime, _ = evaluate(model, waveguide, s, config, form)
    theta = fields["theta"]
    omega, delta = fields["omega"], fields["delta"]
    dyn = config.lambda_dynamics * (
        5.0 * residual_loss(residuals["theta"], config.use_huber)
        + residual_loss(residuals["beta"], config.use_huber)
    )
    q_detuning = core.detuning_error(fields["t_phys"], theta, gamma, tT=config.tf)
    q_coupling = core.labi_error_theta(theta, gamma)
    robust = config.lambda_robust_detuning * q_detuning + config.lambda_robust_rabi * q_coupling
    # Reuse the paper's penalties on the geometry-generating controls, whose
    # curvature is smooth even where PCHIP changes its second derivative.
    delta_prime = derivative(delta, s, scale=fields["scale"])
    omega_prime = derivative(omega, s, scale=fields["scale"])
    delta_dd = derivative(delta_prime, s, scale=fields["scale"])
    omega_dd = derivative(omega_prime, s, scale=fields["scale"])
    reg = (
        1e6 * torch.relu(-theta_prime).square().mean()
        + 1e7 * (torch.relu(-theta).mean() + torch.relu(theta - torch.pi).mean())
        + config.lambda_delta_dd * delta_dd.square().mean()
        + config.lambda_delta_max * delta.abs().max()
        + config.lambda_rabi_curvature * omega_dd.square().mean()
        + config.lambda_l2 * sum(p.square().sum() for p in model.parameters())
    )
    return dict(total=dyn + robust + reg, dynamics=dyn, robustness=robust,
                regularization=reg, q_detuning=q_detuning, q_coupling=q_coupling)
