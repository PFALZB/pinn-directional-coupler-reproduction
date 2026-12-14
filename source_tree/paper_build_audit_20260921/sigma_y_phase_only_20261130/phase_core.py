"""
Hybrid symmetric PINN for two-level population inversion.

theta and Delta exploit symmetry (enforced by evaluating NN at s AND T-s):
    theta(tf-t) = pi - theta(t)   (central symmetry, exact by construction)
    Delta(tf-t) = -Delta(t)       (antisymmetric, exact by construction)

Omega and beta are free on the full domain [0, tf]:
    Omega(0) = Omega(tf) = 0      (mask enforced)
    beta(0) = beta(tf) = -pi/2    (mask enforced)
    No midpoint constraints -- full NN freedom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover
    plt = None

torch.set_default_dtype(torch.float64)
RobustKind = Literal["detuning", "rabi", "both"]
ControlFamily = Literal[
    "symmetric", "area_matched", "area_matched_invariant", "area_matched_four_output"
]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    T: float = 2.0          # computational domain length (full)
    tf: float = 2.0         # physical total time
    omega_max: float = float(torch.pi)       # Omega scale
    Delta_scale: float = float(3 * torch.pi) # Delta scale
    control_family: ControlFamily = "symmetric"
    rabi_area_target: float | None = None
    area_quadrature_points: int = 1200
    delta_endpoint: float = float(2 * torch.pi)
    num_epochs: int = 6000
    num_points: int = 1024
    lr: float = 1e-4
    lambda_energy: float = 0.0
    lambda_dynamics: float = 100.0
    lambda_l2: float = 1e-6
    print_interval: int = 100
    clip_norm: float = 1.0
    device: str = "cpu"
    use_huber: bool = True
    delta0: float = 1e-2      # initial huber delta
    delta1: float = 1e-3      # final huber delta
    anneal: str = "loglin"
    early_stopping_patience: int = 500
    early_stopping_min_delta: float = 1e-8
    adaptive_balance: bool = True
    balance_ema: float = 0.95
    balance_min: float = 0.2
    balance_max: float = 5.0
    beta_winding: float = 0.0
    lambda_robust_detuning: float = 1000.0
    lambda_robust_rabi: float = 100000.0
    lambda_delta_dd: float = 1.0          # penalty on Delta''
    lambda_delta_max: float = 1.0         # penalty on max|Delta|
    lambda_rabi_smooth: float = 0.0       # penalty on dOmega/dt
    lambda_rabi_curvature: float = 0.0    # penalty on d^2Omega/dt^2
    lambda_rabi_negative: float = 0.0     # soft lower-bound penalty only
    lambda_terminal_fidelity: float = 0.0
    terminal_fidelity_points: int = 128
    sta_tf_detuning: float = 60.6 / 25
    sta_tf_rabi: float = 48.8 / 25


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class PINN(nn.Module):
    """4-output network: u_theta, u_delta, u_omega, u_beta."""

    def __init__(self, input_dim=1, output_dim=4, hidden_layers=5, neurons=120):
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        self.hidden_layers.append(nn.Linear(input_dim, neurons))
        for _ in range(hidden_layers - 1):
            self.hidden_layers.append(nn.Linear(neurons, neurons))
        self.output_layer = nn.Linear(neurons, output_dim)

    def forward(self, t):
        x = t
        for layer in self.hidden_layers:
            x = torch.tanh(layer(x))
        return self.output_layer(x)


def init_near_zero_output(model: nn.Module, std: float = 1e-3):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    last_linear = None
    for sub in model.modules():
        if isinstance(sub, nn.Linear):
            last_linear = sub
    if last_linear is not None:
        nn.init.normal_(last_linear.weight, mean=0.0, std=std)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def smoothstep_quintic(tau: torch.Tensor) -> torch.Tensor:
    tau = torch.clamp(tau, 0.0, 1.0)
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)


def time_sample_stratified(
    T, num_points=512, *, jitter=0.0, requires_grad=True,
    device=None, dtype=torch.float64, generator=None,
    include_endpoints=False, sort=False, edge_margin=1e-3, cell_margin=0.0,
):
    assert T > 0 and num_points >= 1 and 0.0 <= jitter <= 1.0
    assert 0.0 <= cell_margin < 0.5
    assert 0.0 <= edge_margin < T / 2
    device = device or torch.device("cpu")
    T_eff = T - 2.0 * edge_margin
    dt = T_eff / num_points
    i = torch.arange(num_points, device=device, dtype=dtype)
    if jitter == 1.0:
        u_raw = torch.rand(num_points, device=device, dtype=dtype, generator=generator)
    elif jitter == 0.0:
        u_raw = torch.full((num_points,), 0.5, device=device, dtype=dtype)
    else:
        u_raw = (1 - jitter) * 0.5 + jitter * torch.rand(num_points, device=device, dtype=dtype, generator=generator)
    u = cell_margin + (1.0 - 2.0 * cell_margin) * u_raw
    t = edge_margin + (i + u) * dt
    if sort:
        t, _ = torch.sort(t)
    t = t.view(-1, 1)
    if requires_grad:
        t.requires_grad_(True)
    return t


# ---------------------------------------------------------------------------
# Ansatz: build functions on full domain with hybrid symmetry
# ---------------------------------------------------------------------------
def build_functions(
    model, s, T, tf, omega_max, Delta_scale, *,
    control_family: ControlFamily = "symmetric",
    rabi_area_target: float | None = None,
    area_quadrature_points: int = 1200,
    delta_endpoint: float | None = None,
):
    """
    Build theta, omega, delta, beta on the full domain [0, tf].

    ``symmetric`` preserves the historical partially symmetry-constrained
    family. ``area_matched`` has no reflection constraint: it uses the same
    affine detuning endpoints as the linear family and an exactly zero-area
    masked Rabi correction. Its analytic base is endpoint-compatible with the
    invariant equations, and its normalization is evaluated on a fixed uniform
    quadrature grid, independent of the stochastic collocation batch.
    """
    if control_family == "area_matched_invariant" and not s.requires_grad:
        # Exact inverse construction needs time derivatives even during control
        # export and diagnostics, where callers normally do not request them.
        s = s.detach().clone().requires_grad_(True)

    tau = s / T                          # tau in [0, 1]
    scale = tf / T                       # ds -> dt_phys
    t_phys = s * scale                   # physical time in [0, tf]

    raw = model(s)                       # (N, 4)

    u_theta   = raw[:, 0:1]
    u_delta   = raw[:, 1:2]
    u_omega   = raw[:, 2:3]
    u_beta    = raw[:, 3:4]

    # mask with zero value AND zero derivative at both endpoints
    # normalized to peak=1 at tau=0.5
    mask2 = 16.0 * tau**2 * (1.0 - tau) ** 2

    # --- theta: central symmetry theta(tf-t) = pi - theta(t) ---
    # smoothstep_quintic has theta'(0)=theta'(tf)=0 (quintic, first two derivs vanish)
    # mask2 correction also has zero derivative at endpoints
    # -> theta'(0)=0 satisfies eq(1): theta'=−Omega*sin(beta), since Omega(0)=0
    if control_family == "symmetric":
        raw_m = model(T - s)
        u_theta_m = raw_m[:, 0:1]
        u_delta_m = raw_m[:, 1:2]
        theta = (
            math.pi * smoothstep_quintic(tau)
            + 2.0 * math.pi * mask2 * (u_theta - u_theta_m)
        )
    elif control_family == "area_matched":
        if rabi_area_target is None:
            rabi_area_target = math.pi * tf
        if delta_endpoint is None:
            delta_endpoint = 2.0 * math.pi

        # smoothstep_quintic begins as tau**3.  Retaining that leading order
        # fixes the endpoint limits of the invariant equations, so the learned
        # correction starts at fourth order.
        theta_mask = 256.0 * tau**4 * (1.0 - tau) ** 4
        theta = (
            math.pi * smoothstep_quintic(tau)
            + 2.0 * math.pi * theta_mask * u_theta
        )
        delta = delta_endpoint * (2.0 * tau - 1.0) + Delta_scale * mask2 * u_delta
        # The base pulse has the target area, vanishes at both endpoints, and
        # begins with theta_dot for beta(0)=-pi/2.  The additional area is in
        # a higher-order bump, so it cannot spoil endpoint compatibility.
        theta_base_dot = math.pi / tf * 30.0 * tau**2 * (1.0 - tau) ** 2
        area_extra_bump = 140.0 * tau**3 * (1.0 - tau) ** 3
        if area_quadrature_points < 2:
            raise ValueError("area_quadrature_points must be at least two")
        area_s = (
            (torch.arange(
                area_quadrature_points, device=s.device, dtype=s.dtype
            ) + 0.5)
            * (T / area_quadrature_points)
        ).view(-1, 1)
        area_tau = area_s / T
        area_mask = 64.0 * area_tau**3 * (1.0 - area_tau) ** 3
        area_theta_base_dot = (
            math.pi / tf * 30.0 * area_tau**2 * (1.0 - area_tau) ** 2
        )
        area_extra = 140.0 * area_tau**3 * (1.0 - area_tau) ** 3
        base_area = tf * area_theta_base_dot.mean()
        extra_area = tf * area_extra.mean()
        extra_amplitude = (rabi_area_target - base_area) / extra_area
        omega_base = theta_base_dot + extra_amplitude * area_extra_bump
        area_u_omega = model(area_s)[:, 2:3]
        weighted_mean = (area_mask * area_u_omega).mean() / area_mask.mean()
        zero_area_correction = (
            omega_max * 64.0 * tau**3 * (1.0 - tau) ** 3
            * (u_omega - weighted_mean)
        )
        omega = omega_base + zero_area_correction
    elif control_family == "area_matched_four_output":
        if rabi_area_target is None:
            rabi_area_target = math.pi * tf
        if delta_endpoint is None:
            delta_endpoint = 2.0 * math.pi
        if rabi_area_target <= math.pi:
            raise ValueError("positive area-matched four-output control requires area > pi")
        if area_quadrature_points < 2:
            raise ValueError("area_quadrature_points must be at least two")

        # theta starts cubically at either pole. Its learned part starts at
        # fourth order, preserving the l'Hopital endpoint limits.
        theta_mask = 256.0 * tau**4 * (1.0 - tau) ** 4
        theta = math.pi * smoothstep_quintic(tau) + 2.0 * math.pi * theta_mask * u_theta

        # Only Delta's endpoint VALUES are prescribed. A first-order mask
        # leaves its two endpoint derivatives free to be learned.
        delta = (
            delta_endpoint * (2.0 * tau - 1.0)
            + Delta_scale * tau * (1.0 - tau) * u_delta
        )

        # Omega has the required quadratic leading order and positive shape.
        # Normalize on the same fixed midpoint grid used for control export.
        theta_base_dot = math.pi / tf * 30.0 * tau**2 * (1.0 - tau) ** 2
        free_shape = 140.0 * tau**3 * (1.0 - tau) ** 3 * F.softplus(u_omega)
        area_s = (
            (torch.arange(area_quadrature_points, device=s.device, dtype=s.dtype) + 0.5)
            * (T / area_quadrature_points)
        ).view(-1, 1)
        area_tau = area_s / T
        area_theta_base_dot = (
            math.pi / tf * 30.0 * area_tau**2 * (1.0 - area_tau) ** 2
        )
        area_free_shape = (
            140.0 * area_tau**3 * (1.0 - area_tau) ** 3
            * F.softplus(model(area_s)[:, 2:3])
        )
        base_area = tf * area_theta_base_dot.mean()
        free_area = tf * area_free_shape.mean()
        omega = theta_base_dot + (rabi_area_target - base_area) * free_shape / free_area

        # For a cubic pole, beta' = Delta/4 at each endpoint. The learned
        # correction starts at second order and does not change these slopes.
        beta = (
            -math.pi / 2.0
            - delta_endpoint * tf / 4.0 * tau * (1.0 - tau)
            + mask2 * u_beta
        )
    elif control_family == "area_matched_invariant":
        if rabi_area_target is None:
            rabi_area_target = math.pi * tf
        if delta_endpoint is None:
            delta_endpoint = 2.0 * math.pi
        if area_quadrature_points < 2:
            raise ValueError("area_quadrature_points must be at least two")

        # theta~tau**3 is retained explicitly.  Its learned correction begins
        # at fourth order, so the l'Hopital endpoint conditions are unchanged.
        theta_mask = 256.0 * tau**4 * (1.0 - tau) ** 4
        theta = (
            math.pi * smoothstep_quintic(tau)
            + 2.0 * math.pi * theta_mask * u_theta
        )

        def physical_derivative(value, coordinate):
            value_s = torch.autograd.grad(
                value, coordinate, grad_outputs=torch.ones_like(value),
                create_graph=True,
            )[0]
            return value_s / scale

        theta_dt = physical_derivative(theta, s)

        # q=-1/sin(beta) is at least one.  Thus Omega=q*theta_dot obeys
        # theta_dot=-Omega*sin(beta) identically.  The edge term has the
        # coefficient implied by beta_dot=Delta/4 for the p=3 pole.
        edge_coefficient = 0.5 * (tf * delta_endpoint / 4.0) ** 2
        r_edge = edge_coefficient * tau**2 * (1.0 - tau) ** 2
        r_free = 64.0 * tau**3 * (1.0 - tau) ** 3 * F.softplus(u_delta)

        area_s = (
            (torch.arange(
                area_quadrature_points, device=s.device, dtype=s.dtype
            ) + 0.5)
            * (T / area_quadrature_points)
        ).view(-1, 1).requires_grad_(True)
        area_tau = area_s / T
        area_raw = model(area_s)
        area_theta_mask = 256.0 * area_tau**4 * (1.0 - area_tau) ** 4
        area_theta = (
            math.pi * smoothstep_quintic(area_tau)
            + 2.0 * math.pi * area_theta_mask * area_raw[:, 0:1]
        )
        area_theta_dt = physical_derivative(area_theta, area_s)
        area_r_edge = edge_coefficient * area_tau**2 * (1.0 - area_tau) ** 2
        area_r_free = (
            64.0 * area_tau**3 * (1.0 - area_tau) ** 3
            * F.softplus(area_raw[:, 1:2])
        )
        base_area = tf * area_theta_dt.mean()
        edge_area = tf * (area_r_edge * area_theta_dt).mean()
        free_area = tf * (area_r_free * area_theta_dt).mean()
        free_amplitude = (rabi_area_target - base_area - edge_area) / free_area
        q = 1.0 + r_edge + free_amplitude * r_free
        omega = q * theta_dt
        beta = -math.pi + torch.asin(1.0 / q)
        beta_dt = physical_derivative(beta, s)
        delta = beta_dt + omega * torch.cos(beta) * torch.cos(theta) / torch.sin(theta)
    else:
        raise ValueError(f"unsupported control family: {control_family}")

    # --- delta: antisymmetric Delta(tf-t) = -Delta(t) ---
    # mask2 ensures Delta(0)=Delta(tf)=0 and Delta'(0)=Delta'(tf)=0
    if control_family == "symmetric":
        delta = Delta_scale * 2.0 * mask2 * (u_delta - u_delta_m)

    # --- omega: full domain, Omega(0)=Omega(tf)=0, Omega'(0)=Omega'(tf)=0 ---
    if control_family == "symmetric":
        omega = omega_max * mask2 * (1.0 + u_omega)

    # --- beta: full domain, beta(0)=beta(tf)=-pi/2, beta'(0)=beta'(tf)=0 ---
    # beta'(0)=0 satisfies eq(2): beta'=−Omega*cos(beta)*cot(theta)+Delta,
    # since Omega(0)=0 and Delta(0)=0
    if control_family == "area_matched":
        # For theta~t**3 and Omega~t**2, l'Hopital's rule applied to the exact
        # invariant equation gives beta_dot=Delta/4 at either endpoint.
        beta = (
            -math.pi / 2.0
            - delta_endpoint * tf / 4.0 * tau * (1.0 - tau)
            + mask2 * u_beta
        )
    elif control_family in ("area_matched_invariant", "area_matched_four_output"):
        pass
    else:
        beta = -math.pi / 2.0 + mask2 * u_beta

    return {
        "theta": theta,
        "omega": omega,
        "delta": delta,
        "beta": beta,
        "tau": tau,
        "t_phys": t_phys,
        "scale": scale,
        "s": s,
    }


# ---------------------------------------------------------------------------
# Mirror extension
# ---------------------------------------------------------------------------
def mirror_extend(t_half, vals, tf):
    """
    Extend half-domain [0, tf/2] values to full domain [0, tf].

    vals: dict with keys theta, omega, delta, beta, gamma
    Returns new dict with full-domain tensors.
    """
    # flip = reverse the time ordering (mirror about midpoint)
    t_mirror = tf - t_half.flip(0)

    full = {}
    full["t_phys"] = torch.cat([t_half, t_mirror], dim=0)
    full["theta"] = torch.cat([vals["theta"], math.pi - vals["theta"].flip(0)], dim=0)
    full["omega"] = torch.cat([vals["omega"], vals["omega"].flip(0)], dim=0)
    full["delta"] = torch.cat([vals["delta"], -vals["delta"].flip(0)], dim=0)
    full["beta"] = torch.cat([vals["beta"], vals["beta"].flip(0)], dim=0)
    if "gamma" in vals:
        gamma_half = vals["gamma"]
        gamma_mid = gamma_half.flip(0)[:1]  # gamma at midpoint
        full["gamma"] = torch.cat(
            [gamma_half, 2.0 * gamma_mid - gamma_half.flip(0)], dim=0
        )
    return full


# ---------------------------------------------------------------------------
# Gamma computation
# ---------------------------------------------------------------------------
def gamma_rhs_smooth(theta, beta, omega, eps_sin=1e-3):
    """gamma_dot = -Omega * cos(beta) / sin(theta), smoothed near sin(theta)=0."""
    sin_th = torch.sin(theta)
    cos_be = torch.cos(beta)
    raw = -omega * cos_be / (sin_th + 1e-12)
    w = (sin_th.abs() / eps_sin).clamp(0.0, 1.0)
    w = w * w
    return w * raw


def gamma_rhs_interior(theta, beta, omega):
    """Evaluate the invariant phase equation at strictly interior points."""

    return -omega * torch.cos(beta) / torch.sin(theta)


def transverse_quadratures(omega, beta, omega_y):
    """Products with beta+phi for upper-right coupling omega+i*omega_y."""
    sin_beta, cos_beta = torch.sin(beta), torch.cos(beta)
    return omega * sin_beta + omega_y * cos_beta, omega * cos_beta - omega_y * sin_beta


def integrate_gamma_trapz(t_phys, gamma_dot, gamma0):
    t = t_phys.view(-1)
    g = gamma_dot.view(-1)
    t_sorted, idx = torch.sort(t)
    g_sorted = g[idx]
    dt = t_sorted[1:] - t_sorted[:-1]
    g_mid = 0.5 * (g_sorted[1:] + g_sorted[:-1])
    gamma_sorted = torch.zeros_like(t_sorted)
    gamma_sorted[0] = torch.as_tensor(gamma0, dtype=t_sorted.dtype, device=t_sorted.device)
    gamma_sorted[1:] = gamma_sorted[0] + torch.cumsum(g_mid * dt, dim=0)
    gamma = torch.zeros_like(gamma_sorted)
    gamma[idx] = gamma_sorted
    return gamma.view(-1, 1)


# ---------------------------------------------------------------------------
# Robustness integrals (operate on full domain)
# ---------------------------------------------------------------------------
def detuning_error(t, theta, gamma, tT):
    t = t.view(-1)
    theta = theta.view(-1)
    gamma = gamma.view(-1)
    order = torch.argsort(t)
    t = t[order]; theta = theta[order]; gamma = gamma[order]
    f = torch.exp(1j * gamma) * torch.sin(theta)
    zero_f = torch.zeros(1, dtype=f.dtype, device=f.device)
    t_pad = torch.cat([t.new_tensor([0.0]), t, t.new_tensor([tT])], dim=0)
    f_pad = torch.cat([zero_f, f, zero_f], dim=0)
    dt = t_pad[1:] - t_pad[:-1]
    I = (0.5 * (f_pad[:-1] + f_pad[1:]) * dt).sum()
    return I.real**2 + I.imag**2


def labi_error_theta(theta, gamma):
    theta = theta.view(-1)
    gamma = gamma.view(-1)
    f = torch.exp(1j * gamma) * torch.sin(theta) ** 2
    zero_f = torch.zeros(1, dtype=f.dtype, device=f.device)
    theta0 = torch.zeros(1, dtype=theta.dtype, device=theta.device)
    thetaT = torch.full((1,), torch.pi, dtype=theta.dtype, device=theta.device)
    f_pad = torch.cat([zero_f, f, zero_f], dim=0)
    theta_pad = torch.cat([theta0, theta, thetaT], dim=0)
    dtheta = theta_pad[1:] - theta_pad[:-1]
    I = (0.5 * (f_pad[:-1] + f_pad[1:]) * dtheta).sum()
    return I.real**2 + I.imag**2


def terminal_infidelity_piecewise_constant(
    model, T, *, tf, omega_max, Delta_scale, control_family,
    rabi_area_target, area_quadrature_points, delta_endpoint, num_steps,
):
    """Differentiably propagate the fixed-grid control and return 1-F.

    This is a training anchor, not a replacement for the invariant residual.
    The same midpoint convention is used by exported-control validation.
    """

    if num_steps < 2:
        raise ValueError("terminal_fidelity_points must be at least two")
    s = (
        (torch.arange(num_steps, device=T.device, dtype=T.dtype) + 0.5)
        * (T / num_steps)
    ).view(-1, 1)
    fns = build_functions(
        model, s, T, tf, omega_max, Delta_scale,
        control_family=control_family,
        rabi_area_target=rabi_area_target,
        area_quadrature_points=area_quadrature_points,
        delta_endpoint=delta_endpoint,
    )
    omega = fns["omega"].view(-1)
    delta = fns["delta"].view(-1)
    dt = tf / num_steps
    one = torch.ones((), dtype=torch.complex128, device=T.device)
    zero = torch.zeros((), dtype=torch.complex128, device=T.device)
    amp_0, amp_1 = one, zero
    for omega_k, delta_k in zip(omega, delta):
        eigenvalue = 0.5 * torch.sqrt(omega_k**2 + delta_k**2)
        cosine = torch.cos(eigenvalue * dt)
        sine_over_eigenvalue = torch.sin(eigenvalue * dt) / eigenvalue
        h_0 = 0.5 * (delta_k * amp_0 + omega_k * amp_1)
        h_1 = 0.5 * (omega_k * amp_0 - delta_k * amp_1)
        amp_0_next = cosine * amp_0 - 1j * sine_over_eigenvalue * h_0
        amp_1_next = cosine * amp_1 - 1j * sine_over_eigenvalue * h_1
        amp_0, amp_1 = amp_0_next, amp_1_next
    return 1.0 - torch.abs(amp_1).pow(2)


# ---------------------------------------------------------------------------
# Huber helper
# ---------------------------------------------------------------------------
def _huber(x, delta):
    ax = x.abs()
    return torch.where(ax < delta, 0.5 * x * x, delta * (ax - 0.5 * delta))


# ---------------------------------------------------------------------------
# Balanced dynamics loss
# ---------------------------------------------------------------------------
def _balanced_dyn_loss(L_theta, L_beta, *, lambda_dynamics, base_theta, base_beta, state, config: TrainConfig):
    if not config.adaptive_balance:
        dyn_loss = lambda_dynamics * (base_theta * L_theta + base_beta * L_beta)
        return dyn_loss, base_theta, base_beta
    theta_val = float(L_theta.detach().cpu())
    beta_val = float(L_beta.detach().cpu())
    eps = 1e-12
    if "theta_ema" not in state:
        state["theta_ema"] = theta_val
        state["beta_ema"] = beta_val
    else:
        state["theta_ema"] = config.balance_ema * state["theta_ema"] + (1.0 - config.balance_ema) * theta_val
        state["beta_ema"] = config.balance_ema * state["beta_ema"] + (1.0 - config.balance_ema) * beta_val
    theta_ema = max(state["theta_ema"], eps)
    beta_ema = max(state["beta_ema"], eps)
    geom = math.sqrt(theta_ema * beta_ema)
    theta_scale = min(max(geom / theta_ema, config.balance_min), config.balance_max)
    beta_scale = min(max(geom / beta_ema, config.balance_min), config.balance_max)
    theta_weight = base_theta * theta_scale
    beta_weight = base_beta * beta_scale
    dyn_loss = lambda_dynamics * (theta_weight * L_theta + beta_weight * L_beta)
    return dyn_loss, theta_weight, beta_weight


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------
def loss_function(
    model, T, t_samples, *,
    robust_kind: RobustKind,
    tf=2.0, omega_max=float(torch.pi), Delta_scale=float(3 * torch.pi),
    control_family: ControlFamily = "symmetric", rabi_area_target: float | None = None,
    area_quadrature_points: int = 1200,
    delta_endpoint: float | None = None,
    lambda_dynamics=100.0, lambda_energy=0.0,
    lambda_theta=5.0, lambda_beta=1.0, lambda_l2=1e-6,
    use_huber=True, huber_delta_theta=1e-2, huber_delta_beta=1e-2,
    theta_eps=1e-3, gamma0=0.0,
    lambda_robust_detuning=1000.0, lambda_robust_rabi=100000.0,
    lambda_delta_dd=1.0, lambda_delta_max=1.0,
    lambda_rabi_smooth=0.0, lambda_rabi_curvature=0.0,
    lambda_rabi_negative=0.0,
    lambda_terminal_fidelity=0.0, terminal_fidelity_points=128,
    transverse_y=None,
):
    """
    Full-domain loss. theta/delta symmetry is baked into build_functions.
    """
    s = t_samples.view(-1, 1).detach().requires_grad_(True)

    fns = build_functions(
        model, s, T, tf, omega_max, Delta_scale,
        control_family=control_family,
        rabi_area_target=rabi_area_target,
        area_quadrature_points=area_quadrature_points,
        delta_endpoint=delta_endpoint,
    )
    theta  = fns["theta"]
    omega  = fns["omega"]
    delta  = fns["delta"]
    beta   = fns["beta"]
    t_phys = fns["t_phys"]
    scale  = fns["scale"]

    # --- derivatives via autograd (d/dt_phys) ---
    def d_dt(x):
        dx_ds = torch.autograd.grad(x, s, grad_outputs=torch.ones_like(x), create_graph=True)[0]
        return dx_ds / scale

    theta_dt = d_dt(theta)
    beta_dt  = d_dt(beta)
    if transverse_y is None:
        coupling_sin = omega * torch.sin(beta)
        coupling_cos = omega * torch.cos(beta)
        omega_dt = delta_dt = None
    else:
        if control_family != "area_matched_four_output":
            raise ValueError("The moving-basis term is implemented for the four-output family")
        omega_dt, delta_dt = d_dt(omega), d_dt(delta)
        omega_y = transverse_y(fns, omega_dt, delta_dt)
        coupling_sin, coupling_cos = transverse_quadratures(omega, beta, omega_y)

    # --- gamma on full domain ---
    if control_family in ("area_matched", "area_matched_invariant", "area_matched_four_output"):
        gamma_rhs_val = -coupling_cos / torch.sin(theta)
    else:
        gamma_rhs_val = gamma_rhs_smooth(theta, beta, omega, eps_sin=theta_eps)
    gamma = integrate_gamma_trapz(t_phys, gamma_rhs_val, gamma0=gamma0)
    gamma_dt = d_dt(gamma)

    # --- dynamics residuals (full domain) ---
    sin_th = torch.sin(theta)
    cos_th = torch.cos(theta)
    theta_rhs = -coupling_sin
    res_theta = theta_dt - theta_rhs
    cot_term_raw = coupling_cos * cos_th / (sin_th + 1e-12)
    if control_family in ("area_matched", "area_matched_invariant", "area_matched_four_output"):
        # Collocation points are strictly interior.  Keep the finite physical
        # l'Hopital limit of Omega*cos(beta)/tan(theta), rather than masking it.
        res_beta = beta_dt + coupling_cos * cos_th / sin_th - delta
    else:
        w_sin = (sin_th.abs() / theta_eps).clamp(0.0, 1.0)
        w_sin = w_sin * w_sin
        res_beta = beta_dt + w_sin * cot_term_raw - delta
    res_gamma = gamma_dt - gamma_rhs_val

    if use_huber:
        h_theta = _huber(res_theta, huber_delta_theta).mean()
        h_beta = _huber(res_beta, huber_delta_beta).mean()
        scale_theta = (res_theta**2).mean().detach() / (h_theta.detach() + 1e-12)
        scale_beta = (res_beta**2).mean().detach() / (h_beta.detach() + 1e-12)
        L_theta = scale_theta * (h_theta + _huber(res_theta, huber_delta_theta).max())
        L_beta = scale_beta * (h_beta + _huber(res_beta, huber_delta_beta).max())
    else:
        L_theta = (res_theta**2).mean() + (res_theta**2).max()
        L_beta = (res_beta**2).mean() + (res_beta**2).max()

    L_gamma = (res_gamma**2).mean()

    dyn_loss = lambda_dynamics * (lambda_theta * L_theta + lambda_beta * L_beta)

    # --- penalties ---
    # theta monotonicity (theta_dt >= 0 over the full domain)
    lambda_mono = 1000000.0
    L_mono = lambda_mono * torch.relu(-theta_dt).pow(2).mean()
    # theta bounds
    pen_bound = torch.relu(-theta).mean() * 1e7 + torch.relu(theta - math.pi).mean() * 1e7

    # Delta second derivative penalty
    if delta_dt is None:
        delta_dt = d_dt(delta)
    delta_ddt = d_dt(delta_dt)
    L_delta_dd = lambda_delta_dd * (delta_ddt**2).mean()
    # Delta max penalty
    L_delta_max = lambda_delta_max * delta.abs().max()

    # The area-matched family has no hard upper bound on Omega. These terms
    # are disabled in the first exploratory run and are not evaluated unless
    # a later bandwidth or non-negativity study explicitly enables them.
    zero_loss = torch.zeros((), dtype=omega.dtype, device=omega.device)
    L_omega_smooth = zero_loss
    if lambda_rabi_smooth:
        L_omega_smooth = lambda_rabi_smooth * (d_dt(omega)**2).mean()
    L_omega_curvature = zero_loss
    if lambda_rabi_curvature:
        if omega_dt is None:
            omega_dt = d_dt(omega)
        omega_ddt = d_dt(omega_dt)
        L_omega_curvature = lambda_rabi_curvature * (omega_ddt**2).mean()
    L_omega_negative = zero_loss
    if lambda_rabi_negative:
        L_omega_negative = lambda_rabi_negative * torch.relu(-omega).pow(2).mean()

    L_terminal = zero_loss
    if lambda_terminal_fidelity:
        L_terminal = lambda_terminal_fidelity * terminal_infidelity_piecewise_constant(
            model, T,
            tf=tf,
            omega_max=omega_max,
            Delta_scale=Delta_scale,
            control_family=control_family,
            rabi_area_target=rabi_area_target,
            area_quadrature_points=area_quadrature_points,
            delta_endpoint=delta_endpoint,
            num_steps=terminal_fidelity_points,
        )

    # energy
    E = torch.sqrt(delta.pow(2) + omega.pow(2))
    energy_loss = lambda_energy * E.max()

    # L2 regularization
    reg_loss = lambda_l2 * sum(p.pow(2).sum() for p in model.parameters())

    # --- robustness integrals (full domain, directly) ---
    if robust_kind == "detuning":
        robust_loss = lambda_robust_detuning * detuning_error(t_phys, theta, gamma, tT=tf)
    elif robust_kind == "rabi":
        robust_loss = lambda_robust_rabi * labi_error_theta(theta, gamma)
    else:  # both
        robust_loss = (
            lambda_robust_detuning * detuning_error(t_phys, theta, gamma, tT=tf)
            + lambda_robust_rabi * labi_error_theta(theta, gamma)
        )

    regularization_loss = (
        pen_bound + L_mono + L_delta_dd + L_delta_max + L_omega_smooth
        + L_omega_curvature + L_omega_negative
    )
    total_loss = (
        dyn_loss + energy_loss + reg_loss + regularization_loss
        + robust_loss + L_terminal
    )

    return (
        total_loss,     # 0
        L_theta,        # 1
        L_beta,         # 2
        L_gamma,        # 3
        dyn_loss,       # 4
        robust_loss,    # 5
        regularization_loss,  # 6
        E,              # 7
        delta,          # 8
        omega,          # 9
        gamma,          # 10
        theta,          # 11
        beta,           # 12
        theta_dt,       # 13
        beta_dt,        # 14
        gamma_dt,       # 15
        theta_rhs,      # 16
        gamma_rhs_val,  # 17
        res_theta,      # 18
        res_beta,       # 19
        res_gamma,      # 20
        t_phys,         # 21
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(model, *, robust_kind: RobustKind, config: TrainConfig):
    model.to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=500, min_lr=1e-7
    )

    def anneal_delta(phase: float) -> float:
        if config.anneal == "linear":
            return config.delta0 + (config.delta1 - config.delta0) * phase
        return float(config.delta0 * (config.delta1 / config.delta0) ** phase)

    hist = []
    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_outputs = None
    patience = 0
    balance_state = {}
    T = torch.tensor(config.T, dtype=torch.get_default_dtype(), device=config.device)

    lambda_theta = 5.0 if robust_kind in ("detuning", "both") else 1.0
    loss_kwargs = {
        "tf": config.tf,
        "omega_max": config.omega_max,
        "Delta_scale": config.Delta_scale,
        "control_family": config.control_family,
        "rabi_area_target": config.rabi_area_target,
        "area_quadrature_points": config.area_quadrature_points,
        "delta_endpoint": config.delta_endpoint,
        "lambda_dynamics": config.lambda_dynamics,
        "lambda_energy": config.lambda_energy,
        "lambda_l2": config.lambda_l2,
        "lambda_theta": lambda_theta,
        "lambda_beta": 1.0,
        "use_huber": config.use_huber,
        "gamma0": 0.0,
        "lambda_robust_detuning": config.lambda_robust_detuning,
        "lambda_robust_rabi": config.lambda_robust_rabi,
        "lambda_delta_dd": config.lambda_delta_dd,
        "lambda_delta_max": config.lambda_delta_max,
        "lambda_rabi_smooth": config.lambda_rabi_smooth,
        "lambda_rabi_curvature": config.lambda_rabi_curvature,
        "lambda_rabi_negative": config.lambda_rabi_negative,
        # The adaptive dynamics weights are set below, so the terminal anchor
        # is also added below to avoid dropping it when total_loss is rebuilt.
        "lambda_terminal_fidelity": 0.0,
        "terminal_fidelity_points": config.terminal_fidelity_points,
    }

    for epoch in range(config.num_epochs):
        phase = epoch / (config.num_epochs - 1) if config.num_epochs > 1 else 1.0
        huber_delta = anneal_delta(phase)

        t_samples = time_sample_stratified(
            T, config.num_points, requires_grad=True, device=config.device
        )

        outputs = loss_function(
            model, T, t_samples,
            robust_kind=robust_kind,
            huber_delta_theta=huber_delta,
            huber_delta_beta=huber_delta,
            **loss_kwargs,
        )
        outputs = list(outputs)

        # adaptive balancing
        dyn_loss, theta_weight, beta_weight = _balanced_dyn_loss(
            outputs[1], outputs[2],
            lambda_dynamics=loss_kwargs["lambda_dynamics"],
            base_theta=loss_kwargs["lambda_theta"],
            base_beta=loss_kwargs["lambda_beta"],
            state=balance_state,
            config=config,
        )
        energy_loss = loss_kwargs["lambda_energy"] * outputs[7].max()
        reg_loss = loss_kwargs["lambda_l2"] * sum(p.pow(2).sum() for p in model.parameters())
        terminal_loss = torch.zeros((), dtype=T.dtype, device=T.device)
        if config.lambda_terminal_fidelity:
            terminal_loss = config.lambda_terminal_fidelity * terminal_infidelity_piecewise_constant(
                model, T,
                tf=config.tf,
                omega_max=config.omega_max,
                Delta_scale=config.Delta_scale,
                control_family=config.control_family,
                rabi_area_target=config.rabi_area_target,
                area_quadrature_points=config.area_quadrature_points,
                delta_endpoint=config.delta_endpoint,
                num_steps=config.terminal_fidelity_points,
            )
        outputs[4] = dyn_loss
        outputs[0] = (
            dyn_loss + outputs[5] + outputs[6] + energy_loss + reg_loss
            + terminal_loss
        )
        outputs = tuple(outputs)
        total_loss = outputs[0]

        # ``total_loss`` describes the current parameters.  Save that state
        # before the optimizer advances them; otherwise the recorded checkpoint
        # belongs to the next step and need not have the recorded loss.
        loss_value = float(total_loss.detach().cpu())
        if loss_value + config.early_stopping_min_delta < best_loss:
            best_loss = loss_value
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_outputs = tuple(x.detach().cpu() if torch.is_tensor(x) else x for x in outputs)
            patience = 0
        else:
            patience += 1

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.clip_norm)
        optimizer.step()
        scheduler.step(loss_value)
        hist.append(loss_value)

        if epoch % config.print_interval == 0:
            print(
                f"Epoch {epoch:5d} | loss={loss_value:.3e} "
                f"| Lth={outputs[1].item():.2e} Lbt={outputs[2].item():.2e} "
                f"| robust={outputs[5].item():.2e} | wth={theta_weight:.2f} wbt={beta_weight:.2f} "
                f"| huber={huber_delta:.1e} | lr={optimizer.param_groups[0]['lr']:.2e}"
            )

        if patience >= config.early_stopping_patience:
            print(f"Early stop at epoch {epoch:5d} | best={best_loss:.3e}")
            break

    model.load_state_dict(best_state)
    return hist, best_outputs


# ---------------------------------------------------------------------------
# Controls extraction (full domain, for fidelity evaluation)
# ---------------------------------------------------------------------------
def controls_from_model(model, *, robust_kind: RobustKind, config: TrainConfig, N: int = 1000):
    device = config.device
    T = config.T
    s = ((torch.arange(N, device=device, dtype=torch.get_default_dtype()) + 0.5) * (T / N)).view(-1, 1)
    fns = build_functions(
        model, s, T, config.tf, config.omega_max, config.Delta_scale,
        control_family=config.control_family,
        rabi_area_target=config.rabi_area_target,
        area_quadrature_points=config.area_quadrature_points,
        delta_endpoint=config.delta_endpoint,
    )

    if config.control_family in ("area_matched", "area_matched_invariant", "area_matched_four_output"):
        gamma_rhs_val = gamma_rhs_interior(fns["theta"], fns["beta"], fns["omega"])
    else:
        gamma_rhs_val = gamma_rhs_smooth(fns["theta"], fns["beta"], fns["omega"])
    gamma = integrate_gamma_trapz(fns["t_phys"], gamma_rhs_val, 0.0)

    return {
        "t": fns["t_phys"].detach().squeeze(-1).cpu().numpy(),
        "delta": fns["delta"].detach().squeeze(-1).cpu().numpy(),
        "omega": fns["omega"].detach().squeeze(-1).cpu().numpy(),
        "theta": fns["theta"].detach().squeeze(-1).cpu().numpy(),
        "beta": fns["beta"].detach().squeeze(-1).cpu().numpy(),
        "gamma": gamma.detach().squeeze(-1).cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# Fidelity evaluation
# ---------------------------------------------------------------------------
def step_unitary(omega_k: float, delta_k: float, dt: float) -> np.ndarray:
    H = 0.5 * np.array([[delta_k, omega_k], [omega_k, -delta_k]], dtype=np.complex128)
    lam = 0.5 * np.hypot(omega_k, delta_k)
    if lam < 1e-15:
        return np.eye(2, dtype=np.complex128)
    c = np.cos(lam * dt)
    s_val = np.sin(lam * dt) / lam
    return c * np.eye(2, dtype=np.complex128) - 1j * s_val * H


def evolve_two_level(omega: np.ndarray, delta: np.ndarray, dt: float, psi0: np.ndarray | None = None):
    omega = np.asarray(omega, dtype=float)
    delta = np.asarray(delta, dtype=float)
    assert omega.shape == delta.shape
    if psi0 is None:
        psi0 = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
    psi = np.zeros((omega.size + 1, 2), dtype=np.complex128)
    psi[0] = psi0
    for k in range(omega.size):
        U = step_unitary(omega[k], delta[k], dt)
        psi[k + 1] = U @ psi[k]
    t = np.arange(omega.size + 1, dtype=float) * dt
    P0 = np.abs(psi[:, 0]) ** 2
    P1 = np.abs(psi[:, 1]) ** 2
    return t, P0, P1, psi


def final_fidelity_from_controls(
    omega, delta, dt, *, rabi_relative=0.0, detuning_relative=0.0, detuning_scale=None,
):
    delta_max = max(1e-12, float(np.max(np.abs(delta)))) if detuning_scale is None else max(1e-12, float(detuning_scale))
    psi = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
    for om, de in zip(omega, delta):
        U = step_unitary((1.0 + rabi_relative) * float(om), float(de) + detuning_relative * delta_max, dt)
        psi = U @ psi
    return float(np.abs(psi[1]) ** 2)


def pi_pulse_controls(tf: float, N: int):
    omega = np.full(N, np.pi / tf, dtype=np.float64)
    delta = np.zeros(N, dtype=np.float64)
    return omega, delta, tf / N


def robustness_scan(model, *, robust_kind: RobustKind, config: TrainConfig, N: int = 1000):
    controls = controls_from_model(model, robust_kind=robust_kind, config=config, N=N)
    dt = config.tf / N
    det_rel = np.linspace(-1.0, 1.0, 101)
    rabi_rel = np.linspace(-1.0, 1.0, 101)
    detuning_scale = max(1e-12, float(np.max(np.abs(controls["delta"]))))
    det_fid = np.array([
        final_fidelity_from_controls(controls["omega"], controls["delta"], dt, detuning_relative=x, detuning_scale=detuning_scale)
        for x in det_rel
    ])
    rabi_fid = np.array([
        final_fidelity_from_controls(controls["omega"], controls["delta"], dt, rabi_relative=x)
        for x in rabi_rel
    ])
    controls["detuning_relative"] = det_rel
    controls["detuning_fidelity"] = det_fid
    controls["rabi_relative"] = rabi_rel
    controls["rabi_fidelity"] = rabi_fid
    controls["robust_kind"] = robust_kind
    controls["detuning_scale"] = detuning_scale
    return controls


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_from_loss_outputs(outs, *, tf, residual_mode="squared", figsize=(12, 10), save_path=None):
    """Plot full-domain outputs (as returned by loss_function)."""
    if plt is None:
        raise ModuleNotFoundError("matplotlib is required for plotting")
    (
        total_loss, L_theta, L_beta, L_gamma, dyn_loss, robust_loss, pen_loss,
        E, delta, omega, gamma, theta, beta,
        theta_dt, beta_dt, gamma_dt, theta_rhs, gamma_rhs_val,
        res_theta, res_beta, res_gamma, t_phys,
    ) = outs

    to_np = lambda x: x.detach().cpu().numpy().squeeze()
    t_axis = to_np(t_phys)
    omg, dlt, th, bt, gm = map(to_np, (omega, delta, theta, beta, gamma))

    if residual_mode == "abs":
        r_th = to_np(res_theta.abs()); r_bt = to_np(res_beta.abs()); r_gm = to_np(res_gamma.abs())
        ylabel_res = "absolute residual"
    else:
        r_th = to_np(res_theta**2); r_bt = to_np(res_beta**2); r_gm = to_np(res_gamma**2)
        ylabel_res = "squared residual"

    fig, axes = plt.subplots(3, 2, figsize=figsize)
    ax = axes.ravel()

    ax[0].plot(t_axis, omg)
    ax[0].set_title("Omega(t) (full domain)")

    ax[1].plot(t_axis, dlt)
    ax[1].set_title("Delta(t) (full domain)")

    ax[2].plot(t_axis, th, label="theta")
    ax[2].plot(t_axis, bt, label="beta")
    ax[2].legend(); ax[2].set_title("theta(t) & beta(t) (full domain)")

    ax[3].plot(t_axis, gm, label="gamma")
    ax[3].plot(t_axis, bt, "--", label="beta")
    ax[3].legend(); ax[3].set_title("gamma(t) & beta(t) (full domain)")

    EE = to_np(E)
    ax[4].plot(t_axis, EE)
    ax[4].set_title("E(t) = sqrt(Delta^2 + Omega^2)")

    ax[5].plot(t_axis, np.log(np.sqrt(r_th + 1e-30)), label="theta res")
    ax[5].plot(t_axis, np.log(np.sqrt(r_bt + 1e-30)), label="beta res")
    ax[5].plot(t_axis, np.log(np.sqrt(r_gm + 1e-30)), label="gamma res")
    ax[5].legend(); ax[5].set_ylabel(ylabel_res); ax[5].set_title("Dynamics residuals")

    for a in ax:
        a.set_xlabel("t"); a.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_summary_with_sta(
    model, outs, *, robust_kind: RobustKind, config: TrainConfig,
    residual_mode="squared", figsize=(12, 10), save_path=None,
):
    """Full-domain plot with robustness comparison against pi-pulse."""
    if plt is None:
        raise ModuleNotFoundError("matplotlib is required for plotting")

    # --- extract full-domain outputs for residuals ---
    (
        total_loss, L_theta, L_beta, L_gamma, dyn_loss, robust_loss, pen_loss,
        E, delta_h, omega_h, gamma_h, theta_h, beta_h,
        theta_dt, beta_dt, gamma_dt, theta_rhs, gamma_rhs_val,
        res_theta, res_beta, res_gamma, t_phys_h,
    ) = outs

    to_np = lambda x: x.detach().cpu().numpy().squeeze()

    # residuals (full domain)
    if residual_mode == "abs":
        r_th = to_np(res_theta.abs()); r_bt = to_np(res_beta.abs()); r_gm = to_np(res_gamma.abs())
        ylabel_res = "absolute residual"
    else:
        r_th = to_np(res_theta**2); r_bt = to_np(res_beta**2); r_gm = to_np(res_gamma**2)
        ylabel_res = "squared residual"
    t_res = to_np(t_phys_h)

    # --- full-domain controls ---
    N_scan = 1000
    scan = robustness_scan(model, robust_kind=robust_kind, config=config, N=N_scan)
    t_full = scan["t"]
    omega_full = scan["omega"]
    delta_full = scan["delta"]
    theta_full = scan["theta"]
    beta_full = scan["beta"]
    gamma_full = scan["gamma"]
    detuning_scale = float(scan["detuning_scale"])
    det_grid = scan["detuning_relative"]
    rabi_grid = scan["rabi_relative"]
    F_det_model = scan["detuning_fidelity"]
    F_rabi_model = scan["rabi_fidelity"]

    # pi-pulse reference
    omega_pi, delta_pi, dt_pi = pi_pulse_controls(config.tf, N_scan)
    F_det_pi = np.array([final_fidelity_from_controls(omega_pi, delta_pi, dt_pi, detuning_relative=float(x), detuning_scale=detuning_scale) for x in det_grid])
    F_rabi_pi = np.array([final_fidelity_from_controls(omega_pi, delta_pi, dt_pi, rabi_relative=float(x)) for x in rabi_grid])

    if robust_kind == "both":
        fig, axes = plt.subplots(4, 2, figsize=(figsize[0], figsize[1] * 4 / 3))
    else:
        fig, axes = plt.subplots(3, 2, figsize=figsize)
    ax = axes.ravel()

    # Omega (full domain)
    ax[0].plot(t_full, omega_full)
    ax[0].set_title("Omega(t)"); ax[0].set_xlabel("t"); ax[0].set_ylabel("Omega"); ax[0].grid(True, alpha=0.3)

    # Delta (full domain)
    ax[1].plot(t_full, delta_full, label="PINN")
    ax[1].axhline(0, color="gray", ls="--", lw=0.5)
    ax[1].set_title("Delta(t)"); ax[1].set_xlabel("t"); ax[1].set_ylabel("Delta"); ax[1].legend(); ax[1].grid(True, alpha=0.3)

    # theta & beta (full domain)
    ax[2].plot(t_full, theta_full, label="theta")
    ax[2].plot(t_full, beta_full, label="beta")
    ax[2].set_title("theta(t) & beta(t)"); ax[2].set_xlabel("t"); ax[2].set_ylabel("angle (rad)")
    ax[2].legend(); ax[2].grid(True, alpha=0.3)

    # gamma & beta (full domain)
    ax[3].plot(t_full, gamma_full, label="gamma")
    ax[3].plot(t_full, beta_full, "--", label="beta")
    ax[3].set_title("gamma(t) & beta(t)"); ax[3].set_xlabel("t"); ax[3].set_ylabel("angle (rad)")
    ax[3].legend(); ax[3].grid(True, alpha=0.3)

    if robust_kind == "both":
        ax[4].plot(det_grid, F_det_model, lw=2.2, label="PINN")
        ax[4].plot(det_grid, F_det_pi, "--", lw=2.0, color="gray", label=r"$\pi$-pulse")
        ax[4].set_title("Detuning robustness"); ax[4].set_xlabel(r"detuning offset / max|delta|"); ax[4].set_ylabel("P")
        ax[4].set_ylim(0, 1.05); ax[4].legend(); ax[4].grid(True, alpha=0.3)

        ax[5].plot(rabi_grid, F_rabi_model, lw=2.2, label="PINN")
        ax[5].plot(rabi_grid, F_rabi_pi, "--", lw=2.0, color="gray", label=r"$\pi$-pulse")
        ax[5].set_title("Rabi robustness"); ax[5].set_xlabel(r"relative omega error"); ax[5].set_ylabel("P")
        ax[5].set_ylim(0, 1.05); ax[5].set_xlim(-1.0, 1.0); ax[5].legend(); ax[5].grid(True, alpha=0.3)

        ax[6].plot(t_res, np.log(np.sqrt(r_th + 1e-30)), label="theta res")
        ax[6].plot(t_res, np.log(np.sqrt(r_bt + 1e-30)), label="beta res")
        ax[6].plot(t_res, np.log(np.sqrt(r_gm + 1e-30)), label="gamma res")
        ax[6].set_title("Dynamics residuals (full domain)"); ax[6].set_xlabel("t"); ax[6].set_ylabel(ylabel_res)
        ax[6].legend(); ax[6].grid(True, alpha=0.3)
        ax[7].axis("off")
    elif robust_kind == "detuning":
        ax[4].plot(det_grid, F_det_model, lw=2.2, label="PINN")
        ax[4].plot(det_grid, F_det_pi, "--", lw=2.0, color="gray", label=r"$\pi$-pulse")
        ax[4].set_title("Detuning robustness"); ax[4].set_xlabel(r"detuning offset / max|delta|"); ax[4].set_ylabel("P")
        ax[4].set_ylim(0, 1.05); ax[4].legend(); ax[4].grid(True, alpha=0.3)

        ax[5].plot(t_res, np.log(np.sqrt(r_th + 1e-30)), label="theta res")
        ax[5].plot(t_res, np.log(np.sqrt(r_bt + 1e-30)), label="beta res")
        ax[5].plot(t_res, np.log(np.sqrt(r_gm + 1e-30)), label="gamma res")
        ax[5].set_title("Dynamics residuals (full domain)"); ax[5].set_xlabel("t"); ax[5].set_ylabel(ylabel_res)
        ax[5].legend(); ax[5].grid(True, alpha=0.3)
    else:  # rabi
        ax[4].plot(rabi_grid, F_rabi_model, lw=2.2, label="PINN")
        ax[4].plot(rabi_grid, F_rabi_pi, "--", lw=2.0, color="gray", label=r"$\pi$-pulse")
        ax[4].set_title("Rabi robustness"); ax[4].set_xlabel(r"relative omega error"); ax[4].set_ylabel("P")
        ax[4].set_ylim(0, 1.05); ax[4].set_xlim(-1.0, 1.0); ax[4].legend(); ax[4].grid(True, alpha=0.3)

        ax[5].plot(t_res, np.log(np.sqrt(r_th + 1e-30)), label="theta res")
        ax[5].plot(t_res, np.log(np.sqrt(r_bt + 1e-30)), label="beta res")
        ax[5].plot(t_res, np.log(np.sqrt(r_gm + 1e-30)), label="gamma res")
        ax[5].set_title("Dynamics residuals (full domain)"); ax[5].set_xlabel("t"); ax[5].set_ylabel(ylabel_res)
        ax[5].legend(); ax[5].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    robust_kind: RobustKind = "both"
    cfg = TrainConfig(
        T=2.0,
        tf=2.0,
        omega_max=float(torch.pi),
        Delta_scale=float(3 * torch.pi),
        num_epochs=6000,
        num_points=1024,
        lr=1e-4,
        lambda_robust_detuning=1000.0,
        lambda_robust_rabi=100000.0,
        lambda_delta_dd=1.0,
        lambda_delta_max=1.0,
    )

    model = PINN(output_dim=4)
    init_near_zero_output(model)

    hist, best_outs = train_model(model, robust_kind=robust_kind, config=cfg)

    plt.figure()
    plt.semilogy(hist)
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Training loss"); plt.grid(True, alpha=0.3)
    plt.show()

    plot_summary_with_sta(model, best_outs, robust_kind=robust_kind, config=cfg)
