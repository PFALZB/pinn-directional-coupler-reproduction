"""Reconstruct both 2014 Tseng et al. analytic coupler controls.

Physics contract: the source protocol describes a weakly coupled, two-mode
directional coupler through the invariant equations for theta and beta.  Use
the normalized coordinate s=z/L in [0, 1]; source controls L*Omega_z and
L*Delta_z are dimensionless.  The smooth theta trajectory is the one in
Eq. (14) of Tseng et al., Opt. Express 22, 18849 (2014).  The beta branch is
reconstructed from their q_Omega=0 phase condition and the invariant
equations, with 0 < beta < pi/2, so Omega is finite and nonnegative.  This
branch is consistent with the smooth control profile in their Fig. 2(a).
The detuning-error-robust Delta coupler uses Eqs. (18)--(20) with the paper's
printed alpha=-0.206, and is consistent with Fig. 7(a).

The printed Eq. (13) is not consistent with the stated phase condition and
Eq. (15) when read literally: it would make Omega singular at both ends.
Accordingly, this is an explicit reconstruction of the intended Omega-coupler,
not a verbatim transcription of that printed scalar beta expression.  The
source transfer |2> -> |1> is mapped to this project by swapping the two basis
states; for the source Hamiltonian diag(-Delta, +Delta), this leaves the sign
of Delta unchanged in the project Hamiltonian diag(+Delta, -Delta).

The physical source length L cancels on changing from z to s.  Mapping s to
the manuscript coordinate t in [0, t_final] divides both dimensionless source
controls by t_final.  No waveguide geometry is reconstructed here.
"""

from __future__ import annotations

from typing import Literal

import numpy as np


Design = Literal["omega", "detuning"]


def analytic_fields(
    n_intervals: int = 400, *, t_final: float = 3.0, design: Design = "omega"
) -> dict[str, np.ndarray | float]:
    """Return midpoint-sampled 2014 coupler fields in project units.

    Args:
        n_intervals: Number of midpoint samples over the normalized device.
        t_final: Dimensionless manuscript duration used for the comparison.
        design: ``omega`` cancels coupling-error curvature; ``detuning``
            cancels static-detuning curvature using printed alpha=-0.206.

    Returns:
        A dictionary containing the normalized coordinate, project time,
        theta, beta, Rabi frequency, detuning, step size, and signed Rabi area.
        The fields are used with H(t)=1/2[[Delta, Omega],[Omega,-Delta]].
    """

    if n_intervals < 2:
        raise ValueError("n_intervals must be at least 2")
    if not np.isfinite(t_final) or t_final <= 0.0:
        raise ValueError("t_final must be finite and positive")
    if design not in ("omega", "detuning"):
        raise ValueError(f"unknown 2014 coupler design: {design}")

    step_s = 1.0 / n_intervals
    s = (np.arange(n_intervals, dtype=float) + 0.5) * step_s

    # Eq. (14): theta=pi/2*[1-sin(pi*(2s-1)/2)] = pi/2*[1+cos(pi*s)].
    theta = 0.5 * np.pi * (1.0 + np.cos(np.pi * s))
    theta_s = -0.5 * np.pi**2 * np.sin(np.pi * s)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    sin2_theta = sin_theta**2
    sin6_theta = sin_theta**6

    if design == "omega":
        # q_Omega=0 fixes cot(beta)=4*sin(theta)^3.  This finite branch
        # matches the positive Omega and detuning orientation in Fig. 2(a).
        denominator = 1.0 + 16.0 * sin6_theta
        beta = np.arctan2(np.ones_like(s), 4.0 * sin_theta**3)
        beta_theta = -12.0 * cos_theta * sin2_theta / denominator
        beta_s = beta_theta * theta_s
        omega_s = -theta_s * np.sqrt(denominator)
        detuning_s = 4.0 * theta_s * cos_theta * sin2_theta - beta_s
    else:
        # Eqs. (18)--(20): q_Delta=0 phase ansatz, with the paper's rounded
        # alpha.  Compute the published closed forms without differentiating
        # beta numerically.  Both fields use the same smooth theta trajectory.
        alpha = -0.206
        cos_2theta = np.cos(2.0 * theta)
        m = 1.0 + 2.0 * alpha * cos_2theta
        denominator = 1.0 + 4.0 * m * m * sin2_theta
        beta = np.arctan2(np.ones_like(s), 2.0 * m * sin_theta)
        omega_s = -theta_s * np.sqrt(denominator)
        detuning_s = 2.0 * theta_s * cos_theta * (
            m + (1.0 - 4.0 * alpha + 6.0 * alpha * cos_2theta) / denominator
        )

    dt = t_final / n_intervals
    omega = omega_s / t_final
    detuning = detuning_s / t_final
    signed_area = float(np.sum(omega) * dt)

    return {
        "s": s,
        "time": t_final * s,
        "theta": theta,
        "beta": beta,
        "omega": omega,
        "detuning": detuning,
        "dt": dt,
        "signed_area": signed_area,
    }
