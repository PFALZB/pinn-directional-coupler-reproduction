"""First and second terminal responses along a normalized device perturbation."""
import torch


def local_derivatives(project, geometry, coordinate, nominal, axis):
    """Compatibility entry point for archived callers of the nominal projection."""
    import device as d

    if project is not d.project and getattr(project, "__name__", "") != "frozen_projection":
        raise ValueError("Explicit coefficients are defined for the calibrated device projection")
    return d.project_derivatives(geometry, coordinate, nominal, axis)


def pauli_matrix(coefficients):
    x, y, z = coefficients.unbind(-1)
    coupling = torch.complex(x, y)
    return torch.stack((z, coupling, coupling.conj(), -z), dim=-1).unflatten(-1, (2, 2))


def propagator_derivatives(nominal, first, second, dt):
    """Differentiate the exact SU(2) slice exponential twice with respect to bias."""
    tau = dt / 2
    radius_sq = nominal.square().sum(-1)
    radius = torch.sqrt(radius_sq + 1e-30)
    cosine = torch.cos(tau * radius)
    sinc = tau * torch.sinc(tau * radius / torch.pi)

    # Derivatives with respect to radius squared. Series avoid cancellation
    # near zero coupling and detuning.
    angle_sq = tau**2 * radius_sq
    near_zero = angle_sq < .01
    safe_radius_sq = torch.where(near_zero, torch.ones_like(radius_sq), radius_sq)
    sinc_s = (tau * cosine - sinc) / (2 * safe_radius_sq)
    sinc_s_series = tau**3 * (
        -1 / 6 + angle_sq * (1 / 60 + angle_sq * (-1 / 1680 + angle_sq / 90720))
    )
    sinc_s = torch.where(near_zero, sinc_s_series, sinc_s)
    cosine_s = -tau * sinc / 2
    sinc_ss = (tau * cosine_s - 3 * sinc_s) / (2 * safe_radius_sq)
    sinc_ss_series = tau**5 * (1 / 60 + angle_sq * (-1 / 840 + angle_sq / 30240))
    sinc_ss = torch.where(near_zero, sinc_ss_series, sinc_ss)
    cosine_ss = -tau * sinc_s / 2

    radius_sq_p = 2 * (nominal * first).sum(-1)
    radius_sq_pp = 2 * (first.square() + nominal * second).sum(-1)
    cosine_p = cosine_s * radius_sq_p
    cosine_pp = cosine_ss * radius_sq_p.square() + cosine_s * radius_sq_pp
    sinc_p = sinc_s * radius_sq_p
    sinc_pp = sinc_ss * radius_sq_p.square() + sinc_s * radius_sq_pp

    identity = torch.eye(2, dtype=nominal.dtype, device=nominal.device)
    m, m_p, m_pp = map(pauli_matrix, (nominal, first, second))
    u = cosine[:, None, None] * identity - 1j * sinc[:, None, None] * m
    u_p = (cosine_p[:, None, None] * identity
           - 1j * (sinc_p[:, None, None] * m + sinc[:, None, None] * m_p))
    u_pp = (cosine_pp[:, None, None] * identity
            - 1j * (sinc_pp[:, None, None] * m + 2 * sinc_p[:, None, None] * m_p
                    + sinc[:, None, None] * m_pp))
    return u, u_p, u_pp


def propagate(nominal, first, second, dt):
    u, u_p, u_pp = propagator_derivatives(nominal, first, second, dt)
    while len(u) > 1:
        end = len(u) // 2 * 2
        left, right = slice(0, end, 2), slice(1, end, 2)
        next_u_pp = (u_pp[right] @ u[left] + 2 * u_p[right] @ u_p[left]
                     + u[right] @ u_pp[left])
        next_u_p = u_p[right] @ u[left] + u[right] @ u_p[left]
        u, u_p, u_pp = (torch.cat((u[right] @ u[left], u[end:]), 0),
                        torch.cat((next_u_p, u_p[end:]), 0),
                        torch.cat((next_u_pp, u_pp[end:]), 0))
    return u[0, :, 1], u_p[0, :, 1], u_pp[0, :, 1]


def target_fidelity_derivatives(state, first, second):
    """Derivatives of the target-mode population, independent of global phase."""
    target, target_p, target_pp = state[0], first[0], second[0]
    fidelity = target.abs().square()
    fidelity_p = 2 * (target.conj() * target_p).real
    fidelity_pp = 2 * (target_p.abs().square() + (target.conj() * target_pp).real)
    return fidelity, fidelity_p, fidelity_pp
