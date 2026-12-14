"""Fidelity derivatives by quadrature in the invariant frame with residual propagation."""
import torch


def frame(theta, beta, gamma):
    cosine, sine = torch.cos(theta / 2), torch.sin(theta / 2)
    left = torch.exp(.5j * (gamma - beta))
    right = torch.exp(.5j * (gamma + beta))
    return torch.stack((cosine * left, -sine * right.conj(),
                        sine * right, cosine * left.conj()), dim=-1).unflatten(-1, (2, 2))


def ordered_prefix(matrices):
    """Entry j is the product M[j] ... M[0]."""
    products = matrices
    stride = 1
    while stride < len(products):
        products = torch.cat((products[:stride], products[stride:] @ products[:-stride]), dim=0)
        stride *= 2
    return products


def matrix(coefficients):
    rx, ry, delta = coefficients.unbind(-1)
    coupling = torch.complex(rx, ry)
    return .5 * torch.stack((delta, coupling, coupling.conj(), -delta), dim=-1).unflatten(-1, (2, 2))


def fidelity_derivatives(nominal, first, second, theta, beta, theta_xi, beta_xi, beta_ports):
    """Integrate derivatives at zero bias on a uniform normalized midpoint grid."""
    dx = 1 / len(nominal)
    rx, ry, delta = nominal.unbind(-1)
    sin_theta, cos_theta = theta.sin(), theta.cos()
    along = rx * beta.cos() - ry * beta.sin()
    across = rx * beta.sin() + ry * beta.cos()
    gamma_xi = (beta_xi - delta) * cos_theta - along * sin_theta
    phase = dx * (gamma_xi.cumsum(0) - .5 * gamma_xi)
    phase_end = dx * gamma_xi.sum()

    r_theta = theta_xi + across
    r_beta = (beta_xi - delta) * sin_theta + along * cos_theta
    coupling = .5 * torch.exp(-1j * phase) * torch.complex(r_beta, r_theta)
    zero = torch.zeros_like(coupling)
    residual = torch.stack((zero, coupling, coupling.conj(), zero), dim=-1).unflatten(-1, (2, 2))
    identity = torch.eye(2, dtype=coupling.dtype, device=coupling.device)
    magnitude = torch.sqrt(coupling.abs().square() + 1e-30)
    half_angle = magnitude * dx / 2
    half = (half_angle.cos()[:, None, None] * identity
            - 1j * (dx / 2 * torch.sinc(half_angle / torch.pi))[:, None, None] * residual)
    products = ordered_prefix(half @ half)
    at_cell_start = torch.cat((identity.unsqueeze(0), products[:-1]), dim=0)

    theta_entry, theta_exit = theta.new_zeros(()), theta.new_full((), torch.pi)
    u_initial = frame(theta_entry, beta_ports[0], theta_entry)
    u_mid = (frame(theta, beta, phase) @ half @ at_cell_start) @ u_initial.mH
    u_end = (frame(theta_exit, beta_ports[1], phase_end) @ products[-1]) @ u_initial.mH

    j = dx * (u_mid.mH @ matrix(first) @ u_mid)
    k = dx * (u_mid.mH @ matrix(second) @ u_mid)
    integral = j.sum(0)
    # The half of the same-cell term is the midpoint rule on the ordered triangle.
    ordered = (j @ (j.cumsum(0) - .5 * j)).sum(0)
    state = u_end[:, 1]
    tangent = (u_end @ (-1j * integral))[:, 1]
    curvature = (u_end @ (-1j * k.sum(0) - 2 * ordered))[:, 1]
    return state, tangent, curvature
