"""Cold-start the wavelength-curvature objective at the Delta reference area."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent
PILOT_DIR = MATCHED.parent / "wavelength_residual_pilot"
WEIGHT = 1.44e9
DESIGN = "wavelength"

sys.path[:0] = [str(MATCHED), str(PILOT_DIR)]
import train_matched as matched
import run_pilot as pilot
import torch

d = matched.d
gd = matched.gd
verify_static = matched.verify


def objective(net, waveguide, collocation, cfg, form):
    ns = len(collocation)
    robust_coordinate = d.grid(cfg.num_points).view(-1, 1) * cfg.T
    coordinate = torch.cat((collocation.detach(), robust_coordinate)).requires_grad_()
    joint = gd.nominal.build(net, torch.cat((coordinate, gd.midpoint_coordinate(cfg))), cfg)
    size = len(coordinate)
    fields = {name: joint[name][:size] for name in d.CONTROL_KEYS}
    omega, delta = (cfg.tf * joint[name][size:] for name in ("omega", "delta"))
    xi = coordinate / cfg.T
    shift = waveguide.area_shift(omega, delta)
    geometry = tuple(value.flatten() / d.MU for value in waveguide.geometry_at(omega, delta, xi, shift))
    projected = d.project(geometry, xi.detach().flatten())
    rx, ry, delta_g = (column / cfg.tf for column in projected[:ns].split(1, dim=1))
    scale = joint["scale"]
    rates = {name: gd.derivative(fields[name], coordinate, scale=scale) for name in d.CONTROL_KEYS}
    theta_prime = rates["theta"][:ns]
    angles = {name: fields[name][:ns] for name in ("theta", "beta")}
    terms = gd.dynamics(angles, theta_prime, rates["beta"][:ns], rx, delta_g, ry, form)
    dynamics = cfg.lambda_dynamics * (5 * gd.residual_loss(terms["theta"], cfg.use_huber)
                                      + gd.residual_loss(terms["beta"], cfg.use_huber))
    delta_dd, omega_dd = (gd.derivative(rates[name], coordinate, scale=scale)[:ns]
                          for name in ("delta", "omega"))
    theta = angles["theta"]
    reg = (
        1e6 * torch.relu(-theta_prime).square().mean()
        + 1e7 * (torch.relu(-theta).mean() + torch.relu(theta - torch.pi).mean())
        + cfg.lambda_delta_dd * delta_dd.square().mean()
        + cfg.lambda_delta_max * fields["delta"][:ns].abs().max()
        + cfg.lambda_rabi_curvature * omega_dd.square().mean()
        + cfg.lambda_l2 * sum(p.square().sum() for p in net.parameters())
    )
    # The manuscript hard construction gives beta(0)=beta(T)=-pi/2.
    beta_ports = coordinate.new_full((2,), -math.pi / 2)
    fidelity, slope, curvature = pilot.response(
        tuple(value[ns:] for value in geometry), xi.detach().flatten()[ns:], projected[ns:],
        fields["theta"][ns:], fields["beta"][ns:], cfg.tf * rates["theta"][ns:],
        cfg.tf * rates["beta"][ns:], beta_ports)
    robustness = WEIGHT * curvature.square()
    return dict(total=dynamics + reg + robustness, dynamics=dynamics, regularization=reg,
                robustness=robustness, closed_target=fidelity, fidelity_first=slope, fidelity_second=curvature)


def dense_angles(net, xi, cfg):
    pieces = []
    for batch in xi.split(1024):
        s = (batch[:, None] * cfg.T).detach().requires_grad_()
        fields = gd.nominal.build(net, s, cfg)
        theta, beta = fields["theta"], fields["beta"]
        theta_xi, beta_xi = (gd.derivative(v, s, scale=1 / cfg.T) for v in (theta, beta))
        pieces.append(torch.cat((theta, beta, theta_xi, beta_xi), dim=1).detach())
    return torch.cat(pieces).T


def verify(net, waveguide, cfg, output=None, points=12800):
    static = verify_static(net, waveguide, cfg, output=output, points=points)
    xi = d.grid(points)
    geometry_m, projected, _ = matched.export_fields(net, waveguide, cfg, xi)
    geo = tuple(geometry_m.T / d.MU)
    ports = torch.tensor([[0.], [cfg.T]])
    beta_ports = gd.nominal.build(net, ports, cfg)["beta"].detach().flatten()
    torch.testing.assert_close(beta_ports, xi.new_full((2,), -math.pi / 2), rtol=0, atol=1e-12)
    verification = pilot.direct.verify_geometry(geo, xi, pilot.AXIS, finite_difference=True)
    angles = dense_angles(net, xi, cfg)
    with torch.no_grad():
        verified_integrals = pilot.response(geo, xi, projected, *angles, beta_ports)
    fields = ("closed_target", "fidelity_first", "fidelity_second")
    expected = xi.new_tensor([verification[name] for name in fields])
    actual = torch.stack(verified_integrals)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=5e-7)
    result = static | verification
    result["integral_abs_difference"] = dict(zip(fields, (actual - expected).abs().tolist(), strict=True))
    return result


def main(cpu, steps, smoke):
    run_root = HERE / d.device_response.RUN_DIRECTORY
    matched.HERE = run_root
    matched.DESIGNS[DESIGN] = ("delta", 0., 0.)
    matched.verify = verify
    gd.objective = objective
    pilot.atomic_replace.install()
    output = run_root / ("smoke" if smoke else "runs") / DESIGN
    output.mkdir(parents=True, exist_ok=True)
    sources = (Path(__file__), Path(matched.__file__), Path(pilot.__file__), Path(pilot.direct.__file__),
               PILOT_DIR / "residual_integrals.py", PILOT_DIR.parent / "second_order/response.py",
               Path(d.gd.__file__), Path(d.analytic.__file__),
               Path(d.analytic.reference.__file__), Path(d.device_response.__file__))
    manifest = dict(loss="dynamics + standard regularization + weight * F''(0)^2",
                    weight=WEIGHT, lambda_first=0., steps=steps, cpu=cpu,
                    bias_unit_nm=10,
                    device_derivative_method=d.device_response.METHOD,
                    finite_difference_validation_step=matched.stock.FD_STEP,
                    hashes={str(path): sha256(path.read_bytes()).hexdigest() for path in sources})
    path = output / "curvature_manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("The existing cold-start curvature run has different inputs")
    matched.stock.json_write(path, manifest)
    matched.run(DESIGN, cpu, steps, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 50000:
        parser.error("--steps must be between 1 and 50000")
    main(args.cpu, args.steps, args.smoke)
