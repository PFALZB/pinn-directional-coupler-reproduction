"""Train one invariant-integral design from fresh near-midpoint PINN outputs."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn.functional import softplus
import train as stock

d = stock.d
gd = d.gd
core = gd.core
QUADRATURE = 1600
CHECKPOINT_EVERY = 500
DESIGNS = {"omega": ("omega", 0., 1e4), "delta": ("delta", 5e4, 0.)}


class MatchedWaveguide(gd.Waveguide):
    """Use the manuscript geometry map with a port-preserving projected-area adjustment."""

    def __init__(self, area):
        super().__init__()
        self.area = area
        self.area_grid = d.grid(QUADRATURE)[:, None]
        self.last_shift = 0.

    @staticmethod
    def raw_geometry(omega, delta, xi):
        coupling, detuning = gd.interpolated_controls(omega, delta, xi)
        if not bool(torch.isfinite(coupling).all() and (coupling > 0).all()):
            raise ValueError("Mapped coupling is nonpositive or nonfinite")
        distance = (gd.REFERENCE_D - torch.log(coupling / (2 * gd.LENGTH * gd.REFERENCE_KAPPA)) / gd.DECAY) / d.MU
        half_width = (detuning / (2 * gd.LENGTH) + gd.OFFSET) / (gd.WIDTH_G * d.MU)
        if not bool(torch.isfinite(half_width).all() and (half_width.abs() < gd.MEAN_WIDTH / d.MU).all()):
            raise ValueError("Mapped waveguide width or detuning is outside the physical domain")
        return distance, half_width, torch.sin(torch.pi * xi).square()

    @staticmethod
    def shifted_gap(distance, mask, shift):
        contact = gd.MEAN_WIDTH / d.MU
        return contact + 1e-8 + .1 * softplus((distance - contact + mask * shift) / .1)

    def area_shift(self, omega, delta):
        raw, half_width, mask = self.raw_geometry(omega, delta, self.area_grid)

        def residual(shift):
            distance = self.shifted_gap(raw, mask, shift)
            coupling, _, _ = d.analytic.project(distance, half_width, connection=False)
            return coupling.mean() - self.area

        with torch.no_grad():
            shift = self.last_shift
            for _ in range(24):
                value = float(residual(shift))
                slope = float((residual(shift + .001) - residual(shift - .001)) / .002)
                if not math.isfinite(slope) or slope >= -1e-7:
                    raise ArithmeticError("Projected coupling area has no usable local slope")
                if abs(value) < 1e-11:
                    break
                shift -= min(1.5, max(-1.5, value / slope))
            if abs(float(residual(shift))) > 1e-8:
                raise ArithmeticError("Matching the real coupling area did not converge")
        self.last_shift = shift
        return shift - residual(shift) / slope

    def geometry_at(self, omega, delta, xi, shift):
        distance, half_width, mask = self.raw_geometry(omega, delta, xi)
        distance = self.shifted_gap(distance, mask, shift)
        return tuple(v * d.MU for v in (distance, half_width, gd.derivative(distance, xi),
                                        gd.derivative(half_width, xi)))

    def forward(self, omega, delta, xi):
        shift = self.area_shift(omega, delta)
        return self.layer.from_geometry(*self.geometry_at(omega, delta, xi, shift), xi)


def reference_area(name):
    xi = d.grid(12800)
    distance, half_width, _, _ = d.archived_geometry(name, xi)
    return float(d.analytic.project(distance, half_width, connection=False)[0].mean())


def export_fields(net, waveguide, cfg, xi):
    anchors = gd.nominal.build(net, gd.midpoint_coordinate(cfg), cfg)
    omega, delta = cfg.tf * anchors["omega"], cfg.tf * anchors["delta"]
    shift = waveguide.area_shift(omega, delta).detach()
    geometry, controls, angular = [], [], []
    for batch in xi.split(1024):
        coord = batch[:, None].detach().requires_grad_()
        dev_geometry = waveguide.geometry_at(omega, delta, coord, shift)
        values = waveguide.layer.from_geometry(*dev_geometry, coord)
        projected = torch.cat((values["kx"], values["ky"], values["Delta"]), dim=1)
        input_coord = (batch[:, None] * cfg.T).detach().requires_grad_()
        fields = gd.nominal.build(net, input_coord, cfg)
        theta_prime = gd.derivative(fields["theta"], input_coord, scale=fields["scale"])
        beta_prime = gd.derivative(fields["beta"], input_coord, scale=fields["scale"])
        x, y, z = (value / cfg.tf for value in projected.split(1, dim=1))
        terms = gd.dynamics(fields, theta_prime, beta_prime, x, z, y, "regular")
        geometry.append(torch.cat(dev_geometry, dim=1).detach())
        controls.append(projected.detach())
        angular.append(torch.cat((fields["theta"], terms["gamma_prime"], terms["theta"], terms["beta"]), dim=1).detach())
    return torch.cat(geometry), torch.cat(controls), torch.cat(angular)


def verify(net, waveguide, cfg, output=None, points=12800):
    # Sample staggered BPM nodes for export and midpoint coefficients for propagation.
    xi = d.grid(points)
    geometry, projected, angular = export_fields(net, waveguide, cfg, xi)
    area = float(projected[:, 0].mean())
    if abs(area - waveguide.area) > 1e-5 * math.pi:
        raise ArithmeticError(f"Projected area on the fine grid disagrees: {area / math.pi}, target={waveguide.area / math.pi}")
    theta, gamma_prime, r_theta, r_beta = angular.split(1, dim=1)
    t = xi * cfg.tf
    gamma = core.integrate_gamma_trapz(t, gamma_prime, 0.)
    amplitude = torch.zeros_like(projected)
    amplitude[:, :2] = projected[:, :2]
    detuning = torch.zeros_like(projected)
    detuning[:, 2] = cfg.tf
    state, amplitude_tangent = d.propagate(projected, 1 / points, amplitude)
    _, detuning_tangent = d.propagate(projected, 1 / points, detuning)
    result = dict(
        closed_target=float(state[0].abs().square()), area_over_pi=area / math.pi,
        area_target_over_pi=waveguide.area / math.pi, area_error_over_pi=(area - waveguide.area) / math.pi,
        min_edge_gap_um=float(geometry[:, 0].min() / d.MU - gd.MEAN_WIDTH / d.MU),
        min_width_um=float(gd.MEAN_WIDTH / d.MU - geometry[:, 1].abs().max() / d.MU),
        q_delta=float(core.detuning_error(t, theta, gamma, cfg.tf)),
        q_omega=float(core.labi_error_theta(theta, gamma)),
        direct_q_delta=float(4 * d.transverse_response(state, detuning_tangent)),
        direct_q_omega=float(d.transverse_response(state, amplitude_tangent)),
        r_theta_rms=float(r_theta.square().mean().sqrt()), r_beta_rms=float(r_beta.square().mean().sqrt()),
        unit_norm_error=float(abs(state.abs().square().sum() - 1)),
    )
    if result["unit_norm_error"] > 1e-10 or min(result["min_edge_gap_um"], result["min_width_um"]) <= 0:
        raise ArithmeticError(f"Nonphysical fine-grid verification: {result}")
    if output is not None:
        nodes = torch.linspace(0, 1, points + 1)
        nodes_geometry, _, _ = export_fields(net, waveguide, cfg, nodes)
        np.savez_compressed(output / "geometry.npz", xi=nodes.numpy(), **dict(zip(
            d.GEOMETRY_KEYS, nodes_geometry.T.numpy(), strict=True)))
        np.savez_compressed(output / "projected_controls.npz", xi=xi.numpy(), kx=projected[:, 0].numpy(),
                            ky=projected[:, 1].numpy(), detuning=projected[:, 2].numpy())
    return result


def preflight(net, waveguide, cfg):
    s = torch.linspace(0, cfg.T, 401)[:, None].requires_grad_()
    named = gd.nominal.build(net, s, cfg)
    torch.testing.assert_close(named["theta"][[0, -1], 0].detach(), torch.tensor([0., math.pi]))
    with torch.no_grad():
        raw = net(s)
        bias = net.output_layer.bias
        if not torch.equal(bias, torch.zeros_like(bias)) or float(raw.abs().max()) >= .05:
            raise ValueError("Fresh network outputs are not near the manuscript activation midpoint")
    result = verify(net, waveguide, cfg)
    result.update(raw_output_max=float(raw.abs().max()), raw_output_rms=float(raw.square().mean().sqrt()),
                  outputs_at_center=raw[len(raw) // 2].tolist(), initialization_seed=stock.SEED,
                  output_layer_initial_std=1e-3)
    return result


def run(design, cpu, maximum, smoke):
    stock.cpu_setup(cpu)
    np.random.seed(stock.SEED)
    ref, detuning_weight, omega_weight = DESIGNS[design]
    area = reference_area(ref)
    cfg = replace(stock.config(), rabi_area_target=area, lambda_robust_detuning=detuning_weight,
                  lambda_robust_rabi=omega_weight, num_epochs=maximum)
    waveguide = MatchedWaveguide(area)
    net = d.make_model()
    core.init_near_zero_output(net)
    output = HERE / ("smoke" if smoke else "runs") / design
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "progress.pt"
    files = (Path(__file__), Path(gd.__file__), Path(core.__file__), Path(d.analytic.__file__),
             d.REFERENCE_DIR / f"tseng_2014_{ref}_coupler.npz")
    manifest = dict(design=design, reference=ref, area_over_pi=area / math.pi, steps=maximum,
                    cpu=cpu, seed=stock.SEED, initial_learning_rate=gd.original.INITIAL_LR,
                    detuning_weight=detuning_weight, omega_weight=omega_weight, area_quadrature=QUADRATURE,
                    hashes={str(path): sha256(path.read_bytes()).hexdigest() for path in files})
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing run manifest differs from the inputs")
    finished = output / "result.json"
    if finished.exists():
        print(finished.read_text(encoding="utf-8"), flush=True)
        return
    stock.json_write(manifest_path, manifest)
    optimizer = torch.optim.Adam(net.parameters(), lr=gd.original.INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=.5, patience=gd.original.PLATEAU_EPOCHS - 1,
        threshold=cfg.early_stopping_min_delta, threshold_mode="abs", min_lr=gd.original.MIN_LR)
    initial_path = output / "initial.json"
    if initial_path.exists():
        initial = json.loads(initial_path.read_text(encoding="utf-8"))
    else:
        initial = preflight(net, waveguide, cfg)
        stock.json_write(initial_path, initial)
        stock.torch_write(output / "initial_model.pt", stock.state_copy(net))
    print("initial", json.dumps(initial, allow_nan=False), flush=True)
    completed = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        completed, waveguide.last_shift = saved["step"], saved["shift"]
        print(f"resuming after {completed} steps", flush=True)
    started = time.monotonic()
    for step in range(completed + 1, maximum + 1):
        coord = core.time_sample_stratified(torch.tensor(cfg.T), cfg.num_points, requires_grad=True,
                                           dtype=torch.float64)
        losses = gd.objective(net, waveguide, coord, cfg, "regular")
        total = float(losses["total"].detach())
        if not math.isfinite(total):
            raise FloatingPointError(f"Nonfinite total objective before step {step}")
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step(total)
        if step <= 3 or step % 100 == 0:
            row = dict(step=step, lr=optimizer.param_groups[0]["lr"], elapsed_seconds=time.monotonic()-started,
                       **{name: float(value.detach()) for name, value in losses.items()})
            with (output / "history.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row, allow_nan=False), flush=True)
        if step % CHECKPOINT_EVERY == 0 or step == maximum:
            verified = verify(net, waveguide, cfg, points=4096)
            entry = dict(step=step, lr=optimizer.param_groups[0]["lr"], **verified)
            stock.torch_write(output / f"step_{step:05d}.pt", stock.state_copy(net))
            stock.torch_write(checkpoint, dict(step=step, model=stock.state_copy(net), optimizer=optimizer.state_dict(),
                                               scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                                               shift=waveguide.last_shift))
            with (output / "checkpoints.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, allow_nan=False) + "\n")
            stock.json_write(output / "progress.json", entry)
            print("verified", json.dumps(entry, allow_nan=False), flush=True)

    final = verify(net, waveguide, cfg, output=output)
    stock.torch_write(output / "model.pt", stock.state_copy(net))
    result = dict(design=design, steps=maximum, initial=initial, final=final,
                  geometry=str(output / "geometry.npz"), projected_controls=str(output / "projected_controls.npz"))
    stock.json_write(finished, result)
    print("result", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, choices=DESIGNS)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 20000:
        parser.error("--steps must be between 1 and 20000")
    run(args.design, args.cpu, args.steps, args.smoke)
