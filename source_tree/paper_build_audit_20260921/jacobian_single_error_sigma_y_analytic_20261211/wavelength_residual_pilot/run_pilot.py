"""Single-core waveguide wavelength pilot using residual-frame fidelity integrals."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "second_order")]

import train as original
import train_second_order as direct
import torch
from overnight import atomic_replace
from response import target_fidelity_derivatives

from residual_integrals import fidelity_derivatives

d = original.d
AXIS = "wavelength"
START = ROOT / "overnight/two_mode_recovery/wavelength/model.pt"
WEIGHT = 1e5
FLOOR = .9999
CURVATURE_TARGET = 1e-5
STEPS = 3000
SAVE_EVERY = 100


def response(geo, xi, nominal, theta, beta, theta_xi, beta_xi, beta_ports):
    first, second = d.project_derivatives(geo, xi, nominal, AXIS)
    state, tangent, curvature = fidelity_derivatives(
        nominal, first, second, theta.flatten(), beta.flatten(), theta_xi.flatten(),
        beta_xi.flatten(), beta_ports)
    return target_fidelity_derivatives(state, tangent, curvature)


def objective(net, dev, collocation, beta_ports, curvature_weight):
    gd, cfg = d.gd, dev.config
    ns = len(collocation)
    seed = original.combine_seeds(dev.seed(collocation, True), dev.robust_seed)
    coordinate = torch.cat((collocation, dev.robust_coordinate)).detach().requires_grad_()
    fields = dev.fields(net, coordinate)
    shape = dev.shape(fields, coordinate, seed, True)
    shift = dev.area_shift(dev.fields(net, dev.area_coordinate))
    geo = dev.geometry(shape, shift)
    resource = original.resources(geo, dev.budget)
    xi = coordinate.detach().flatten() / cfg.T
    projected = d.project(geo, xi)
    rx, ry, delta = projected[:ns].unbind(-1)
    scale = fields["scale"]
    first = {k: gd.derivative(fields[k], coordinate, scale=scale) for k in d.CONTROL_KEYS}
    angles = {k: fields[k][:ns] for k in ("theta", "beta")}
    theta_prime = first["theta"][:ns]
    terms = gd.dynamics(angles, theta_prime, first["beta"][:ns], rx[:, None] / cfg.tf,
                        delta[:, None] / cfg.tf, ry[:, None] / cfg.tf, "regular")
    dynamics = cfg.lambda_dynamics * (5 * gd.residual_loss(terms["theta"], cfg.use_huber)
                                        + gd.residual_loss(terms["beta"], cfg.use_huber))
    delta_dd, omega_dd = (gd.derivative(first[k], coordinate, scale=scale)[:ns]
                          for k in ("delta", "omega"))
    theta = angles["theta"]
    regularization = (
        1e6 * torch.relu(-theta_prime).square().mean()
        + 1e7 * (torch.relu(-theta).mean() + torch.relu(theta - torch.pi).mean())
        + cfg.lambda_delta_dd * delta_dd.square().mean()
        + cfg.lambda_delta_max * fields["delta"][:ns].abs().max()
        + cfg.lambda_rabi_curvature * omega_dd.square().mean()
        + cfg.lambda_l2 * sum(p.square().sum() for p in net.parameters())
    )
    fidelity, slope, curvature = response(
        tuple(value[ns:] for value in geo), xi[ns:], projected[ns:],
        fields["theta"][ns:], fields["beta"][ns:], cfg.tf * first["theta"][ns:],
        cfg.tf * first["beta"][ns:], beta_ports)
    robust = WEIGHT * slope.square() + curvature_weight * curvature.square()
    loss = dynamics + regularization + robust
    metrics = dict(loss=loss, dynamics=dynamics, regularization=regularization,
                   robust_loss=robust, closed_target=fidelity, fidelity_first=slope,
                   fidelity_second=curvature)
    return loss, dict({name: float(value.detach()) for name, value in metrics.items()}, **resource)


def verify_integrals(dev, net, beta_ports, points):
    xi = d.grid(points)
    geo = dev.sample(net, xi)
    nominal = direct.frozen_projection(geo, xi)
    blocks = []
    for t in xi.split(1024):
        s = (t[:, None] * dev.config.T).detach().requires_grad_()
        fields = dev.fields(net, s)
        theta, beta = fields["theta"], fields["beta"]
        theta_xi = d.gd.derivative(theta, s, scale=1 / dev.config.T)
        beta_xi = d.gd.derivative(beta, s, scale=1 / dev.config.T)
        blocks.append(torch.cat((theta, beta, theta_xi, beta_xi), dim=1).detach())
    with torch.no_grad():
        return torch.stack(response(geo, xi, nominal, *torch.cat(blocks).T, beta_ports))


def initial_checks(dev, net, beta_ports):
    seed = direct.verify(dev, net, AXIS, points=8192, finite_difference=True)
    expected = torch.tensor([seed["closed_target"], seed["fidelity_first"], seed["fidelity_second"]])
    errors = {}
    for points in (512, 2048, 8192):
        sample = verify_integrals(dev, net, beta_ports, points)
        difference = (sample - expected).abs()
        errors[str(points)] = dict(integral=sample.tolist(), absolute_difference=difference.tolist())
    tolerance = torch.tensor([2e-8, 2e-8, 5e-8])
    if bool((difference > tolerance).any()):
        raise ArithmeticError(f"Residual integrals and direct propagation disagree: {errors}")
    return dict(baseline=seed, quadrature_comparison=errors)


def penalties(metrics, curvature_weight):
    return (abs(metrics["fidelity_second"]),
            metrics["fidelity_first"]**2 + (curvature_weight / WEIGHT) * metrics["fidelity_second"]**2)


def save_candidates(dev, inspector, candidates, best, output, curvature_weight):
    for family, candidate in candidates.items():
        step, weights, _ = candidate
        inspector.load_state_dict(weights)
        dense = direct.verify(dev, inspector, AXIS, points=4096)
        index = 0 if family == "curvature" else 1
        score = penalties(dense, curvature_weight)[index]
        if dense["closed_target"] >= FLOOR and score < best[family]["score"]:
            best[family] = dict(step=step, score=score, verification=dense)
            path = output / family
            path.mkdir(exist_ok=True)
            original.torch_write(path / "model.pt", weights)
            original.json_write(path / "verification.json", best[family])
            print("qualified", family, json.dumps(best[family], allow_nan=False), flush=True)


def scan_curves(dev, net, output):
    xi = d.grid(4096)
    profiles = {"reference": d.archived_geometry(dev.budget, xi)}
    for label, file in (("initial", START), ("selected", output / "curvature/model.pt")):
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        profiles[label] = dev.sample(net, xi)
    summary = {}
    with (output / "fidelity_scan.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("design", "offset_nm", "fidelity"))
        writer.writeheader()
        for label, profile in profiles.items():
            scan = {}
            for nm in range(-100, 101, 5):
                projected = direct.frozen_projection(profile, xi, AXIS, nm / 10)
                state = d.propagate(projected, 1 / len(xi))
                scan[nm] = float(state[0].abs().square())
                writer.writerow(dict(design=label, offset_nm=nm, fidelity=scan[nm]))
            limits = []
            for sign in (-1, 1):
                if scan[0] < .99:
                    limits.append(None)
                    continue
                first_fail = next((nm for nm in range(sign * 5, sign * 105, sign * 5)
                                   if scan[nm] < .99), None)
                if first_fail is None:
                    limits.append(dict(offset_nm=sign * 100, scan_limited=True))
                else:
                    passed = first_fail - sign * 5
                    crossing = passed + (first_fail - passed) * ((.99 - scan[passed])
                                                                / (scan[first_fail] - scan[passed]))
                    limits.append(dict(offset_nm=crossing, scan_limited=False))
            summary[label] = dict(nominal=scan[0], left_99=limits[0], right_99=limits[1],
                                  efficiency_at_45nm=[scan[-45], scan[45]])
    return summary


def run(cpu, steps, check_only, curvature_weight):
    original.cpu_setup(cpu)
    atomic_replace.install()
    run_root = HERE / d.device_response.RUN_DIRECTORY
    output = run_root if curvature_weight == WEIGHT else run_root / f"curvature_weight_{curvature_weight:.12g}"
    output.mkdir(parents=True, exist_ok=True)
    if not check_only and (output / "result.json").exists():
        print((output / "result.json").read_text(encoding="utf-8"), flush=True)
        return
    cfg = original.config()
    dev = d.Device(d.AXES[AXIS], cfg)
    net = d.make_model()
    initial_weights = torch.load(START, map_location="cpu", weights_only=True)
    net.load_state_dict(initial_weights)
    endpoints = original.endpoints(dev, net)
    beta_ports = next(net.parameters()).new_tensor(endpoints["beta"])
    verified = initial_checks(dev, net, beta_ports)
    original.json_write(output / "preflight.json", verified)
    print("preflight", json.dumps(verified, allow_nan=False), flush=True)
    if check_only:
        return
    checkpoint = output / "progress.pt"
    manifest_path = output / "manifest.json"
    files = (START, Path(__file__), HERE / "residual_integrals.py", ROOT / "device.py",
             ROOT / "geometry_dynamics.py", Path(d.analytic.__file__),
             Path(d.analytic.reference.__file__), Path(d.device_response.__file__),
             ROOT / "second_order" / "response.py")
    manifest = dict(axis=AXIS, max_updates=steps, cpu=cpu, first_weight=WEIGHT,
                    curvature_weight=curvature_weight, fidelity_floor=FLOOR,
                    curvature_target=CURVATURE_TARGET, collocation=original.COLLOCATION,
                    device_derivative_method=d.device_response.METHOD,
                    finite_difference_validation_step=original.FD_STEP,
                    sha256={str(file): sha256(file.read_bytes()).hexdigest() for file in files})
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Pilot input differs from {manifest_path}")
    original.json_write(manifest_path, manifest)
    optimizer = torch.optim.Adam(net.parameters(), lr=d.gd.original.INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=.5, patience=d.gd.original.PLATEAU_EPOCHS - 1,
        threshold=cfg.early_stopping_min_delta, threshold_mode="abs", min_lr=d.gd.original.MIN_LR)
    inspector = d.make_model()
    torch.manual_seed(original.SEED)
    step = rejected = 0
    best = {k: dict(step=0, score=score, verification=verified["baseline"])
            for k, score in zip(("curvature", "derivatives"),
                                penalties(verified["baseline"], curvature_weight), strict=True)}
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True)
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        step, rejected, best = saved["steps"], saved["rejected"], saved["best"]
    else:
        for family in best:
            path = output / family
            path.mkdir(exist_ok=True)
            original.torch_write(path / "model.pt", initial_weights)
            original.json_write(path / "verification.json", best[family])

    pending = {}
    start_step = step
    started = time.perf_counter()
    rollback = original.state_copy(net)
    while step < steps:
        collocation = d.gd.core.time_sample_stratified(torch.tensor(cfg.T), original.COLLOCATION,
                                                      requires_grad=False, dtype=torch.float64)
        try:
            loss, metrics = objective(net, dev, collocation, beta_ports, curvature_weight)
        except original.OutsideGeometry:
            net.load_state_dict(rollback)
            rate = optimizer.param_groups[0]["lr"]
            if rate <= d.gd.original.MIN_LR:
                raise
            optimizer.param_groups[0]["lr"] = max(d.gd.original.MIN_LR, rate * .5)
            rejected += 1
            continue
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Nonfinite pilot result at step {step}")
        if metrics["closed_target"] >= FLOOR - 2e-5:
            for family, score in zip(best, penalties(metrics, curvature_weight), strict=True):
                if score < best[family]["score"] and (family not in pending or score < pending[family][2]):
                    pending[family] = (step, original.state_copy(net), score)

        used_lr = optimizer.param_groups[0]["lr"]
        rollback = original.state_copy(net)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step(metrics["loss"])
        step += 1
        if step <= 5 or step % 25 == 0 or step == steps:
            elapsed = time.perf_counter() - started
            event = dict(steps=step, evaluated_step=step-1, lr=used_lr, rejected=rejected,
                         seconds_per_update=elapsed / (step-start_step), gradient_norm=float(norm), **metrics)
            original.json_write(output / "progress.json", event)
            with (output / "history.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(event, allow_nan=False) + "\n")
            print(json.dumps(event, allow_nan=False), flush=True)
        if step % SAVE_EVERY == 0 or step == steps:
            save_candidates(dev, inspector, pending, best, output, curvature_weight)
            pending.clear()
            original.torch_write(checkpoint, dict(
                steps=step, rejected=rejected, best=best, model=original.state_copy(net),
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=torch.get_rng_state()))
            if best["curvature"]["score"] <= CURVATURE_TARGET:
                inspector.load_state_dict(torch.load(output / "curvature/model.pt", weights_only=True))
                reached = direct.verify(dev, inspector, AXIS, finite_difference=True)
                if reached["closed_target"] >= FLOOR and abs(reached["fidelity_second"]) <= CURVATURE_TARGET:
                    break

    for index, (family, record) in enumerate(best.items()):
        path = output / family
        inspector.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        record["verification"] = direct.verify(dev, inspector, AXIS, finite_difference=True)
        record["score"] = penalties(record["verification"], curvature_weight)[index]
        original.export(dev, inspector, path)
        original.json_write(path / "verification.json", record)
    curve = scan_curves(dev, inspector, output)
    selected = best["curvature"]["verification"]
    result = dict(steps=step, first_weight=WEIGHT, curvature_weight=curvature_weight,
                  target_met=selected["closed_target"] >= FLOOR
                  and abs(selected["fidelity_second"]) <= CURVATURE_TARGET,
                  baseline=verified["baseline"], best=best, scan=curve)
    original.json_write(output / "result.json", result)
    print("result", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--curvature-weight", type=float, default=WEIGHT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= STEPS:
        parser.error(f"--steps must be between 1 and {STEPS}")
    if not math.isfinite(args.curvature_weight) or args.curvature_weight <= 0:
        parser.error("--curvature-weight must be a positive finite number")
    run(args.cpu, args.steps, args.check_only, args.curvature_weight)
