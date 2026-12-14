"""Resume the geometry-consistent PINN with a second-order robustness loss."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import train as original
import torch
from overnight import atomic_replace

from response import propagate, target_fidelity_derivatives

d = original.d
Q1_WEIGHT = original.Q_WEIGHT
Q2_WEIGHT = 1e4
POWER_TARGET = .9999
STEPS = 50000


def seed_source(axis, start):
    recovery = ROOT / "overnight/two_mode_recovery" / axis
    if start == "A":
        if axis != "wavelength":
            recovery /= "candidate_1/selected"
        return recovery / "model.pt", None
    if axis == "wavelength":
        if start == "B":
            return ROOT / "wavelength/progress.pt", "best_model"
        return d.CHECKPOINT / "model.pt", None
    if start == "B":
        return ROOT / axis / "model.pt", None
    return ROOT / "overnight" / axis / "retry/initial_model.pt", None


def terminal_response(geo, xi, nominal, axis):
    first, second = d.project_derivatives(geo, xi, nominal, axis)
    return propagate(nominal, first, second, 1 / len(nominal))


def frozen_projection(*args):
    # The static-mode projection itself differentiates modal overlaps in order
    # to construct the moving-basis connection.
    with torch.enable_grad():
        return d.project(*args).detach()


def objective(net, dev, axis, collocation, legacy=False):
    gd = d.gd
    cfg = dev.config
    ns = len(collocation)
    seed = original.combine_seeds(dev.seed(collocation, True), dev.robust_seed)
    s = torch.cat((collocation, dev.robust_coordinate)).detach().requires_grad_()
    joint = dev.fields(net, s)
    shape = dev.shape(joint, s, seed, True)
    shift = dev.area_shift(dev.fields(net, dev.area_coordinate))
    geo = dev.geometry(shape, shift)
    admissible = original.resources(geo, dev.budget)
    xi = s.detach().flatten() / cfg.T
    projected = d.project(geo, xi)
    omega_x, omega_y, delta_g = projected[:ns].unbind(-1)
    scale = joint["scale"]
    first = {k: gd.derivative(joint[k], s, scale=scale) for k in d.CONTROL_KEYS}
    theta_prime, beta_prime = (first[k][:ns] for k in ("theta", "beta"))
    angles = {k: joint[k][:ns] for k in ("theta", "beta")}
    terms = gd.dynamics(angles, theta_prime, beta_prime, omega_x.view(-1, 1) / cfg.tf,
                        delta_g.view(-1, 1) / cfg.tf, omega_y.view(-1, 1) / cfg.tf, "regular")
    dynamics = cfg.lambda_dynamics * (5 * gd.residual_loss(terms["theta"], cfg.use_huber)
                                        + gd.residual_loss(terms["beta"], cfg.use_huber))
    delta_dd, omega_dd = (gd.derivative(first[k], s, scale=scale)[:ns] for k in ("delta", "omega"))
    theta = angles["theta"]
    regularization = (
        1e6 * torch.relu(-theta_prime).square().mean()
        + 1e7 * (torch.relu(-theta).mean() + torch.relu(theta - torch.pi).mean())
        + cfg.lambda_delta_dd * delta_dd.square().mean()
        + cfg.lambda_delta_max * joint["delta"][:ns].abs().max()
        + cfg.lambda_rabi_curvature * omega_dd.square().mean()
        + cfg.lambda_l2 * sum(p.square().sum() for p in net.parameters())
    )
    nominal = projected[ns:]
    state, tangent, curvature = terminal_response(tuple(value[ns:] for value in geo), xi[ns:], nominal, axis)
    fidelity, fidelity_p, fidelity_pp = target_fidelity_derivatives(state, tangent, curvature)
    state_q1 = d.transverse_response(state, tangent)
    q1, q2 = fidelity_p.square(), fidelity_pp.square()
    robustness = Q1_WEIGHT * state_q1 if legacy else Q1_WEIGHT * q1 + Q2_WEIGHT * q2
    total = dynamics + regularization + robustness
    return total, {
        "loss": float(total.detach()),
        "dynamics": float(dynamics.detach()),
        "regularization": float(regularization.detach()),
        "q1": float(q1.detach()),
        "q2": float(q2.detach()),
        "fidelity_first": float(fidelity_p.detach()),
        "fidelity_second": float(fidelity_pp.detach()),
        "state_q1": float(state_q1.detach()),
        "weighted_q1": Q1_WEIGHT * float(q1.detach()),
        "weighted_q2": Q2_WEIGHT * float(q2.detach()),
        "closed_target": float(fidelity.detach()),
        "spacing_shift_um": float(shift.detach()),
        **admissible,
    }


def verify(dev, net, axis, points=12800, finite_difference=False):
    xi = d.grid(points)
    geo = dev.sample(net, xi)
    limits = original.resources(geo, dev.budget)
    report = verify_geometry(geo, xi, axis, finite_difference)
    if abs(report["area_over_pi"] - dev.target_area / torch.pi) > 1e-5:
        raise ArithmeticError(f"Area matching failed for {axis}: {report}")
    return dict(report, target_area_over_pi=dev.target_area / torch.pi, **limits)


def verify_geometry(geo, xi, axis, finite_difference=False):
    nominal = frozen_projection(geo, xi)
    with torch.no_grad():
        first, second = d.project_derivatives(geo, xi, nominal, axis)
        state, tangent, curvature = propagate(nominal, first, second, 1 / len(xi))
        expected, expected_tangent = d.propagate(nominal, 1 / len(xi), first)
        torch.testing.assert_close(state, expected, rtol=2e-10, atol=2e-12)
        torch.testing.assert_close(tangent, expected_tangent, rtol=2e-10, atol=2e-12)
        second_norm_error = abs((torch.vdot(state, curvature) + torch.vdot(tangent, tangent)).real)
        if second_norm_error > 2e-10:
            raise ArithmeticError(f"Second-order norm conservation failed for {axis}: {second_norm_error}")
        fidelity, fidelity_p, fidelity_pp = target_fidelity_derivatives(state, tangent, curvature)
        report = dict(q1=float(fidelity_p.square()), q2=float(fidelity_pp.square()),
                      closed_target=float(fidelity), fidelity_first=float(fidelity_p),
                      fidelity_second=float(fidelity_pp),
                      state_q1=float(d.transverse_response(state, tangent)),
                      area_over_pi=float(nominal[:, 0].mean() / torch.pi),
                      second_norm_error=float(second_norm_error))
        if finite_difference:
            report.update(check_finite_difference(geo, xi, axis, fidelity, fidelity_p, fidelity_pp))
    return report


def check_finite_difference(geo, xi, axis, fidelity, fidelity_p, fidelity_pp):
    estimates = []
    for step in (.04, .02, .01):
        minus, plus = [d.propagate(frozen_projection(geo, xi, axis, p), 1 / len(xi))[0].abs().square()
                       for p in (-step, step)]
        estimates.append(torch.stack(((plus - minus) / (2 * step),
                                      ((plus - fidelity) + (minus - fidelity)) / step**2)))
    refined = (4 * estimates[-1] - estimates[-2]) / 3
    coarse = (4 * estimates[-2] - estimates[-3]) / 3
    analytic = torch.stack((fidelity_p, fidelity_pp))
    error, refinement = (refined - analytic).abs(), (refined - coarse).abs()
    tolerance = torch.maximum(analytic.new_tensor([2e-8, 2e-7]), 2e-3 * analytic.abs())
    if bool((torch.maximum(error, refinement) > tolerance).any()):
        raise ArithmeticError(f"Fidelity derivatives failed finite differences for {axis}: "
                              f"error={error.tolist()}, refinement={refinement.tolist()}, "
                              f"tolerance={tolerance.tolist()}")
    return dict(fd_steps=[.04, .02, .01], fd_first_error=float(error[0]),
                fd_second_error=float(error[1]), fd_step_halving_change=refinement.tolist(),
                fd_tolerance=tolerance.tolist())


def regression(net, dev, axis, collocation):
    old_loss, old = original.objective(net, dev, axis, collocation)
    stock_gradient = torch.autograd.grad(old_loss, tuple(net.parameters()))
    new_loss, new = objective(net, dev, axis, collocation, legacy=True)
    new_gradient = torch.autograd.grad(new_loss, tuple(net.parameters()))
    torch.testing.assert_close(new_loss, old_loss, rtol=2e-9, atol=1e-9)
    torch.testing.assert_close(new["state_q1"], old["q"], rtol=2e-9, atol=1e-12)
    torch.testing.assert_close(new["closed_target"], old["closed_target"], rtol=2e-10, atol=2e-12)
    for have, want in zip(new_gradient, stock_gradient, strict=True):
        torch.testing.assert_close(have, want, rtol=2e-6, atol=1e-5)
    return dict(legacy_loss_difference=float(abs(new_loss.detach() - old_loss.detach())),
                legacy_state_q1_difference=abs(new["state_q1"] - old["q"]),
                legacy_output_efficiency_difference=abs(new["closed_target"] - old["closed_target"]))


def qualifies(metrics, reference):
    return metrics["closed_target"] >= POWER_TARGET and metrics["q1"] < reference["q1"]


def robust_loss(metrics):
    return Q1_WEIGHT * metrics["q1"] + Q2_WEIGHT * metrics["q2"]


def champion_if_better(output, dev, examiner, pending, current_best, axis, reference):
    if pending is None:
        return current_best
    step, coarse, weights = pending
    examiner.load_state_dict(weights)
    dense = verify(dev, examiner, axis)
    if qualifies(dense, reference) and robust_loss(dense) < current_best:
        output.mkdir(exist_ok=True)
        original.export(dev, examiner, output)
        original.json_write(output / "verification.json", dict(
            completed_updates=step, efficiency_target=POWER_TARGET, reference=reference,
            second_derivative_below_reference=dense["q2"] < reference["q2"],
            training_grid=coarse, dense=dense))
        print(f"Qualified checkpoint: update {step}, Q1={dense['q1']:.6g}, "
              f"Q2={dense['q2']:.6g}, F={dense['closed_target']:.9f}", flush=True)
        return robust_loss(dense)
    return current_best


def train(args):
    original.cpu_setup(args.cpu)
    atomic_replace.install()
    axis = args.axis
    output = HERE / d.device_response.RUN_DIRECTORY / ("smoke" if args.smoke else "runs") / axis / args.start
    output.mkdir(parents=True, exist_ok=True)
    file, key = seed_source(axis, args.start)
    sources = (file, d.CHECKPOINT / "model.pt", ROOT / "train.py", ROOT / "device.py",
               HERE / "response.py", Path(d.gd.__file__), Path(d.analytic.__file__),
               Path(d.analytic.reference.__file__), Path(d.device_response.__file__), Path(__file__))
    manifest = dict(axis=axis, start=args.start, cpu=args.cpu, max_updates=args.steps,
                    start_path=str(file), checkpoint_key=key, q1_weight=Q1_WEIGHT, q2_weight=Q2_WEIGHT,
                    robustness_terms=["square of fidelity first derivative", "square of fidelity second derivative"],
                    nominal_efficiency_target=POWER_TARGET,
                    device_derivative_method=d.device_response.METHOD,
                    finite_difference_validation_step=original.FD_STEP,
                    config=asdict(original.config()),
                    sha256={str(path): sha256(path.read_bytes()).hexdigest() for path in sources})
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            if (output / "preflight.json").exists() or (output / "progress.pt").exists():
                raise ValueError(f"Run inputs or settings do not match {manifest_path}")
            original.json_write(manifest_path, manifest)
    else:
        original.json_write(manifest_path, manifest)
    completed = output / "completed_training.json"
    if completed.exists():
        print(completed.read_text(encoding="utf-8"), flush=True)
        return

    seed = torch.load(file, map_location="cpu", weights_only=True)
    net = d.make_model()
    net.load_state_dict(seed[key] if key else seed)
    examiner = d.make_model()
    dev = d.Device(d.AXES[axis], original.config())
    fixed = d.grid(original.COLLOCATION).view(-1, 1) * dev.config.T
    optimizer = torch.optim.Adam(net.parameters(), lr=d.gd.original.INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=.5, patience=d.gd.original.PLATEAU_EPOCHS - 1,
        threshold=dev.config.early_stopping_min_delta, threshold_mode="abs",
        min_lr=d.gd.original.MIN_LR)
    checkpoint = output / "progress.pt"
    preflight_path = output / "preflight.json"
    if preflight_path.exists():
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    else:
        xi = d.grid(12800)
        reference = verify_geometry(d.archived_geometry(d.AXES[axis], xi), xi, axis)
        preflight = dict(dense=verify(dev, net, axis, finite_difference=True), reference=reference,
                         endpoints=original.endpoints(dev, net))
        if args.smoke:
            preflight.update(regression(net, dev, axis, fixed))
        new_loss, preflight["training_grid"] = objective(net, dev, axis, fixed)
        gradient = torch.autograd.grad(new_loss, tuple(net.parameters()))
        if not all(torch.isfinite(g).all() for g in gradient):
            raise ArithmeticError(f"Nonfinite initial gradient for {axis}/{args.start}")
        original.json_write(preflight_path, preflight)
        print("preflight", json.dumps(preflight, allow_nan=False), flush=True)
    reference = preflight["reference"]

    torch.manual_seed(original.SEED)
    update = rejected = best_step = 0
    best_loss = preflight["training_grid"]["loss"]
    best_state = original.state_copy(net)
    best_passing = float("inf")
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True)
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        update, rejected, best_step, best_loss, best_state, best_passing = (
            saved[name] for name in ("updates", "rejected", "best_step", "best_loss",
                                     "best_model", "best_qualified_robust_loss"))
    rollback = original.state_copy(net)
    pending = None
    started = time.perf_counter()
    session_updates = update
    report = {}
    while update < args.steps:
        s = d.gd.core.time_sample_stratified(torch.tensor(dev.config.T), original.COLLOCATION,
                                            requires_grad=False, dtype=torch.float64)
        try:
            total, metrics = objective(net, dev, axis, s)
        except original.OutsideGeometry:
            net.load_state_dict(rollback)
            rate = optimizer.param_groups[0]["lr"]
            if rate <= d.gd.original.MIN_LR:
                raise
            optimizer.param_groups[0]["lr"] = max(d.gd.original.MIN_LR, rate * .5)
            rejected += 1
            continue
        if not math.isfinite(metrics["loss"]):
            raise FloatingPointError(f"{axis}/{args.start} nonfinite loss at update {update}")
        report = dict(axis=axis, start=args.start, cpu=args.cpu, metrics_at_updates=update,
                      max_updates=args.steps, rejected=rejected,
                      lr=optimizer.param_groups[0]["lr"], **metrics)
        candidate_loss = robust_loss(metrics)
        if (qualifies(metrics, reference) and candidate_loss < best_passing
                and (pending is None or candidate_loss < robust_loss(pending[1]))):
            pending = update, metrics, original.state_copy(net)
        saving = (update + 1) % original.CHECKPOINT_PERIOD == 0 or update + 1 == args.steps
        if saving:
            _, validation = objective(net, dev, axis, fixed)
            if validation["loss"] < best_loss:
                best_loss, best_step, best_state = validation["loss"], update, original.state_copy(net)
            report.update(validation_loss=validation["loss"], best_step=best_step)
        rollback = original.state_copy(net)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(), dev.config.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step(metrics["loss"])
        update += 1
        if update <= 5 or update % 25 == 0 or saving:
            elapsed = time.perf_counter() - started
            report.update(completed_updates=update, gradient_norm=float(gradient),
                          seconds_this_session=elapsed, seconds_per_update=elapsed / (update - session_updates),
                          status="training")
            original.json_write(output / "progress.json", report)
            with (output / "history.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(report, allow_nan=False) + "\n")
            print(json.dumps(report, allow_nan=False), flush=True)
        if saving:
            best_passing = champion_if_better(output / "qualified", dev, examiner, pending,
                                             best_passing, axis, reference)
            pending = None
            try:
                original.resources(dev.sample(net, d.grid(2048)), dev.budget)
            except original.OutsideGeometry:
                net.load_state_dict(rollback)
                optimizer.param_groups[0]["lr"] = max(d.gd.original.MIN_LR, optimizer.param_groups[0]["lr"] * .5)
            original.torch_write(checkpoint, dict(
                model=original.state_copy(net), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                rng=torch.get_rng_state(), updates=update, rejected=rejected, best_step=best_step, best_loss=best_loss,
                best_model=best_state, best_qualified_robust_loss=best_passing))
    net.load_state_dict(best_state)
    final = verify(dev, net, axis, finite_difference=True)
    original.export(dev, net, output)
    complete = dict(completed_updates=update, selected_step=best_step, fixed_validation_loss=best_loss,
                    initial=preflight["dense"], final=final, progress=report)
    original.json_write(completed, complete)
    original.json_write(output / "progress.json", dict(report, status="training_complete", final=final))
    print("complete", json.dumps(complete, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=tuple(d.AXES))
    parser.add_argument("--start", choices=("A", "B", "C"), default="A")
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    train(args)
