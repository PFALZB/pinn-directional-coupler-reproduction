"""Continue the paper's final birobust stage with an independent, smooth phase."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "two_level_flip_robust"
PHASE_SOURCE = HERE.parent / "sigma_y_phase_only_20261130"
sys.path[:0] = [str(ROOT), str(PHASE_SOURCE)]
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "matplotlib_cache"))

import numpy as np
import torch

import phase_core
import run_four_output_residual as nominal
import run_four_output_robust_100k as original
import two_level_symmetric_robust as core


OUTPUT = HERE / "run"
PROGRESS = OUTPUT / "progress.pt"
MATCHED_STEPS = 74000
SEED = 9733


class PhasePINN(core.PINN):
    def __init__(self):
        super().__init__(output_dim=4, hidden_layers=5, neurons=120)
        self.phase_head = torch.nn.Linear(120, 1)
        torch.nn.init.zeros_(self.phase_head.weight)
        torch.nn.init.zeros_(self.phase_head.bias)

    def forward(self, s):
        x = s
        for layer in self.hidden_layers:
            x = torch.tanh(layer(x))
        return torch.cat((self.output_layer(x), self.phase_head(x)), dim=1)

    def phase_tangent(self, s, T):
        xi = s / T
        return 16.0 * xi.square() * (1.0 - xi).square() * self(s)[:, 4:5]


def loss_arguments(config):
    return dict(
        robust_kind="both", tf=config.tf, omega_max=config.omega_max,
        Delta_scale=config.Delta_scale, control_family=config.control_family,
        rabi_area_target=config.rabi_area_target,
        area_quadrature_points=config.area_quadrature_points,
        delta_endpoint=config.delta_endpoint, lambda_dynamics=config.lambda_dynamics,
        lambda_theta=5.0, lambda_beta=1.0, lambda_l2=config.lambda_l2,
        use_huber=config.use_huber, huber_delta_theta=1.0e-3, huber_delta_beta=1.0e-3,
        lambda_robust_detuning=config.lambda_robust_detuning,
        lambda_robust_rabi=config.lambda_robust_rabi,
        lambda_delta_dd=config.lambda_delta_dd, lambda_delta_max=config.lambda_delta_max,
        lambda_rabi_smooth=config.lambda_rabi_smooth,
        lambda_rabi_curvature=config.lambda_rabi_curvature,
        lambda_rabi_negative=config.lambda_rabi_negative,
        lambda_energy=config.lambda_energy, lambda_terminal_fidelity=0.0,
    )


def phase_loss(model, T, s, arguments):
    # Keep Omega as the real coupling whose integral and geometry map are fixed.
    # The imaginary coupling is Omega*tan(phi) in the upper-right matrix entry.
    def imaginary_coupling(fields, _omega_prime, _delta_prime):
        return fields["omega"] * model.phase_tangent(s, T)

    return phase_core.loss_function(model, T, s, transverse_y=imaginary_coupling, **arguments)


def controls(model, config, points=400, *, xi=None):
    T = torch.tensor(config.T)
    if xi is None:
        xi = (torch.arange(points) + 0.5) / points
    s = (T * xi).reshape(-1, 1).requires_grad_(True)
    fields = nominal.build(model, s, config)
    theta, beta, omega, delta = (fields[name] for name in ("theta", "beta", "omega", "delta"))
    tangent = model.phase_tangent(s, T)
    phase = torch.atan(tangent)
    omega_y = omega * tangent
    sin_term, cos_term = phase_core.transverse_quadratures(omega, beta, omega_y)
    gamma_prime = -cos_term / torch.sin(theta)

    def derivative(value):
        return torch.autograd.grad(value.sum(), s, retain_graph=True)[0] / fields["scale"]

    theta_residual = derivative(theta) + sin_term
    beta_residual = derivative(beta) - delta - gamma_prime * torch.cos(theta)
    return {
        key: value.detach().reshape(-1).cpu().numpy()
        for key, value in dict(
            t=fields["t_phys"], theta=theta, beta=beta, omega=omega, delta=delta,
            omega_y=omega_y, phi=phase, phi_prime=derivative(phase),
            gamma_prime=gamma_prime,
            gamma=core.integrate_gamma_trapz(fields["t_phys"], gamma_prime, 0.0),
            theta_residual=theta_residual, beta_residual=beta_residual,
        ).items()
    }


def phase_endpoints(model, config):
    T = torch.tensor(config.T)
    s = torch.tensor([[0.0], [config.T]], requires_grad=True)
    phase = torch.atan(model.phase_tangent(s, T))
    derivative = torch.autograd.grad(phase.sum(), s)[0] * T
    values = phase.detach().flatten().tolist()
    slopes = derivative.detach().flatten().tolist()
    if any(values + slopes):
        raise AssertionError(f"Phase endpoint values or slopes are not zero: {values}, {slopes}")
    return {"phi": values, "dphi_dxi": slopes}


def verify(model, old_model, config):
    T = torch.tensor(config.T)
    s = core.time_sample_stratified(T, config.num_points, requires_grad=True, dtype=T.dtype)
    arguments = loss_arguments(config)
    expected = core.loss_function(old_model, T, s, **arguments)
    actual = phase_loss(model, T, s, arguments)
    output_error = max(float((a - b).detach().abs().max()) for a, b in zip(actual, expected, strict=True))
    expected_grad = torch.autograd.grad(expected[0], tuple(old_model.parameters()))
    actual_grad = torch.autograd.grad(actual[0], tuple(model.parameters()))
    gradient_error = max(float((a - b).abs().max()) for a, b in zip(actual_grad[:-2], expected_grad, strict=True))
    if output_error > 1e-10 or gradient_error > 1e-9:
        raise AssertionError(f"Phase-off equivalence failed: {output_error=}, {gradient_error=}")

    # Stress the mask with a finite nonzero interior phase and probe both ports.
    xi = torch.cat((torch.logspace(-4, -1, 81), 1.0 - torch.logspace(-1, -4, 81)))
    baseline = controls(model, config, xi=xi)
    with torch.no_grad():
        model.phase_head.bias.fill_(0.25)
    try:
        endpoint_values = phase_endpoints(model, config)
        probe = controls(model, config, xi=xi)
        stress = phase_loss(model, T, s, arguments)[0]
        stress_gradients = torch.autograd.grad(stress, tuple(model.parameters()))
        if not math.isfinite(float(stress.detach())) or not all(torch.isfinite(g).all() for g in stress_gradients):
            raise FloatingPointError("Nonfinite test loss or gradient")
        max_beta_change = float(np.max(np.abs(probe["beta_residual"] - baseline["beta_residual"])))
        port_change = max(abs(probe["beta_residual"] - baseline["beta_residual"])[[0, -1]])
        if not np.isfinite(max_beta_change) or port_change > 1e-2:
            raise FloatingPointError(f"Nonzero phase failed the endpoint probe: {port_change}")
    finally:
        with torch.no_grad():
            model.phase_head.bias.zero_()

    return {
        "phase_off_max_output_error": output_error,
        "phase_off_max_existing_parameter_gradient_error": gradient_error,
        "initial_phase_head_gradient_norm": math.hypot(*(float(g.norm()) for g in actual_grad[-2:])),
        "nonzero_phase_test": endpoint_values,
        "max_beta_residual_change_over_port_probes": max_beta_change,
        "beta_residual_change_at_nearest_probe": float(port_change),
        "nonzero_phase_loss_and_gradient_finite": True,
    }


def configuration():
    config_path = Path(__file__).resolve().parents[3] / "config/training_config.json"
    values = json.loads(config_path.read_text(encoding="utf-8"))
    return replace(core.TrainConfig(**values), print_interval=500)


def sources():
    return {path.name: original.previous.sha256(path) for path in (
        Path(__file__), Path(core.__file__), Path(phase_core.__file__), Path(original.__file__),
    )}


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def train(model, config):
    optimizer = torch.optim.Adam(model.parameters(), lr=original.INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=original.PLATEAU_EPOCHS - 1,
        threshold=config.early_stopping_min_delta, threshold_mode="abs", min_lr=original.MIN_LR,
    )
    history = {key: [] for key in ("total_loss", "dynamics_loss", "robustness_loss", "learning_rate")}
    best_loss, best_epoch, best_state = math.inf, -1, None
    start, elapsed_before = 0, 0.0
    hashes = sources()
    if PROGRESS.exists():
        saved = torch.load(PROGRESS, weights_only=False)
        if saved["source_sha256"] != hashes:
            raise RuntimeError("Sources differ from the saved training progress")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        best_loss, best_epoch, best_state = saved["best_loss"], saved["best_epoch"], saved["best_model"]
        start, elapsed_before = saved["updates"], saved["elapsed_s"]
        torch.set_rng_state(saved["torch_rng"])
        print(f"Resuming after {start} updates", flush=True)

    T = torch.tensor(config.T)
    arguments = loss_arguments(config)
    started = time.monotonic()
    for epoch in range(start, config.num_epochs):
        s = core.time_sample_stratified(T, config.num_points, requires_grad=True, dtype=T.dtype)
        result = phase_loss(model, T, s, arguments)
        loss = float(result[0].detach())
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite objective after {epoch} updates")
        if loss + config.early_stopping_min_delta < best_loss:
            best_loss, best_epoch, best_state = loss, epoch, original.state_copy(model)
        optimizer.zero_grad(set_to_none=True)
        result[0].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
        if not math.isfinite(float(norm)):
            raise FloatingPointError(f"Nonfinite gradient after {epoch} updates")
        optimizer.step()
        scheduler.step(loss)
        lr = optimizer.param_groups[0]["lr"]
        updates = epoch + 1
        history["total_loss"].append(loss)
        history["dynamics_loss"].append(float(result[4].detach()))
        history["robustness_loss"].append(float(result[5].detach()))
        history["learning_rate"].append(lr)

        if updates == MATCHED_STEPS:
            atomic_save(best_state, OUTPUT / "model_best_through_74000.pt")
        if updates % original.CHECKPOINT_EVERY == 0 or updates == config.num_epochs:
            elapsed = elapsed_before + time.monotonic() - started
            progress = dict(updates=updates, budget=config.num_epochs, best_step=best_epoch + 1,
                            best_loss=best_loss, loss=loss, learning_rate=lr, elapsed_s=elapsed)
            atomic_save(dict(
                **progress, best_epoch=best_epoch, model=original.state_copy(model),
                best_model=best_state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                history=history, torch_rng=torch.get_rng_state(), source_sha256=hashes,
            ), PROGRESS)
            (OUTPUT / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(json.dumps(progress), flush=True)

    model.load_state_dict(best_state)
    return history, best_epoch, best_loss


def propagate(data, tf, *, detuning_offset=0.0, relative_coupling=0.0):
    """Propagate in the (right, left) basis with fixed transverse phase."""
    offset, factor = np.broadcast_arrays(np.asarray(detuning_offset), 1.0 + np.asarray(relative_coupling))
    right, left = np.zeros(offset.shape, dtype=complex), np.ones(offset.shape, dtype=complex)
    half_dt = 0.5 * tf / len(data["omega"])
    for real, imag, detuning in zip(data["omega"], data["omega_y"], data["delta"], strict=True):
        off_diagonal = (real + 1j * imag) * factor
        diagonal = detuning + offset
        angle = half_dt * np.hypot(abs(off_diagonal), diagonal)
        c, s = np.cos(angle), -1j * half_dt * np.sinc(angle / np.pi)
        right, left = (c + s * diagonal) * right + s * off_diagonal * left, (
            s * off_diagonal.conjugate() * right + (c - s * diagonal) * left
        )
    norm_error = float(np.max(np.abs(abs(right)**2 + abs(left)**2 - 1.0)))
    if norm_error > 1e-10:
        raise AssertionError(f"Two-level propagation norm error: {norm_error:.3e}")
    return abs(right)**2


def export(model, config, stem):
    sampled = controls(model, config, points=original.EXPORT_POINTS)
    dense = controls(model, config, points=4000)
    for data in (sampled, dense):
        if not all(np.isfinite(value).all() for value in data.values()) or np.min(data["omega"]) <= 0.0:
            raise FloatingPointError("The final model has invalid controls")
    area = float(sampled["omega"].mean() * config.tf)
    if not math.isclose(area, config.rabi_area_target, abs_tol=1e-10, rel_tol=0.0):
        raise AssertionError(f"Real coupling area is {area:.16g}")
    np.savez_compressed(OUTPUT / f"{stem}.npz", **sampled, tf=config.tf)
    return {
        "real_coupling_area": area,
        "phase_endpoints": phase_endpoints(model, config),
        "original_control_endpoints": nominal.endpoint_values(model, config),
        "max_abs_phi": float(np.max(np.abs(dense["phi"]))),
        "max_abs_imaginary_coupling": float(np.max(np.abs(dense["omega_y"]))),
        "fidelity_phase_on_400": float(propagate(sampled, config.tf)),
        "fidelity_phase_on_4000": float(propagate(dense, config.tf)),
        "fidelity_real_controls_4000": float(core.final_fidelity_from_controls(
            dense["omega"], dense["delta"], config.tf / len(dense["omega"]),
        )),
        "theta_residual_rms": float(np.sqrt(np.mean(dense["theta_residual"]**2))),
        "beta_residual_rms": float(np.sqrt(np.mean(dense["beta_residual"]**2))),
        "robustness_measures": original.previous.robust_measures(dense, config.tf),
    }


def main(check_only=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = configuration()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    old_model = core.PINN(output_dim=4, hidden_layers=5, neurons=120)
    checkpoint = original.INITIAL_RUN / "model.pt"
    old_model.load_state_dict(torch.load(checkpoint, weights_only=True))
    training_rng = torch.get_rng_state()
    model = PhasePINN()
    model.load_state_dict(old_model.state_dict(), strict=False)
    preflight = verify(model, old_model, config)
    print(json.dumps(preflight, indent=2), flush=True)
    if check_only:
        return
    if (OUTPUT / "manifest.json").exists():
        raise FileExistsError(f"Training already completed in {OUTPUT}")
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    torch.set_rng_state(training_rng)
    history, best_epoch, best_loss = train(model, config)
    atomic_save(model.state_dict(), OUTPUT / "model.pt")
    metrics = export(model, config, "controls")
    model.load_state_dict(torch.load(OUTPUT / "model_best_through_74000.pt", weights_only=True))
    matched_metrics = export(model, config, "controls_matched_74000")
    np.savez_compressed(OUTPUT / "training_history.npz", **history)
    manifest = dict(
        configuration=asdict(config), completed_steps=len(history["total_loss"]),
        best_step=best_epoch + 1, best_loss=best_loss, matched_steps=MATCHED_STEPS,
        initial_checkpoint=str(checkpoint), initial_checkpoint_sha256=original.previous.sha256(checkpoint),
        source_sha256=sources(), metrics=metrics, matched_step_metrics=matched_metrics,
    )
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Run equivalence and endpoint checks")
    main(parser.parse_args().check_only)
