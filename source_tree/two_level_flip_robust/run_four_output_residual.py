"""One four-output, reflection-free nominal inversion run.

The objective has the same terms and Huber-plus-maximum dynamics residual as
the current manuscript. This run changes their weights: dynamics 1e4,
both robustness weights zero, Delta/Omega curvature and parameter L2 1e-7.
Terminal fidelity is never used for training or checkpoint selection.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import two_level_symmetric_robust as core


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "runs" / "four_output_nominal_residual_20260929"
PI = math.pi
EXPORT_POINTS = 400


def config_for_run() -> core.TrainConfig:
    return core.TrainConfig(
        T=2.0,
        tf=3.0,
        omega_max=PI,
        Delta_scale=3.0 * PI,
        control_family="area_matched_four_output",
        rabi_area_target=3.0 * PI,
        area_quadrature_points=EXPORT_POINTS,
        delta_endpoint=2.0 * PI,
        num_epochs=6000,
        num_points=512,
        lr=1.0e-4,
        clip_norm=1.0,
        lambda_dynamics=1.0e4,
        lambda_robust_detuning=0.0,
        lambda_robust_rabi=0.0,
        lambda_delta_dd=1.0e-7,
        lambda_delta_max=1.0,
        lambda_rabi_smooth=0.0,
        lambda_rabi_curvature=1.0e-7,
        lambda_rabi_negative=0.0,
        lambda_l2=1.0e-7,
        lambda_energy=0.0,
        lambda_terminal_fidelity=0.0,
        adaptive_balance=False,
        use_huber=True,
        early_stopping_patience=1000,
        device="cpu",
    )


def build(model: core.PINN, s: torch.Tensor, config: core.TrainConfig):
    return core.build_functions(
        model, s, torch.tensor(config.T), config.tf, config.omega_max,
        config.Delta_scale, control_family=config.control_family,
        rabi_area_target=config.rabi_area_target,
        area_quadrature_points=config.area_quadrature_points,
        delta_endpoint=config.delta_endpoint,
    )


def endpoint_values(model: core.PINN, config: core.TrainConfig) -> dict[str, list[float]]:
    s = torch.tensor([[0.0], [config.T]], requires_grad=True)
    fields = build(model, s, config)
    result = {}
    for name in ("theta", "beta", "omega", "delta"):
        values = fields[name]
        slopes = torch.autograd.grad(values.sum(), s, retain_graph=True)[0]
        result[name] = [float(x) for x in values.detach().flatten()]
        result[name + "_prime"] = [float(x) for x in (slopes / (config.tf / config.T)).detach().flatten()]
    return result


def area_value(model: core.PINN, config: core.TrainConfig) -> float:
    s = ((torch.arange(EXPORT_POINTS) + 0.5) * config.T / EXPORT_POINTS).view(-1, 1)
    return float(build(model, s, config)["omega"].detach().mean() * config.tf)


def verify_construction(model: core.PINN, config: core.TrainConfig) -> dict:
    endpoints = endpoint_values(model, config)
    expected = {
        "theta": [0.0, PI],
        "theta_prime": [0.0, 0.0],
        "beta": [-PI / 2, -PI / 2],
        "beta_prime": [-PI / 2, PI / 2],
        "omega": [0.0, 0.0],
        "omega_prime": [0.0, 0.0],
        "delta": [-2 * PI, 2 * PI],
    }
    for name, target in expected.items():
        if not np.allclose(endpoints[name], target, atol=1e-10, rtol=0.0):
            raise AssertionError(f"{name}: {endpoints[name]} != {target}")
    area = area_value(model, config)
    if not math.isclose(area, 3 * PI, abs_tol=1e-10, rel_tol=0.0):
        raise AssertionError(f"signed area {area} != 3*pi")

    # A change to the Delta head must change its endpoint derivatives while
    # leaving the prescribed endpoint values untouched.
    with torch.no_grad():
        model.output_layer.bias[1] += 0.1
    try:
        shifted = endpoint_values(model, config)
    finally:
        with torch.no_grad():
            model.output_layer.bias[1] -= 0.1
    if np.allclose(shifted["delta_prime"], endpoints["delta_prime"], atol=1e-10):
        raise AssertionError("Delta endpoint derivatives are not free")
    if not np.allclose(shifted["delta"], endpoints["delta"], atol=1e-10):
        raise AssertionError("Delta endpoint values changed under network perturbation")

    s = core.time_sample_stratified(
        torch.tensor(config.T), 64, requires_grad=True, dtype=torch.float64
    )
    losses = core.loss_function(
        model, torch.tensor(config.T), s, robust_kind="both",
        tf=config.tf, omega_max=config.omega_max,
        Delta_scale=config.Delta_scale, control_family=config.control_family,
        rabi_area_target=config.rabi_area_target,
        area_quadrature_points=config.area_quadrature_points,
        delta_endpoint=config.delta_endpoint,
        lambda_dynamics=config.lambda_dynamics,
        lambda_theta=5.0, lambda_beta=1.0, lambda_l2=config.lambda_l2,
        lambda_robust_detuning=0.0, lambda_robust_rabi=0.0,
        lambda_delta_dd=config.lambda_delta_dd,
        lambda_delta_max=config.lambda_delta_max,
        lambda_rabi_curvature=config.lambda_rabi_curvature,
    )
    model.zero_grad(set_to_none=True)
    losses[4].backward()
    head_gradients = [
        float(x) for x in model.output_layer.weight.grad.norm(dim=1).detach()
    ]
    if not all(math.isfinite(x) and x > 0.0 for x in head_gradients):
        raise AssertionError(f"a network output is absent from dynamics: {head_gradients}")
    initial_dynamics_loss = float(losses[4].detach())
    if not math.isfinite(initial_dynamics_loss) or initial_dynamics_loss <= 0.0:
        raise AssertionError("dynamics residual is zero or nonfinite before optimization")
    model.zero_grad(set_to_none=True)
    return {
        "initial_endpoints": endpoints,
        "delta_prime_after_delta_head_shift": shifted["delta_prime"],
        "initial_area": area,
        "initial_dynamics_loss": initial_dynamics_loss,
        "dynamics_head_gradient_norms": head_gradients,
    }


def dense_residuals(model: core.PINN, config: core.TrainConfig):
    s = core.time_sample_stratified(
        torch.tensor(config.T), 2048, requires_grad=True, dtype=torch.float64
    )
    fields = build(model, s, config)
    theta = fields["theta"]
    beta = fields["beta"]
    omega = fields["omega"]
    delta = fields["delta"]
    scale = config.tf / config.T
    theta_prime = torch.autograd.grad(theta.sum(), s, retain_graph=True)[0] / scale
    beta_prime = torch.autograd.grad(beta.sum(), s)[0] / scale
    r_theta = theta_prime + omega * torch.sin(beta)
    r_beta = beta_prime + omega * torch.cos(beta) / torch.tan(theta) - delta
    arrays = {
        "xi": fields["t_phys"].detach().flatten().numpy(),
        "theta": theta.detach().flatten().numpy(),
        "beta": beta.detach().flatten().numpy(),
        "omega": omega.detach().flatten().numpy(),
        "delta": delta.detach().flatten().numpy(),
        "r_theta": r_theta.detach().flatten().numpy(),
        "r_beta": r_beta.detach().flatten().numpy(),
    }
    measure = np.sqrt(arrays["r_theta"]**2 + np.sin(arrays["theta"])**2 * arrays["r_beta"]**2)
    metrics = {
        "theta_residual_rms": float(np.sqrt(np.mean(arrays["r_theta"]**2))),
        "theta_residual_max": float(np.max(np.abs(arrays["r_theta"]))),
        "beta_residual_rms": float(np.sqrt(np.mean(arrays["r_beta"]**2))),
        "beta_residual_max": float(np.max(np.abs(arrays["r_beta"]))),
        "state_error_bound_estimate": float(0.5 * np.trapezoid(measure, arrays["xi"])),
    }
    return arrays, metrics


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {OUTPUT}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.random.seed(9733)
    torch.manual_seed(9733)
    config = config_for_run()
    model = core.PINN(output_dim=4, hidden_layers=5, neurons=120)
    core.init_near_zero_output(model)
    preflight = verify_construction(model, config)
    print("Preflight:", json.dumps(preflight, indent=2), flush=True)

    history, _ = core.train_model(model, robust_kind="both", config=config)
    controls = core.controls_from_model(
        model, robust_kind="both", config=config, N=EXPORT_POINTS
    )
    controls_fine = core.controls_from_model(model, robust_kind="both", config=config, N=4000)
    residual_arrays, residual_metrics = dense_residuals(model, config)
    final_endpoints = endpoint_values(model, config)
    area = float(np.sum(controls["omega"]) * config.tf / EXPORT_POINTS)
    fidelity_400 = core.final_fidelity_from_controls(
        controls["omega"], controls["delta"], config.tf / EXPORT_POINTS
    )
    fidelity_4000 = core.final_fidelity_from_controls(
        controls_fine["omega"], controls_fine["delta"], config.tf / 4000
    )
    _, _, populations, _ = core.evolve_two_level(
        controls_fine["omega"], controls_fine["delta"], config.tf / 4000
    )
    path_rms = float(np.sqrt(np.mean(
        (populations[1:] - np.sin(controls_fine["theta"] / 2.0)**2)**2
    )))
    metrics = {
        **residual_metrics,
        "final_endpoints": final_endpoints,
        "signed_area": area,
        "minimum_omega_midpoint": float(np.min(controls["omega"])),
        "nominal_fidelity_400": fidelity_400,
        "nominal_fidelity_4000": fidelity_4000,
        "population_path_rms_difference": path_rms,
        "training_epochs": len(history),
        "best_objective": float(np.min(history)),
    }
    OUTPUT.mkdir(parents=True)
    torch.save(model.state_dict(), OUTPUT / "model.pt")
    np.save(OUTPUT / "training_history.npy", np.asarray(history))
    np.savez_compressed(OUTPUT / "controls.npz", **controls, tf=config.tf)
    np.savez_compressed(OUTPUT / "dense_residuals.npz", **residual_arrays)
    manifest = {
        "objective": "nominal dynamics with both robustness weights zero",
        "config": asdict(config),
        "network": {"hidden_layers": 5, "neurons_per_layer": 120, "outputs": 4},
        "seed": 9733,
        "preflight": preflight,
        "metrics": metrics,
        "source_sha256": {
            "core": hashlib.sha256((ROOT / "two_level_symmetric_robust.py").read_bytes()).hexdigest(),
            "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Final metrics:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
