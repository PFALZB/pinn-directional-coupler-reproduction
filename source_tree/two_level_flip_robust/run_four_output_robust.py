"""Continue the four-output nominal PINN with two ramped robustness losses.

The saved nominal network supplies only the initial parameters. Adam and its
learning-rate scheduler start afresh. The first 1000 epochs ramp both robust
weights from zero to 1e4; the next 5000 hold them at 1e4. Checkpoints are
selected only during the fixed-weight part, without using fidelity.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import run_four_output_residual as nominal
import two_level_symmetric_robust as core


ROOT = Path(__file__).resolve().parent
INITIAL_RUN = ROOT / "runs" / "four_output_nominal_residual_20260929"
OUTPUT = ROOT / "runs" / "four_output_robust_20260929"
RAMP_EPOCHS = 1000
TOTAL_EPOCHS = 6000
ROBUST_WEIGHT = 1.0e4
EXPORT_POINTS = 400


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def robust_measures(controls: dict[str, np.ndarray], duration: float) -> dict[str, float]:
    t = np.concatenate(([0.0], controls["t"], [duration]))
    theta = np.concatenate(([0.0], controls["theta"], [math.pi]))
    phase = np.exp(1j * controls["gamma"])
    detuning_integrand = np.concatenate(
        ([0.0], phase * np.sin(controls["theta"]), [0.0])
    )
    rabi_integrand = np.concatenate(
        ([0.0], phase * np.sin(controls["theta"]) ** 2, [0.0])
    )
    return {
        "Q_detuning": float(abs(np.trapezoid(detuning_integrand, t)) ** 2),
        "Q_rabi": float(abs(np.trapezoid(rabi_integrand, theta)) ** 2),
    }


def response_scans(controls: dict[str, np.ndarray], duration: float) -> dict[str, np.ndarray]:
    dt = duration / len(controls["omega"])
    detuning_offset_over_pi = np.linspace(-1.5, 1.5, 301)
    rabi_error = np.linspace(-1.0, 1.0, 201)
    detuning_fidelity = np.asarray([
        core.final_fidelity_from_controls(
            controls["omega"], controls["delta"], dt,
            detuning_relative=float(offset), detuning_scale=math.pi,
        )
        for offset in detuning_offset_over_pi
    ])
    rabi_fidelity = np.asarray([
        core.final_fidelity_from_controls(
            controls["omega"], controls["delta"], dt,
            rabi_relative=float(error),
        )
        for error in rabi_error
    ])
    return {
        "detuning_offset_over_pi": detuning_offset_over_pi,
        "rabi_error": rabi_error,
        "detuning_fidelity": detuning_fidelity,
        "rabi_fidelity": rabi_fidelity,
    }


def threshold_half_width(axis: np.ndarray, values: np.ndarray, threshold=0.99) -> float:
    center = int(np.argmin(np.abs(axis)))
    if values[center] < threshold:
        return 0.0
    left = center
    right = center
    while left > 0 and values[left - 1] >= threshold:
        left -= 1
    while right + 1 < len(values) and values[right + 1] >= threshold:
        right += 1
    return float(min(abs(axis[left]), abs(axis[right])))


def train(model: core.PINN, config: core.TrainConfig):
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=500, min_lr=1.0e-7
    )
    total_history = []
    dynamics_history = []
    robustness_history = []
    weight_history = []
    best_loss = math.inf
    best_epoch = -1
    best_state = None
    stale_epochs = 0
    T = torch.tensor(config.T, dtype=torch.get_default_dtype())

    for epoch in range(TOTAL_EPOCHS):
        robust_weight = ROBUST_WEIGHT * min(1.0, epoch / RAMP_EPOCHS)
        phase = epoch / (TOTAL_EPOCHS - 1)
        huber_delta = config.delta0 * (config.delta1 / config.delta0) ** phase
        s = core.time_sample_stratified(
            T, config.num_points, requires_grad=True, dtype=torch.get_default_dtype()
        )
        outputs = core.loss_function(
            model, T, s, robust_kind="both",
            tf=config.tf, omega_max=config.omega_max,
            Delta_scale=config.Delta_scale,
            control_family=config.control_family,
            rabi_area_target=config.rabi_area_target,
            area_quadrature_points=config.area_quadrature_points,
            delta_endpoint=config.delta_endpoint,
            lambda_dynamics=config.lambda_dynamics,
            lambda_theta=5.0, lambda_beta=1.0,
            lambda_l2=config.lambda_l2,
            use_huber=config.use_huber,
            huber_delta_theta=huber_delta,
            huber_delta_beta=huber_delta,
            lambda_robust_detuning=robust_weight,
            lambda_robust_rabi=robust_weight,
            lambda_delta_dd=config.lambda_delta_dd,
            lambda_delta_max=config.lambda_delta_max,
            lambda_rabi_smooth=config.lambda_rabi_smooth,
            lambda_rabi_curvature=config.lambda_rabi_curvature,
            lambda_rabi_negative=config.lambda_rabi_negative,
            lambda_energy=config.lambda_energy,
            lambda_terminal_fidelity=0.0,
        )
        loss = outputs[0]
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"nonfinite training objective at epoch {epoch}")
        if epoch >= RAMP_EPOCHS:
            if loss_value + config.early_stopping_min_delta < best_loss:
                best_loss = loss_value
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
        optimizer.step()
        if epoch >= RAMP_EPOCHS:
            scheduler.step(loss_value)

        total_history.append(loss_value)
        dynamics_history.append(float(outputs[4].detach()))
        robustness_history.append(float(outputs[5].detach()))
        weight_history.append(robust_weight)
        if epoch % config.print_interval == 0:
            print(
                f"Epoch {epoch:5d} | loss={loss_value:.3e} "
                f"| dyn={dynamics_history[-1]:.3e} "
                f"| robust={robustness_history[-1]:.3e} "
                f"| lambda_robust={robust_weight:.0f} "
                f"| lr={optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )
        if epoch >= RAMP_EPOCHS and stale_epochs >= config.early_stopping_patience:
            print(f"Early stop at epoch {epoch}; best epoch {best_epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError("no fixed-weight checkpoint was retained")
    model.load_state_dict(best_state)
    history = {
        "total_loss": np.asarray(total_history),
        "dynamics_loss": np.asarray(dynamics_history),
        "robustness_loss": np.asarray(robustness_history),
        "lambda_robust_detuning": np.asarray(weight_history),
        "lambda_robust_rabi": np.asarray(weight_history),
    }
    return history, best_epoch, best_loss


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {OUTPUT}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.random.seed(9733)
    torch.manual_seed(9733)
    config = replace(
        nominal.config_for_run(),
        lambda_robust_detuning=ROBUST_WEIGHT,
        lambda_robust_rabi=ROBUST_WEIGHT,
        num_epochs=TOTAL_EPOCHS,
    )
    model = core.PINN(output_dim=4, hidden_layers=5, neurons=120)
    model.load_state_dict(torch.load(INITIAL_RUN / "model.pt", weights_only=True))
    construction = nominal.verify_construction(model, config)
    print("Loaded nominal checkpoint:", json.dumps(construction, indent=2), flush=True)
    history, best_epoch, best_loss = train(model, config)

    trained_controls = core.controls_from_model(
        model, robust_kind="both", config=config, N=EXPORT_POINTS
    )
    fine_controls = core.controls_from_model(
        model, robust_kind="both", config=config, N=4000
    )
    baseline_npz = np.load(INITIAL_RUN / "controls.npz")
    baseline_controls = {
        name: baseline_npz[name] for name in ("t", "theta", "beta", "gamma", "omega", "delta")
    }
    baseline_npz.close()
    trained_scan = response_scans(trained_controls, config.tf)
    baseline_scan = response_scans(baseline_controls, config.tf)
    residual_arrays, residual_metrics = nominal.dense_residuals(model, config)
    endpoints = nominal.endpoint_values(model, config)
    area = nominal.area_value(model, config)
    if not math.isclose(area, 3 * math.pi, abs_tol=1e-10, rel_tol=0.0):
        raise AssertionError("the optimized control lost its hard area constraint")
    if np.min(trained_controls["omega"]) <= 0.0:
        raise AssertionError("the optimized Rabi profile is not positive")

    baseline_q = robust_measures(baseline_controls, config.tf)
    trained_q = robust_measures(trained_controls, config.tf)
    baseline_fidelity = core.final_fidelity_from_controls(
        baseline_controls["omega"], baseline_controls["delta"], config.tf / EXPORT_POINTS
    )
    fidelity_400 = core.final_fidelity_from_controls(
        trained_controls["omega"], trained_controls["delta"], config.tf / EXPORT_POINTS
    )
    fidelity_4000 = core.final_fidelity_from_controls(
        fine_controls["omega"], fine_controls["delta"], config.tf / 4000
    )
    metrics = {
        **residual_metrics,
        "best_epoch": best_epoch,
        "best_objective_full_weights": best_loss,
        "training_epochs": len(history["total_loss"]),
        "endpoint_values_and_slopes": endpoints,
        "signed_area": area,
        "minimum_omega_midpoint": float(np.min(trained_controls["omega"])),
        "baseline_nominal_fidelity_400": baseline_fidelity,
        "trained_nominal_fidelity_400": fidelity_400,
        "trained_nominal_fidelity_4000": fidelity_4000,
        "baseline_robustness_measures": baseline_q,
        "trained_robustness_measures": trained_q,
        "baseline_detuning_half_width_F_ge_0_99_over_pi": threshold_half_width(
            baseline_scan["detuning_offset_over_pi"], baseline_scan["detuning_fidelity"]
        ),
        "trained_detuning_half_width_F_ge_0_99_over_pi": threshold_half_width(
            trained_scan["detuning_offset_over_pi"], trained_scan["detuning_fidelity"]
        ),
        "baseline_rabi_half_width_F_ge_0_99": threshold_half_width(
            baseline_scan["rabi_error"], baseline_scan["rabi_fidelity"]
        ),
        "trained_rabi_half_width_F_ge_0_99": threshold_half_width(
            trained_scan["rabi_error"], trained_scan["rabi_fidelity"]
        ),
    }

    OUTPUT.mkdir(parents=True)
    torch.save(model.state_dict(), OUTPUT / "model.pt")
    np.savez_compressed(OUTPUT / "training_history.npz", **history)
    np.savez_compressed(OUTPUT / "controls.npz", **trained_controls, tf=config.tf)
    np.savez_compressed(OUTPUT / "dense_residuals.npz", **residual_arrays)
    np.savez_compressed(
        OUTPUT / "responses.npz",
        detuning_offset_over_pi=trained_scan["detuning_offset_over_pi"],
        rabi_error=trained_scan["rabi_error"],
        baseline_detuning_fidelity=baseline_scan["detuning_fidelity"],
        trained_detuning_fidelity=trained_scan["detuning_fidelity"],
        baseline_rabi_fidelity=baseline_scan["rabi_fidelity"],
        trained_rabi_fidelity=trained_scan["rabi_fidelity"],
    )
    manifest = {
        "description": "four-output nominal checkpoint continued with ramped dual robustness",
        "configuration": asdict(config),
        "network": {"hidden_layers": 5, "neurons_per_layer": 120, "outputs": 4},
        "schedule": {
            "ramp_epochs": RAMP_EPOCHS,
            "fixed_weight_epochs_max": TOTAL_EPOCHS - RAMP_EPOCHS,
            "target_detuning_weight": ROBUST_WEIGHT,
            "target_rabi_weight": ROBUST_WEIGHT,
            "checkpoint_selection": "minimum total loss after both robust weights reach 10000",
            "optimizer_state": "new Adam state; nominal run saved model parameters only",
        },
        "initial_checkpoint": str(INITIAL_RUN / "model.pt"),
        "initial_checkpoint_sha256": sha256(INITIAL_RUN / "model.pt"),
        "source_sha256": {
            "core": sha256(ROOT / "two_level_symmetric_robust.py"),
            "nominal_runner": sha256(ROOT / "run_four_output_residual.py"),
            "robust_runner": sha256(Path(__file__)),
        },
        "construction_check": construction,
        "metrics": metrics,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Final metrics:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
