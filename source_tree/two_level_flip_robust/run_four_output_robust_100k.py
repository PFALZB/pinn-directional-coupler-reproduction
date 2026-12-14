"""Continue the four-output dual-robust PINN for 100000 optimizer steps.

Initialize a fresh Adam state from the prior best model. Detuning and Rabi
weights stay at 5e4 and 1e4 throughout. Reduce the learning rate by half
after 2000 consecutive epochs without objective improvement. Fidelity is
used only for reporting, never for training or checkpoint selection.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import run_four_output_residual as nominal
import run_four_output_robust as previous
import two_level_symmetric_robust as core


ROOT = Path(__file__).resolve().parent
INITIAL_RUN = ROOT / "runs" / "four_output_robust_detuning5x_lr1e7"
OUTPUT = ROOT / "runs" / "four_output_robust_detuning5x_lr1em5_100k"
PROGRESS = OUTPUT / "progress.pt"
RAMP_EPOCHS = 0
TOTAL_EPOCHS = 100000
DETUNING_INITIAL_WEIGHT = 5.0e4
DETUNING_FINAL_WEIGHT = 5.0e4
RABI_WEIGHT = 1.0e4
INITIAL_LR = 1.0e-5
MIN_LR = 1.0e-7
PLATEAU_EPOCHS = 2000
CHECKPOINT_EVERY = 500
EXPORT_POINTS = 400


def state_copy(model: core.PINN) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def save_progress(*, epoch, model, optimizer, scheduler, best_state,
                  best_loss, best_epoch, history, lr_changes) -> None:
    payload = {
        "next_epoch": epoch + 1,
        "model": state_copy(model),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_model": best_state,
        "best_loss": best_loss,
        "best_epoch": best_epoch,
        "history": history,
        "lr_changes": lr_changes,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "source_sha256": previous.sha256(Path(__file__)),
    }
    temp = PROGRESS.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, PROGRESS)


def train(model: core.PINN, config: core.TrainConfig):
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    # ReduceLROnPlateau changes LR after bad_epochs > patience, hence 1999.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=PLATEAU_EPOCHS - 1,
        threshold=config.early_stopping_min_delta, threshold_mode="abs",
        min_lr=MIN_LR,
    )
    history = {name: [] for name in (
        "total_loss", "dynamics_loss", "robustness_loss",
        "lambda_robust_detuning", "lambda_robust_rabi", "learning_rate",
    )}
    best_state = None
    best_loss = math.inf
    best_epoch = -1
    lr_changes = []
    start_epoch = 0
    if PROGRESS.exists():
        saved = torch.load(PROGRESS, weights_only=False)
        if saved["source_sha256"] != previous.sha256(Path(__file__)):
            raise RuntimeError("runner source changed since the progress checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        best_state = saved["best_model"]
        best_loss = saved["best_loss"]
        best_epoch = saved["best_epoch"]
        history = saved["history"]
        lr_changes = saved["lr_changes"]
        torch.set_rng_state(saved["torch_rng"])
        np.random.set_state(saved["numpy_rng"])
        start_epoch = saved["next_epoch"]
        print(f"Resuming from epoch {start_epoch}", flush=True)

    T = torch.tensor(config.T, dtype=torch.get_default_dtype())
    for epoch in range(start_epoch, TOTAL_EPOCHS):
        detuning_weight = DETUNING_INITIAL_WEIGHT + (
            DETUNING_FINAL_WEIGHT - DETUNING_INITIAL_WEIGHT
        ) * min(1.0, epoch / max(1, RAMP_EPOCHS))
        s = core.time_sample_stratified(
            T, config.num_points, requires_grad=True,
            dtype=torch.get_default_dtype(),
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
            huber_delta_theta=1.0e-3,
            huber_delta_beta=1.0e-3,
            lambda_robust_detuning=detuning_weight,
            lambda_robust_rabi=RABI_WEIGHT,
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
            raise FloatingPointError(f"nonfinite objective at epoch {epoch}")
        if epoch >= RAMP_EPOCHS and loss_value + config.early_stopping_min_delta < best_loss:
            best_loss = loss_value
            best_epoch = epoch
            best_state = state_copy(model)

        lr_before = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
        if not math.isfinite(float(gradient_norm)):
            raise FloatingPointError(f"nonfinite gradient at epoch {epoch}")
        optimizer.step()
        if epoch >= RAMP_EPOCHS:
            scheduler.step(loss_value)
        lr_after = optimizer.param_groups[0]["lr"]
        if lr_after < lr_before:
            lr_changes.append({"epoch": epoch, "from": lr_before, "to": lr_after})
            print(f"LR reduced at epoch {epoch}: {lr_before:.3e} -> {lr_after:.3e}", flush=True)

        history["total_loss"].append(loss_value)
        history["dynamics_loss"].append(float(outputs[4].detach()))
        history["robustness_loss"].append(float(outputs[5].detach()))
        history["lambda_robust_detuning"].append(detuning_weight)
        history["lambda_robust_rabi"].append(RABI_WEIGHT)
        history["learning_rate"].append(lr_after)
        if epoch % config.print_interval == 0 or epoch == TOTAL_EPOCHS - 1:
            print(
                f"Epoch {epoch:5d} | loss={loss_value:.3e} "
                f"| dyn={history['dynamics_loss'][-1]:.3e} "
                f"| robust={history['robustness_loss'][-1]:.3e} "
                f"| lambda_det={detuning_weight:.0f} | lr={lr_after:.3e} "
                f"| best={best_loss:.3e} at {best_epoch}", flush=True,
            )
        if (epoch + 1) % CHECKPOINT_EVERY == 0 or epoch == TOTAL_EPOCHS - 1:
            save_progress(
                epoch=epoch, model=model, optimizer=optimizer, scheduler=scheduler,
                best_state=best_state, best_loss=best_loss,
                best_epoch=best_epoch, history=history, lr_changes=lr_changes,
            )

    if best_state is None:
        raise RuntimeError("no checkpoint under final robustness weights")
    model.load_state_dict(best_state)
    return history, best_epoch, best_loss, lr_changes, optimizer.param_groups[0]["lr"]


def main() -> None:
    if (OUTPUT / "manifest.json").exists():
        raise FileExistsError(f"completed run already exists: {OUTPUT}")
    if OUTPUT.exists() and not PROGRESS.exists():
        raise FileExistsError(f"unexpected run directory without progress: {OUTPUT}")
    if previous.sha256(ROOT / "two_level_symmetric_robust.py") != json.loads(
        (INITIAL_RUN / "manifest.json").read_text(encoding="utf-8")
    )["source_sha256"]["core"]:
        raise RuntimeError("core source no longer matches the initial checkpoint manifest")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.random.seed(9733)
    torch.manual_seed(9733)
    config = replace(
        nominal.config_for_run(), num_epochs=TOTAL_EPOCHS, lr=INITIAL_LR,
        print_interval=500,
        lambda_robust_detuning=DETUNING_FINAL_WEIGHT,
        lambda_robust_rabi=RABI_WEIGHT,
        delta0=1.0e-3, delta1=1.0e-3,
    )
    model = core.PINN(output_dim=4, hidden_layers=5, neurons=120)
    model.load_state_dict(torch.load(INITIAL_RUN / "model.pt", weights_only=True))
    construction = nominal.verify_construction(model, config)
    print("Initial construction:", json.dumps(construction, indent=2), flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    history, best_epoch, best_loss, lr_changes, last_lr = train(model, config)

    trained_controls = core.controls_from_model(model, robust_kind="both", config=config, N=EXPORT_POINTS)
    fine_controls = core.controls_from_model(model, robust_kind="both", config=config, N=4000)
    with np.load(INITIAL_RUN / "controls.npz") as source:
        baseline_controls = {
            name: source[name] for name in ("t", "theta", "beta", "gamma", "omega", "delta")
        }
    trained_scan = previous.response_scans(trained_controls, config.tf)
    baseline_scan = previous.response_scans(baseline_controls, config.tf)
    residual_arrays, residual_metrics = nominal.dense_residuals(model, config)
    endpoints = nominal.endpoint_values(model, config)
    area = nominal.area_value(model, config)
    if not math.isclose(area, 3 * math.pi, abs_tol=1e-10, rel_tol=0.0):
        raise AssertionError("the optimized control lost its hard area constraint")
    if np.min(trained_controls["omega"]) <= 0.0:
        raise AssertionError("the optimized Rabi profile is not positive")
    metrics = {
        **residual_metrics,
        "best_epoch": best_epoch,
        "best_objective_full_weights": best_loss,
        "training_epochs": len(history["total_loss"]),
        "last_training_lr": last_lr,
        "lr_floor_reached": last_lr <= MIN_LR,
        "endpoint_values_and_slopes": endpoints,
        "signed_area": area,
        "minimum_omega_midpoint": float(np.min(trained_controls["omega"])),
        "baseline_nominal_fidelity_400": core.final_fidelity_from_controls(
            baseline_controls["omega"], baseline_controls["delta"], config.tf / EXPORT_POINTS
        ),
        "trained_nominal_fidelity_400": core.final_fidelity_from_controls(
            trained_controls["omega"], trained_controls["delta"], config.tf / EXPORT_POINTS
        ),
        "trained_nominal_fidelity_4000": core.final_fidelity_from_controls(
            fine_controls["omega"], fine_controls["delta"], config.tf / 4000
        ),
        "baseline_robustness_measures": previous.robust_measures(baseline_controls, config.tf),
        "trained_robustness_measures": previous.robust_measures(trained_controls, config.tf),
        "baseline_detuning_half_width_F_ge_0_99_over_pi": previous.threshold_half_width(
            baseline_scan["detuning_offset_over_pi"], baseline_scan["detuning_fidelity"]
        ),
        "trained_detuning_half_width_F_ge_0_99_over_pi": previous.threshold_half_width(
            trained_scan["detuning_offset_over_pi"], trained_scan["detuning_fidelity"]
        ),
        "baseline_rabi_half_width_F_ge_0_99": previous.threshold_half_width(
            baseline_scan["rabi_error"], baseline_scan["rabi_fidelity"]
        ),
        "trained_rabi_half_width_F_ge_0_99": previous.threshold_half_width(
            trained_scan["rabi_error"], trained_scan["rabi_fidelity"]
        ),
    }
    torch.save(model.state_dict(), OUTPUT / "model.pt")
    np.savez_compressed(OUTPUT / "training_history.npz", **{
        key: np.asarray(value) for key, value in history.items()
    })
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
        "description": "four-output dual-robust checkpoint continued for 100000 steps at fixed weights",
        "configuration": asdict(config),
        "network": {"hidden_layers": 5, "neurons_per_layer": 120, "outputs": 4},
        "schedule": {
            "ramp_epochs": RAMP_EPOCHS,
            "total_epochs_max": TOTAL_EPOCHS,
            "initial_detuning_weight": DETUNING_INITIAL_WEIGHT,
            "target_detuning_weight": DETUNING_FINAL_WEIGHT,
            "rabi_weight": RABI_WEIGHT,
            "initial_lr": INITIAL_LR,
            "minimum_lr": MIN_LR,
            "lr_factor": 0.5,
            "plateau_epochs": PLATEAU_EPOCHS,
            "lr_changes": lr_changes,
            "checkpoint_selection": "minimum fixed-weight training objective; no fidelity selection",
            "optimizer_state": "new Adam state; initial run saved model parameters only",
        },
        "initial_checkpoint": str(INITIAL_RUN / "model.pt"),
        "initial_checkpoint_sha256": previous.sha256(INITIAL_RUN / "model.pt"),
        "source_sha256": {
            "core": previous.sha256(ROOT / "two_level_symmetric_robust.py"),
            "nominal_runner": previous.sha256(ROOT / "run_four_output_residual.py"),
            "robust_runner": previous.sha256(ROOT / "run_four_output_robust.py"),
            "long_runner": previous.sha256(Path(__file__)),
        },
        "construction_check": construction,
        "metrics": metrics,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Final metrics:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
