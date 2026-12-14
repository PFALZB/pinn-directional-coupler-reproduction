"""Verify, train, and propagate one geometry-consistent birobust PINN."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import geometry_dynamics as model
import numpy as np
from scipy.interpolate import PchipInterpolator
import torch

from geometry_layer import _old
import figure4_comparison as fig4
import train_birobust as saved_phase


OUTPUT = model.HERE / "run"
PROGRESS = OUTPUT / "progress.pt"
CHECKPOINT = model.original.INITIAL_RUN / "model.pt"
BASELINE = model.original.OUTPUT / "controls.npz"
REFINED = (model.AUDIT / "sigma_y_birobust_pinn_20261203" / "phase_projection_validation"
           / "profiles_w80_dx3.125_n12800.npz")
CONFIG = saved_phase.configuration()
SEED = saved_phase.SEED


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def training_coordinates():
    return model.core.time_sample_stratified(torch.tensor(CONFIG.T), CONFIG.num_points,
                                             requires_grad=True, dtype=torch.get_default_dtype())


def to_array(value):
    return value.detach().reshape(-1).cpu().numpy()


def maximum_error(a, b):
    return float((a - b).detach().abs().max())


def spinor_check(fields, projected, theta_prime, beta_prime, residuals):
    theta, beta = fields["theta"], fields["beta"]
    left_phase, right_phase = torch.exp(-0.5j * beta), torch.exp(0.5j * beta)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    spinor = torch.cat((c * left_phase, s * right_phase), dim=1)
    perpendicular = torch.cat((-s * left_phase, c * right_phase), dim=1)
    spinor_prime = torch.cat((
        (-0.5 * theta_prime * s - 0.5j * beta_prime * c) * left_phase,
        (0.5 * theta_prime * c + 0.5j * beta_prime * s) * right_phase,
    ), dim=1)
    coupling = projected["kx"] + 1j * projected["ky"]
    delta = projected["Delta"]
    H_action = torch.cat((
        delta * spinor[:, :1] + coupling * spinor[:, 1:],
        coupling.conj() * spinor[:, :1] - delta * spinor[:, 1:],
    ), dim=1) / (2 * CONFIG.tf)
    exact_residual = 1j * spinor_prime - H_action
    projected_off_diagonal = 2 * (perpendicular.conj() * exact_residual).sum(dim=1, keepdim=True)
    projected_diagonal = 2 * (spinor.conj() * exact_residual).sum(dim=1, keepdim=True)
    errors = dict(theta=maximum_error(projected_off_diagonal.imag, residuals["theta"]),
                  beta=maximum_error(-projected_off_diagonal.real, residuals["beta_regular"]),
                  gamma=maximum_error(projected_diagonal, residuals["gamma_regular"]))
    if max(errors.values()) > 1e-10:
        raise AssertionError(f"Independent spinor check failed: {errors}")
    return errors


def previous_geometry_check(waveguide):
    # These are the frozen 400 controls and same-grid projection of the
    # already validated phase-PINN device, read only for the preflight.
    with np.load(saved_phase.OUTPUT / "controls.npz") as stored:
        xi_anchor = stored["t"] / stored["tf"]
        omega = float(stored["tf"]) * stored["omega"]
        delta = float(stored["tf"]) * stored["delta"]
    with np.load(REFINED) as reference:
        indices = np.unique(np.r_[0:48:3, 48:12750:102, 6398:6402, 12752:12800:3]).astype(int)
        xi = reference["xi"][indices]
        archived = np.stack([reference[key][indices] for key in (
            "real_projected", "half_detuning_projected", "imag_projected",
        )], axis=1) * 2
    xi_tensor = torch.tensor(xi[:, None], requires_grad=True)
    computed = waveguide(torch.tensor(omega), torch.tensor(delta), xi_tensor)
    projected = np.column_stack([to_array(computed[key]) for key in ("kx", "Delta", "ky")])

    # Directly integrate the isolated modes with the independent SciPy
    # interpolator and the original chain rule for the three geometry slopes.
    old = _old()
    nominal_omega = PchipInterpolator(xi_anchor, omega)
    nominal_delta = PchipInterpolator(xi_anchor, delta)
    o, d = (f(np.clip(xi, xi_anchor[0], xi_anchor[-1])) for f in (nominal_omega, nominal_delta))
    active = (xi > xi_anchor[0]) & (xi < xi_anchor[-1])
    D, h, width_left, width_right = old.bpm.map_controls_to_geometry(o, d, old.BASE, 0.5)
    D_prime = -np.where(active, nominal_omega(xi, 1), 0.0) / (model.DECAY * o)
    h_prime = np.where(active, nominal_delta(xi, 1), 0.0) / (2 * model.LENGTH * model.WIDTH_G)
    D_mid = old.bpm.map_controls_to_geometry(nominal_omega(0.5), nominal_delta(0.5), old.BASE, 0.5)[0]
    reference = []
    for i, x in enumerate(xi):
        if x < 0.5:
            xl, xr, xlp, xrp = -D_mid / 2, D[i] - D_mid / 2, 0.0, D_prime[i]
        else:
            xl, xr, xlp, xrp = -D[i] + D_mid / 2, D_mid / 2, -D_prime[i], 0.0
        geometry = dict(D=D[i], xl=xl, xr=xr, wl=width_left[i], wr=width_right[i],
                        xlp=xlp / model.LENGTH, xrp=xrp / model.LENGTH,
                        wlp=h_prime[i] / model.LENGTH, wrp=-h_prime[i] / model.LENGTH)
        direct = old.local(geometry, n=96)[0]
        reference.append(2 * model.LENGTH * np.asarray([direct[k] for k in ("kproj", "deltaproj", "d")]))
    integral_error = np.max(np.abs(projected - reference), axis=0)
    geometric_error = float(np.max(np.abs(np.column_stack([
        to_array(computed["D_m"]), to_array(computed["dw_m"]),
    ]) - np.column_stack([D, h]))))
    grid_error = np.max(np.abs(projected - archived), axis=0)
    if geometric_error > 1e-13 or np.max(integral_error) > 5e-8:
        raise AssertionError(f"Reference geometry/independent quadrature mismatch: {geometric_error}, {integral_error}")
    return dict(points=len(xi), max_geometry_error_m=geometric_error,
                normalized_coefficient_order=["Omega", "Delta", "2L*d"],
                analytic_vs_direct_quadrature_max_abs=integral_error.tolist(),
                analytic_vs_previous_finite_difference_projection_max_abs=grid_error.tolist())


def endpoint_probes(net, waveguide):
    reports = []
    first_node = 0.5 / model.TABLE_POINTS
    for minimum in (4e-4, 1e-4, 2.5e-5):
        ends = np.geomspace(minimum, 1e-2, 120)
        join_offsets = np.geomspace(1e-8, first_node / 2, 50)
        inlet = np.concatenate((ends, first_node - join_offsets, first_node + join_offsets))
        xi = torch.tensor(np.unique(np.r_[inlet, 1 - inlet])[:, None])
        s = (xi * CONFIG.T).requires_grad_(True)
        fields, res, _, projected, _, _ = model.evaluate(net, waveguide, s, CONFIG, "regular")
        angular_beta = res["beta_regular"] / fields["theta"].sin()
        angular_phase = -(projected["kx"] * fields["beta"].cos()
                          - projected["ky"] * fields["beta"].sin()) / (CONFIG.tf * fields["theta"].sin())
        regular_values = [res[key] for key in ("theta", "beta_regular", "gamma_regular")]
        if not all(bool(torch.isfinite(value).all()) for value in regular_values):
            raise FloatingPointError("Nonfinite regular residual near a port")
        angular_peak = torch.stack((angular_beta.abs().max(), angular_phase.abs().max())).max()
        reports.append(dict(min_xi_from_ends=minimum, angular_max_abs=float(angular_peak.detach())
                            if torch.isfinite(angular_peak) else None,
                            regular_max_abs=max(float(value.detach().abs().max()) for value in regular_values),
                            max_imaginary_coupling_in_t_units=float(projected["ky"].detach().abs().max() / CONFIG.tf)))
    initial, final = reports[0], reports[-1]
    if final["regular_max_abs"] > 2 * max(initial["regular_max_abs"], 1e-8):
        raise FloatingPointError(f"Regular residual grows as the port grid is refined: {reports}")
    # A finite jump can remain at the same first interior midpoint as the
    # end-face samples move closer to the pole. Screen amplification as well
    # as growth, so an angular split with a huge seam spike cannot pass.
    angular_is_stable = (final["angular_max_abs"] is not None and initial["angular_max_abs"] is not None
                         and final["angular_max_abs"] <= 2 * max(initial["angular_max_abs"], 1e-8)
                         and final["angular_max_abs"] <= 100 * max(1.0, final["regular_max_abs"]))
    return "angular" if angular_is_stable else "regular", reports


def preflight(net, waveguide):
    geometry = previous_geometry_check(waveguide)
    form, endpoints = endpoint_probes(net, waveguide)
    s = training_coordinates()
    fields, residuals, _, projected, theta_prime, beta_prime = model.evaluate(net, waveguide, s, CONFIG, form)
    spinor = spinor_check(fields, projected, theta_prime, beta_prime, residuals)
    angular = model.dynamics(fields, theta_prime, beta_prime, projected["kx"] / CONFIG.tf,
                             projected["Delta"] / CONFIG.tf, projected["ky"] / CONFIG.tf, "angular")
    sin_theta, cos_theta = fields["theta"].sin(), fields["theta"].cos()
    identity_errors = dict(
        beta=maximum_error(angular["beta"] * sin_theta, residuals["beta_regular"]),
        gamma=maximum_error((residuals["gamma_regular"] - angular["gamma_prime"]) * sin_theta,
                            cos_theta * residuals["beta_regular"]),
    )
    if max(identity_errors.values()) > 1e-10:
        raise AssertionError(f"Angular and regular residual identities failed: {identity_errors}")
    losses = model.objective(net, waveguide, s, CONFIG, form)
    gradients = torch.autograd.grad(losses["total"], tuple(net.parameters()))
    if not all(bool(torch.isfinite(x).all()) for x in (*losses.values(), *gradients)):
        raise FloatingPointError("Nonfinite loss or network gradient on the frozen checkpoint")
    frozen_propagation = evaluate_transfer(net, waveguide, form, points=4000)[0]
    return dict(status="passed", residual_form=form, physical_projection=geometry,
                independent_spinor_residual_absolute_errors=spinor, endpoint_refinement=endpoints,
                angular_regular_identity_errors=identity_errors,
                initial_losses={name: float(value.detach()) for name, value in losses.items()},
                gradient_norm=math.sqrt(sum(float(g.detach().square().sum()) for g in gradients)),
                frozen_two_mode=frozen_propagation)


def input_controls(net):
    with torch.no_grad():
        fields = model.nominal.build(net, model.midpoint_coordinate(CONFIG), CONFIG)
    return {key: to_array(fields[key]) for key in ("omega", "delta", "t_phys", "theta", "beta")}


def evaluate_transfer(net, waveguide, form, *, points):
    xi = ((torch.arange(points) + 0.5) / points).reshape(-1, 1)
    fields, residuals, gamma, projected, _, _ = model.evaluate(net, waveguide,
        (xi * CONFIG.T).requires_grad_(True), CONFIG, form)
    profiles = {key: to_array(value) for key, value in dict(
        xi=xi, t=fields["t_phys"], theta=fields["theta"], beta=fields["beta"], gamma=gamma,
        omega=projected["kx"] / CONFIG.tf, omega_y=projected["ky"] / CONFIG.tf,
        delta=projected["Delta"] / CONFIG.tf, width_half_difference_m=projected["dw_m"],
        separation_m=projected["D_m"], r_theta=residuals["theta"],
        r_beta_regular=residuals["beta_regular"],
    ).items()}
    if not all(np.isfinite(v).all() for v in profiles.values()):
        raise FloatingPointError("Nonfinite final profiles")
    width_half = profiles["width_half_difference_m"]
    geometry_gap = profiles["separation_m"] - model.MEAN_WIDTH
    return dict(
        nominal_fidelity=float(saved_phase.propagate(profiles, CONFIG.tf)),
        without_imaginary_fidelity=float(saved_phase.propagate(dict(profiles, omega_y=np.zeros(points)), CONFIG.tf)),
        projected_real_coupling_integral=float(profiles["omega"].mean() * CONFIG.tf),
        max_abs_phase_rad=float(np.max(np.abs(np.angle(profiles["omega"] + 1j * profiles["omega_y"])))),
        theta_residual_rms=float(np.sqrt(np.mean(profiles["r_theta"]**2))),
        beta_regular_residual_rms=float(np.sqrt(np.mean(profiles["r_beta_regular"]**2))),
        minimum_width_um=float((model.MEAN_WIDTH - np.max(np.abs(width_half))) * 1e6),
        minimum_edge_gap_um=float(np.min(geometry_gap) * 1e6),
        robustness=model.original.previous.robust_measures(profiles, CONFIG.tf),
    ), profiles


def hashes():
    paths = (Path(__file__), Path(model.__file__), Path(model.core.__file__),
             model.GEOMETRY / "loss_aligned_20261103" / "src" / "analytic_geometry.py",
             model.ROOT / "waveguide_parameter_robustness" / "matlab_aligned_torch_bpm.py", CHECKPOINT)
    return {path.name: file_hash(path) for path in paths}


def train(net, waveguide, form):
    config = CONFIG
    optimizer = torch.optim.Adam(net.parameters(), lr=model.original.INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=model.original.PLATEAU_EPOCHS - 1,
        threshold=config.early_stopping_min_delta, threshold_mode="abs", min_lr=model.original.MIN_LR,
    )
    history = {key: [] for key in ("total", "dynamics", "robustness", "regularization",
                                    "q_detuning", "q_coupling", "learning_rate")}
    best_loss, best_update, best_state = math.inf, 0, None
    start, elapsed_before = 0, 0.0
    source_hashes = hashes()
    if PROGRESS.exists():
        saved = torch.load(PROGRESS, weights_only=False)
        if saved["input_hashes"] != source_hashes or saved["residual_form"] != form:
            raise ValueError("Training inputs or residual form changed since the checkpoint")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        start, elapsed_before = saved["updates"], saved["elapsed_s"]
        best_state, best_loss, best_update = saved["best_model"], saved["best_loss"], saved["best_step"]
        torch.set_rng_state(saved["torch_rng"])
        print(f"Resuming after {start} completed updates", flush=True)

    started = time.monotonic()
    for epoch in range(start, config.num_epochs):
        s = training_coordinates()
        losses = model.objective(net, waveguide, s, config, form)
        value = float(losses["total"].detach())
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite objective after {epoch} completed updates")
        if value + config.early_stopping_min_delta < best_loss:
            best_loss, best_update, best_state = value, epoch + 1, model.original.state_copy(net)
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(), config.clip_norm)
        if not math.isfinite(float(gradient)):
            raise FloatingPointError(f"Nonfinite gradient after {epoch} completed updates")
        optimizer.step()
        scheduler.step(value)
        rate = optimizer.param_groups[0]["lr"]
        for key, item in losses.items():
            history[key].append(float(item.detach()))
        history["learning_rate"].append(rate)

        updates = epoch + 1
        if updates % model.original.CHECKPOINT_EVERY == 0 or updates == config.num_epochs:
            summary = dict(updates=updates, budget=config.num_epochs, best_step=best_update,
                           best_loss=best_loss, loss=value, dynamics=history["dynamics"][-1],
                           robustness=history["robustness"][-1], learning_rate=rate,
                           elapsed_s=elapsed_before + time.monotonic() - started, residual_form=form)
            saved_phase.atomic_save(dict(
                **summary, history=history, model=model.original.state_copy(net), best_model=best_state,
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                torch_rng=torch.get_rng_state(), input_hashes=source_hashes,
            ), PROGRESS)
            write_json(OUTPUT / "progress.json", summary)
            print(json.dumps(summary), flush=True)

    net.load_state_dict(best_state)
    return best_update, best_loss, history


def nominal_bpm(inputs, label):
    t = inputs["t_phys"] if "t_phys" in inputs else inputs["t"]
    n = len(t)
    protocol = fig4.bpm.Protocol(label, np.arange(n), t / CONFIG.tf, np.full(n, 1 / n),
                                 inputs["omega"] * CONFIG.tf, inputs["delta"] * CONFIG.tf)
    return fig4.sample("spacing_offset_um", 0.0, protocol)


def main(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    waveguide = model.Waveguide()
    net = model.core.PINN(output_dim=4, hidden_layers=5, neurons=120)
    net.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    OUTPUT.mkdir(exist_ok=True)
    if (OUTPUT / "manifest.json").exists():
        raise FileExistsError(f"Completed run already exists: {OUTPUT}")
    preflight_report = preflight(net, waveguide)
    write_json(OUTPUT / "preflight.json", preflight_report)
    print(json.dumps(preflight_report, indent=2), flush=True)
    if args.check_only:
        return

    form = preflight_report["residual_form"]
    best_update, best_loss, history = train(net, waveguide, form)
    saved_phase.atomic_save(net.state_dict(), OUTPUT / "model.pt")
    inputs = input_controls(net)
    final_2level, profiles = evaluate_transfer(net, waveguide, form, points=6400)
    refined_2level, _ = evaluate_transfer(net, waveguide, form, points=12800)
    np.savez_compressed(OUTPUT / "controls.npz", **inputs, tf=CONFIG.tf)
    np.savez_compressed(OUTPUT / "projected_controls.npz", **profiles, tf=CONFIG.tf)
    np.savez_compressed(OUTPUT / "training_history.npz", **history)
    with np.load(BASELINE) as baseline:
        bpm_baseline = nominal_bpm(baseline, "original_birobust")
    bpm_trained = nominal_bpm(inputs, "geometry_consistent_birobust")
    report = dict(
        completed_steps=len(history["total"]), best_step=best_update, best_loss=best_loss,
        residual_form=form, configuration=asdict(CONFIG), cpu_threads=args.threads,
        input_hashes=hashes(), nominal_bpm=bpm_trained, original_nominal_bpm=bpm_baseline,
        mapped_control_real_coupling_integral=float(inputs["omega"].mean() * CONFIG.tf),
        projected_numerics_6400=final_2level, projected_numerics_12800=refined_2level,
    )
    write_json(OUTPUT / "manifest.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Run the frozen-checkpoint gate")
    parser.add_argument("--threads", type=int, default=4, help="CPU intra-operation threads")
    main(parser.parse_args())
