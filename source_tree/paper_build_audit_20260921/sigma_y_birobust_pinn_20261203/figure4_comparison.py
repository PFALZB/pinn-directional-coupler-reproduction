"""Evaluate the new frozen design on the exact APL manuscript Fig. 4 grid."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "two_level_flip_robust" / "paper_tseng_redline"
OUTPUT = HERE / "figures"
TRAINING = HERE / "run"
ORIGINAL = "free_joint_two_error_robust"
NEW = "birobust_with_phase"
ORIGINAL_CSV = PAPER / "figures" / "refined_variable_robustness_with_2014_dual.csv"
sys.path[:0] = [str(ROOT), str(PAPER / "scripts")]
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "matplotlib_cache"))
os.environ.setdefault("MPLBACKEND", "Agg")
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib.pyplot as plt
import numpy as np

import generate_device_response_2014 as paper_figure
import splitting_2waveguides_python as bpm


def load_new_protocol():
    completed = json.loads((TRAINING / "manifest.json").read_text(encoding="utf-8"))
    if completed["completed_steps"] != completed["configuration"]["num_epochs"]:
        raise ValueError("Training is incomplete")
    with np.load(TRAINING / "controls.npz") as data:
        xi = data["t"] / data["tf"]
        if len(xi) != 400 or not np.allclose(xi, (np.arange(400) + 0.5) / 400):
            raise ValueError("Expected the manuscript's 400 midpoint samples")
        protocol = bpm.Protocol(
            protocol_id=NEW, interval_index=np.arange(len(xi)), tau_midpoint=xi,
            interval_width_tau=np.full(len(xi), 1.0 / len(xi)),
            rabi_frequency_tau=data["tf"] * data["omega"],
            detuning_tau=data["tf"] * data["delta"],
        )
    return protocol


def nominal_value(sweep):
    return {"wavelength_um": 1.55, "longitudinal_scale": 1.0}.get(sweep, 0.0)


def sweep_units(sweep, value):
    if sweep == "wavelength_um":
        return 100 * (value - 1.55) / 1.55
    if sweep == "longitudinal_scale":
        return 100 * (value - 1.0)
    return value


def original_rows():
    with ORIGINAL_CSV.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def sample(sweep_id, value, protocol):
    config, spacing, scale = bpm.perturbation_configuration(paper_figure.config(), sweep_id, value)
    result = bpm.simulate_protocol(protocol, config, convention_scale=0.5,
                                   spacing_offset=spacing, longitudinal_scale=scale)
    return dict(sweep_id=sweep_id, protocol_id=protocol.protocol_id, parameter_value=value,
                target_mode_efficiency=result.normalized_eff_right,
                raw_target_mode_efficiency=result.matlab_eff_right, final_field_norm=result.final_field_norm)


def sanity_check_baseline():
    # This is the exact control CSV listed in the archived Fig. 4 BPM manifest.
    controls = (ROOT / "paper_build_audit_20260921" / "no_terminal_fidelity_20260924"
                / "controls_tau_dynamics.csv")
    protocol = next(p for p in bpm.load_protocols(controls) if p.protocol_id == ORIGINAL)
    expected = next(float(row["target_mode_efficiency"]) for row in original_rows()
                    if row["protocol_id"] == ORIGINAL and row["sweep_id"] == "spacing_offset_um"
                    and float(row["parameter_value"]) == 0)
    observed = float(sample("spacing_offset_um", 0.0, protocol)["target_mode_efficiency"])
    if abs(observed - expected) > 1e-8:
        raise AssertionError(f"Archived BPM nominal check failed: {expected=:.12g}, {observed=:.12g}")
    print(f"Archived BPM nominal check: saved={expected:.12g}, recomputed={observed:.12g}", flush=True)
    return observed


def run_scan(protocol, workers):
    tasks = [(sweep.identifier, float(value)) for sweep in bpm.physical_sweeps() for value in sweep.values]
    for sweep in bpm.physical_sweeps():
        saved = sorted(float(row["parameter_value"]) for row in original_rows()
                       if row["sweep_id"] == sweep.identifier and row["protocol_id"] == ORIGINAL)
        np.testing.assert_allclose(sweep.values, saved, atol=1e-12, rtol=0.0)

    # Record finished points independently so an interrupted scan can resume.
    cache = OUTPUT / "points"
    cache.mkdir(exist_ok=True)
    rows = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for index, (sweep, value) in enumerate(tasks):
            path = cache / f"{index:03d}.json"
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
                if (row["sweep_id"], row["parameter_value"], row["protocol_id"]) != (sweep, value, NEW):
                    raise ValueError(f"Unexpected cached scan point: {path}")
                rows[index] = row
            else:
                pending[pool.submit(sample, sweep, value, protocol)] = index, path
        for future in as_completed(pending):
            index, path = pending[future]
            row = future.result()
            if not all(math.isfinite(float(row[k])) for k in (
                "target_mode_efficiency", "raw_target_mode_efficiency", "final_field_norm",
            )):
                raise ValueError(f"Nonfinite BPM result at {row}")
            path.write_text(json.dumps(row), encoding="utf-8")
            rows[index] = row
            print(f"{len(rows)}/{len(tasks)} {row['sweep_id']} {row['parameter_value']:.5g} "
                  f"eta={row['target_mode_efficiency']:.8f}", flush=True)
    return [rows[index] for index in range(len(tasks))]


def curve(rows, sweep, protocol):
    selected = sorted((float(row["parameter_value"]), float(row["target_mode_efficiency"]))
                      for row in rows if row["sweep_id"] == sweep and row["protocol_id"] == protocol)
    return np.asarray(selected).T


def contiguous_window(x, eta, nominal, threshold):
    center = int(np.argmin(abs(x - nominal)))
    if not math.isclose(x[center], nominal, abs_tol=1e-10):
        raise ValueError("Nominal point missing")
    if eta[center] < threshold:
        return None
    bounds = []
    clipped = []
    for direction in (-1, 1):
        inner = center
        while 0 <= inner + direction < len(x) and eta[inner + direction] >= threshold:
            inner += direction
        outer = inner + direction
        reached_scan_limit = not 0 <= outer < len(x)
        boundary = float(x[inner]) if reached_scan_limit else float(
            x[inner] + (x[outer] - x[inner]) * (threshold - eta[inner]) / (eta[outer] - eta[inner]),
        )
        bounds.append(boundary)
        clipped.append(reached_scan_limit)
    return dict(bounds=bounds, reaches_scan_edge=clipped)


def plot(rows, *, detail=False):
    labels = {
        "spacing_offset_um": r"Center separation error $\delta D$ ($\mu$m)",
        "core_cladding_contrast_change_percent": r"Index-contrast error $\delta n$ (%)",
        "wavelength_um": r"Wavelength error $\Delta\lambda/\lambda_0$ (%)",
        "longitudinal_scale": r"Length error $\Delta L/L_0$ (%)",
    }
    styles = dict(paper_figure.STYLES)
    styles[ORIGINAL] = ("#4E8B78", "-", "Original birobust PINN")
    styles[NEW] = ("#AA3654", "-", r"Birobust PINN with $\phi$")
    summaries = {}
    figure, axes = plt.subplots(2, 2, figsize=(9.0, 6.7), layout="constrained")
    for index, (axis, (sweep, old_protocols)) in enumerate(zip(axes.flat, paper_figure.PANEL_IDS.items(), strict=True)):
        summary = summaries[sweep] = {}
        for protocol in (*old_protocols, NEW):
            x, eta = curve(rows, sweep, protocol)
            if len(x) != 21:
                raise ValueError(f"Unexpected sample count for {protocol}, {sweep}")
            x = sweep_units(sweep, x)
            color, linestyle, label = styles[protocol]
            axis.plot(x, 100 * eta, color=color, linestyle=linestyle, label=label,
                      linewidth=2.2 if protocol == NEW else 1.6,
                      marker="o" if protocol == NEW else None, markersize=3)
            at_nominal = float(eta[int(np.argmin(abs(x)))])
            summary[protocol] = dict(
                nominal_efficiency=at_nominal, absolute_99_percent=contiguous_window(x, eta, 0.0, 0.99),
                relative_99_percent=contiguous_window(x, eta, 0.0, 0.99 * at_nominal),
            )
        axis.axhline(99.0, color="#A8ADB4", linewidth=0.9, linestyle="--", zorder=0)
        axis.set(xlabel=labels[sweep], xlim=(x[0], x[-1]),
                 ylim=(96.0, 100.15) if detail else (0.0, 101.5))
        axis.set_title(f"({chr(97 + index)})", loc="left")
        if index % 2 == 0:
            axis.set_ylabel("Target-mode efficiency (%)")
        if not detail:
            axis.legend(loc="lower center", fontsize=9, frameon=False)
    if detail:
        handles = {}
        for axis in axes.flat:
            legend_handles, legend_labels = axis.get_legend_handles_labels()
            handles.update(zip(legend_labels, legend_handles))
        figure.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3,
                      fontsize=9, frameon=False)
    suffix = "_near_99_percent" if detail else ""
    for extension in ("pdf", "png"):
        figure.savefig(OUTPUT / f"figure4_birobust_phase_comparison{suffix}.{extension}", dpi=300)
    plt.close(figure)
    return summaries


def main(args):
    nominal_efficiency = sanity_check_baseline()
    if args.check_baseline:
        return
    protocol = load_new_protocol()
    OUTPUT.mkdir(exist_ok=True)
    fingerprint = paper_figure.digest(TRAINING / "controls.npz")
    identity = OUTPUT / "phase_controls.sha256"
    if identity.exists() and identity.read_text(encoding="ascii").strip() != fingerprint:
        raise ValueError("Cached scan points were generated with different controls")
    identity.write_text(fingerprint + "\n", encoding="ascii")
    rows = original_rows() + run_scan(protocol, args.workers)
    summaries = plot(rows)
    plot(rows, detail=True)
    with (OUTPUT / "figure4_birobust_phase_comparison.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(phase_controls_sha256=fingerprint, original_csv_sha256=paper_figure.digest(ORIGINAL_CSV),
                  original_nominal_recomputed=nominal_efficiency, scans=summaries)
    (OUTPUT / "figure4_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-baseline", action="store_true", help="Recompute the original nominal BPM point")
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
