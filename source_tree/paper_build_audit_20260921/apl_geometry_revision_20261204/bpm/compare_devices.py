"""Matched physical-device sweeps for the manuscript and geometry-consistent PINNs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1]
ROOT = AUDIT.parent
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLCONFIGDIR"] = str(HERE / "matplotlib_cache")
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, str(AUDIT / "sigma_y_birobust_pinn_20261203"))

import numpy as np
import matplotlib.pyplot as plt
import figure4_comparison as fig4


BASELINE = ROOT / "two_level_flip_robust" / "runs" / "four_output_robust_detuning5x_lr1em5_100k" / "controls.npz"
LATEST = AUDIT / "geometry_consistent_birobust_20261204" / "run" / "controls.npz"
OLD_GRID = AUDIT / "no_terminal_fidelity_20260924" / "controls_tau_dynamics.csv"
IDS = ("original_birobust", "geometry_consistent_birobust")
CONFIG = fig4.paper_figure.config()


def affinity():
    if os.name == "nt":
        import ctypes as ct
        kernel = ct.windll.kernel32
        kernel.GetCurrentProcess.restype = ct.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), sum(1 << i for i in range(6, 10))):
            print("Note: logical processor mask 6–9 unavailable; numerical workers remain single-threaded.", flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(path, name):
    with np.load(path) as a:
        tf = float(a["tf"])
        t = a["t_phys"] if "t_phys" in a else a["t"]
        z = t / tf
        np.testing.assert_allclose(z, (np.arange(400) + 0.5) / 400, rtol=0, atol=1e-14)
        return fig4.bpm.Protocol(name, np.arange(z.size), z, np.full(z.size, 1/z.size),
                                 a["omega"] * tf, a["delta"] * tf)


def compare_origin(original):
    archived = next(p for p in fig4.bpm.load_protocols(OLD_GRID) if p.protocol_id == fig4.ORIGINAL)
    np.testing.assert_array_equal(original.rabi_frequency_tau, archived.rabi_frequency_tau)
    np.testing.assert_array_equal(original.detuning_tau, archived.detuning_tau)
    np.testing.assert_allclose(original.tau_midpoint, archived.tau_midpoint, atol=1e-14, rtol=0)


def axes(sparse):
    points = []
    for sweep in fig4.bpm.physical_sweeps():
        values = sweep.values[np.array([0, 5, 10, 15, 20])] if sparse else sweep.values
        if sweep.identifier == "wavelength_um" and not sparse:
            values = np.unique(np.r_[values, 1.55 * np.array([0.7, 1.3])])
        points.extend((sweep.identifier, float(value)) for value in values)
    return points


def evaluate(task):
    design, sweep, value = task
    return fig4.sample(sweep, value, design)


def get_rows(designs, points, workers, cache):
    cache.mkdir(parents=True, exist_ok=True)
    cached = []
    pending = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for design in designs:
            for sweep, value in points:
                path = cache / f"{design.protocol_id}_{sweep}_{value:.9f}.json"
                if path.exists():
                    result = json.loads(path.read_text(encoding="utf-8"))
                    assert (result["protocol_id"], result["sweep_id"], result["parameter_value"]) == (design.protocol_id, sweep, value)
                    cached.append(result)
                else:
                    pending[pool.submit(evaluate, (design, sweep, value))] = path
        for future in as_completed(pending):
            row = future.result()
            if not np.all(np.isfinite([row[key] for key in ("target_mode_efficiency", "raw_target_mode_efficiency", "final_field_norm")])):
                raise ValueError(f"Invalid BPM result {row}")
            pending[future].write_text(json.dumps(row), encoding="utf-8")
            cached.append(row)
            print(f"{len(cached):3}/{len(designs)*len(points)} {row['protocol_id']} {row['sweep_id']} {row['parameter_value']:.5g} => {row['target_mode_efficiency']:.9f}", flush=True)
    return sorted(cached, key=lambda x: (x["sweep_id"], x["protocol_id"], x["parameter_value"]))


def figures(rows, suffix):
    """Keep archived single-error and STA curves as contextual reference traces."""
    archived = [row for row in fig4.original_rows() if row["protocol_id"] != fig4.ORIGINAL]
    fig, grid = plt.subplots(2, 2, figsize=(7.1, 5.2), layout="constrained")
    summaries = {}
    labels = (r"Center separation offset $\delta D$ ($\mu$m)", r"Index-contrast change (%)",
              r"Wavelength offset $\Delta\lambda/\lambda_0$ (%)", r"Length change $\Delta L/L_0$ (%)")
    styles = (("#285582", "--", "Original birobust PINN"), ("#B24338", "-", r"Geometry-consistent PINN"))
    for number, (panel, axis, xlabel) in enumerate(zip(fig4.paper_figure.PANEL_IDS, grid.flat, labels), 1):
        summary = summaries[panel] = {}
        for name in fig4.paper_figure.PANEL_IDS[panel]:
            if name == fig4.ORIGINAL:
                continue
            x, y = fig4.curve(archived, panel, name)
            _, line, label = fig4.paper_figure.STYLES[name]
            axis.plot(fig4.sweep_units(panel, x), 100*y, color="#A0A3A5", linestyle=line,
                      linewidth=1.0, label=label, zorder=1)
        for name, (color, line, label) in zip(IDS, styles, strict=True):
            x, y = fig4.curve(rows, panel, name)
            x = fig4.sweep_units(panel, x)
            center = int(np.argmin(np.abs(x)))
            summary[name] = dict(nominal_efficiency=float(y[center]), worst_on_grid=float(min(y)),
                                 grid_size=len(x), bounds=[float(x[0]), float(x[-1])],
                                 absolute_99_percent=fig4.contiguous_window(x, y, 0.0, 0.99),
                                 relative_99_percent=fig4.contiguous_window(x, y, 0.0, 0.99*y[center]))
            axis.plot(x, 100*y, color=color, linestyle=line, linewidth=1.65,
                      marker="o" if suffix.endswith("sparse") else None, markersize=3, label=label, zorder=3)
        axis.set(xlabel=xlabel, ylabel="Target-mode transfer (%)" if number % 2 else None,
                 ylim=(0, 103))
        axis.set_title(f"({chr(ord('a')+number-1)})", loc="left", fontsize=12)
        axis.axhline(99, color="#9A9DA1", linewidth=0.65, linestyle="--")
        axis.legend(loc="lower center", fontsize=7.1, frameon=False, handlelength=2.3)
    for extension in ("pdf", "png"):
        fig.savefig(HERE / f"bpm_device_comparison_{suffix}.{extension}", dpi=300)
    plt.close(fig)
    return summaries


def check_archived(rows):
    archived = {(r["sweep_id"], float(r["parameter_value"])): float(r["target_mode_efficiency"])
                for r in fig4.original_rows() if r["protocol_id"] == fig4.ORIGINAL}
    deltas = [r["target_mode_efficiency"] - archived[r["sweep_id"], r["parameter_value"]]
              for r in rows if r["protocol_id"] == IDS[0] and (r["sweep_id"], r["parameter_value"]) in archived]
    discrepancy = max(abs(v) for v in deltas)
    if discrepancy > 1e-8:
        raise ValueError(f"Original Fig. 4 reference does not reproduce: {discrepancy}")
    return dict(matched_points=len(deltas), maximum_absolute_difference=discrepancy)


def atomic_json(path, data):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scratch.replace(path)


def main(args):
    affinity()
    start = perf_counter()
    latest = Path(args.candidate) if args.candidate else LATEST
    original = protocol(BASELINE, IDS[0])
    compare_origin(original)
    new = protocol(latest, IDS[1])
    designs = original, new
    label = args.label
    dataset = HERE / label
    dataset.mkdir(exist_ok=True)
    sources = dict(original_sha256=digest(BASELINE), latest_sha256=digest(latest),
                   archive_sha256=digest(fig4.ORIGINAL_CSV), implementation_sha256=digest(Path(fig4.bpm.__file__)),
                   newest_path=str(latest.resolve()), original_path=str(BASELINE.resolve()),
                   config=asdict(CONFIG), convention_scale=0.5)
    source_file = dataset / "sources.json"
    if source_file.exists() and json.loads(source_file.read_text(encoding="utf-8")) != sources:
        raise ValueError(f"Cached dataset has different source inputs: {dataset}")
    atomic_json(source_file, sources)
    for sparse in ((True,) if args.sparse else (True, False)):
        suffix = f"{label}_{'sparse' if sparse else 'full'}"
        rows = get_rows(designs, axes(sparse), args.workers, dataset / "points")
        with (HERE / f"bpm_device_comparison_{suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        audit = check_archived(rows)
        metrics = figures(rows, suffix)
        atomic_json(HERE / f"bpm_metrics_{suffix}.json", dict(sources=sources, sparse=sparse,
                    elapsed_s=perf_counter()-start, original_archive_check=audit, scans=metrics))
        print(f"complete {suffix}, archive {audit}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument("--label", default="frozen")
    parser.add_argument("--candidate")
    main(parser.parse_args())
