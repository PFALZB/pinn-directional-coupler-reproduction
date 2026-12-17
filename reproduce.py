"""Run the analytic PINN design, scalar BPM, and manuscript drawing programs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_tree"
CODE = SOURCE / "paper_build_audit_20260921/jacobian_single_error_sigma_y_analytic_20261211"
TRAINER = (CODE / "two_level_reference_matched/zero_endpoint_detuning/other_curvatures_50k"
           / "analytic_fig4_reproduction_20261211/run_analytic_device_error.py")
FIGURES = ROOT / "figures"
DESIGNS = {
    "joint": "Joint",
    "spacing": "CurvatureSpacing", "contrast": "CurvatureContrast",
    "wavelength": "CurvatureWavelength", "length": "CurvatureLength",
    "birobust": "BirobustZero", "birobust-area-matched": "BirobustAreaMatched",
}
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")


def load_script(relative):
    path = FIGURES / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Workflow:
    def __init__(self, work, smoke, workers):
        self.work = work
        self.smoke = smoke
        self.workers = workers
        self.training = work / "training"
        self.figures = work / "figures"
        self.bpm = work / "bpm"
        work.mkdir(parents=True, exist_ok=True)
        self.bpm.mkdir(exist_ok=True)
        self.figures.mkdir(exist_ok=True)
        settings = work / "workflow.json"
        if settings.exists() and load_json(settings) != {"smoke": smoke}:
            raise ValueError(f"{work} was initialized in another mode. Use a fresh output directory.")
        dump_json(settings, {"smoke": smoke})

    def geometry_files(self):
        run_kind = "smoke" if self.smoke else "runs"
        files = {name: self.training / run_kind / design / "geometry.npz"
                 for design, name in DESIGNS.items()}
        missing = [path for path in files.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Run the train stage first. Missing geometry: {missing[0]}")
        return files

    def train(self):
        import psutil

        process = psutil.Process()
        cores = process.cpu_affinity() if hasattr(process, "cpu_affinity") else [None]
        workers = min(self.workers, len(cores))
        self.training.mkdir(exist_ok=True)

        def one(job):
            index, design = job
            command = [sys.executable, "-B", str(TRAINER), design, "--cpu",
                       str(cores[index % workers] or 0), "--output-root", str(self.training)]
            if design == "joint":
                command[2:4] = [str(CODE / "joint/train_joint.py")]
            if self.smoke:
                command += ["--smoke", "--steps", "1"]
            log = self.training / f"{design}.log"
            with log.open("w", encoding="utf-8") as file:
                code = subprocess.run(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT).returncode
            if code:
                raise RuntimeError(f"Training failed for {design}. See {log}")
            print(f"Trained {design}: {log}", flush=True)

        # One training process per worker, with one BLAS thread per process.
        for start in range(0, len(DESIGNS), workers):
            batch = list(enumerate(DESIGNS))[start:start + workers]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one, batch))

    def nominal(self, files):
        import numpy as np

        fig3 = load_script("fig3/generate_fig3_six_bpm_maps.py")
        sys.path.insert(0, str(SOURCE))
        import splitting_2waveguides_python as solver

        fig3.SOLVER = solver
        fig3.BASE_CONFIG = solver.SimulationConfig(
            points_per_interval=8, transverse_window=4e-5,
            transverse_step=1.25e-8, requested_longitudinal_step=1e-6,
        )
        fig3.OUTPUT_DIR = self.bpm
        specs = [{**spec, "path": files[spec["name"]]} for spec in fig3.GEOMETRIES]
        existing = {}
        if self.smoke:
            selected = {"dx_nm": 25.0, "steps": 200, "x_stride": 4, "z_stride": 2}
        else:
            selected = fig3.MAIN_GRID
        results = [
            existing.get(spec["name"]) or fig3.simulate(spec, selected, capture_map=True)
            for spec in specs
        ]
        fig3.export_maps(results)
        keys = ("panel", "name", "eta", "final_norm", "steps", "dx_nm", "dz_um")
        dump_json(self.bpm / "nominal_results.json",
                  {"results": [{key: row[key] for key in keys} for row in results]})

    def sweep(self, files):
        import numpy as np
        from scipy.interpolate import CubicHermiteSpline
        import sweep_kernel as kernel

        sys.path.insert(0, str(CODE))
        import bpm_scan

        device = bpm_scan.d
        base = device.ports.BASE
        solver = device.ports.SOLVER
        offsets = load_json(ROOT / "config/figure4_grid.json")

        @lru_cache(maxsize=None)
        def geometry(axis, role):
            if role == "reference":
                profile = device.source(device.AXES[axis])

                def evaluate(xi):
                    g = profile.sample(xi, "smoothed")
                    return g["gap"], g["half_width"]

                return evaluate
            name = DESIGNS["joint"] if role == "joint" else DESIGNS[axis] if role == "target" else (
                DESIGNS["birobust-area-matched" if axis == "wavelength" else "birobust"]
            )
            with np.load(files[name]) as data:
                splines = tuple(CubicHermiteSpline(data["xi"], data[k], data[k + "_prime"])
                                for k in ("gap", "half_width"))
            return lambda xi: tuple(spline(xi) for spline in splines)

        grids = {}
        for axis, roles in offsets.items():
            for role, samples in roles.items():
                if self.smoke:
                    samples = [samples[0], min(samples, key=lambda pair: abs(pair[1])), samples[-1]]
                grids[axis, role] = samples

        def one(job):
            axis, role, *_ = job
            return job, kernel.simulate(job, geometry(axis, role), base, solver,
                                        bpm_scan.BPM_AXES, smoke=self.smoke)

        rows = {}
        primary = 25.0 if self.smoke else kernel.PRIMARY_DX_NM
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            def collect(jobs):
                for job, result in pool.map(one, jobs):
                    rows[job] = result

            collect((axis, role, point, primary) for (axis, role), grid in grids.items()
                    for point, _ in grid)

        with (self.bpm / "figure4_curves.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("axis", "design", "display_offset", "efficiency", "dx_nm"))
            for (axis, role), grid in grids.items():
                for point, offset in grid:
                    result = rows[axis, role, point, primary]
                    writer.writerow((axis, role, offset, result["target"], result["dx_nm"]))
        print(f"BPM sweeps complete: {len(rows)} propagation runs.", flush=True)

    def simulate(self):
        files = self.geometry_files()
        self.nominal(files)
        self.sweep(files)

    def plot(self):
        files = self.geometry_files()
        fig2 = load_script("fig2/plot_fig2_six_device_geometries.py")
        fig2.OUT_DIR = self.figures / "fig2"
        for design in fig2.DESIGNS:
            design["path"] = files[design["name"]]
        fig2.main()

        fig3 = load_script("fig3/generate_fig3_six_bpm_maps.py")
        fig3.OUTPUT_DIR = self.figures / "fig3"
        summary = load_json(self.bpm / "nominal_results.json")
        fig3.plot_results(summary["results"], self.bpm / "six_bpm_maps.npz")

        fig4 = load_script("fig4/plot_four_error_robustness_no_grid.py")
        fig4.OUT_DIR = self.figures / "fig4"
        fig4.CURVES = self.bpm / "figure4_curves.csv"
        fig4.main()
        crop = load_script("fig4/crop_figure4.py")
        crop.SOURCE = fig4.OUT_DIR / "figure4_bpm_robustness_preview.pdf"
        crop.OUTPUT = fig4.OUT_DIR / "device_robustness_updated.pdf"
        crop.PNG = fig4.OUT_DIR / "device_robustness_updated.png"
        crop.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("all", "train", "bpm", "plot"), default="all")
    parser.add_argument("--smoke", action="store_true", help="One training step per design and reduced BPM grids.")
    parser.add_argument("--work-dir", type=Path, help="Local output directory.")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    work = (args.work_dir or ROOT / "work" / ("smoke" if args.smoke else "production")).resolve()
    pipeline = Workflow(work, args.smoke, args.workers)
    for stage, run in (("train", pipeline.train), ("bpm", pipeline.simulate), ("plot", pipeline.plot)):
        if args.stage in ("all", stage):
            run()


if __name__ == "__main__":
    main()
