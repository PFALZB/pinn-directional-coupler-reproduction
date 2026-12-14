"""Matched two-ended smoothing and prospective geometry-projection validation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import compare_devices as cd
from device_validation import SOLVER, geometry, write_rows

import numpy as np
from scipy.interpolate import BPoly, PchipInterpolator


BASE = cd.CONFIG
PORT_FRACTION = 0.1
SPACING_UM = (-0.5, 0.0, 0.5)
DETUNING_OVER_PI = (-0.5, 0.0, 0.5)
LENGTH_MM = (2.0, 1.8)
LAYOUTS = ("frozen", "smoothed")
POINTS = 6400
DX_NM = 3.125
WINDOW_UM = 80.0
PATHS = dict(zip(cd.IDS, (cd.BASELINE, cd.LATEST), strict=True))
PREDICTIONS = cd.HERE / "matched_port_predictions.csv"


class Profile:
    def __init__(self, design, spacing_um, detuning_over_pi):
        self.design = design
        self.omega = PchipInterpolator(design.tau_midpoint, design.rabi_frequency_tau)
        self.delta = PchipInterpolator(design.tau_midpoint, design.detuning_tau)
        self.spacing = spacing_um * 1e-6
        self.width = SOLVER.width_offset_for_detuning_error(detuning_over_pi, BASE)
        self.decay = BASE.coupling_decay_per_um * 1e6
        self.middle = self.frozen_gap(np.asarray([0.5]))[0][0]
        self.ends = tuple(self.end_curve(*points) for points in
                          ((0.0, PORT_FRACTION), (1-PORT_FRACTION, 1.0)))

    def frozen_gap(self, t):
        a = self.design.tau_midpoint
        clipped = np.clip(t, a[0], a[-1])
        active = (t > a[0]) & (t < a[-1])
        w = self.omega(clipped)
        w1 = self.omega(clipped, nu=1) * active
        w2 = self.omega(clipped, nu=2) * active
        distance = BASE.reference_separation_um * 1e-6 + self.spacing
        distance = distance - np.log(w/(2*BASE.device_length*BASE.coupling_at_reference))/self.decay
        return distance, -w1/(w*self.decay), -(w2/w-(w1/w)**2)/self.decay

    def end_curve(self, first, last):
        x = np.asarray([first, last])
        data = np.column_stack(self.frozen_gap(x))
        # Match the existing frozen port and the geometry through curvature at the join.
        data[0 if first == 0 else 1, 1:] = 0
        return BPoly.from_derivatives(x, data)

    def sample(self, t, layout):
        gap, gap_prime, gap_second = self.frozen_gap(t)
        if layout == "smoothed":
            for mask, curve in zip((t <= PORT_FRACTION, t >= 1-PORT_FRACTION), self.ends, strict=True):
                for order, values in enumerate((gap, gap_prime, gap_second)):
                    values[mask] = curve(t[mask], nu=order)
        a = self.design.tau_midpoint
        clipped = np.clip(t, a[0], a[-1])
        active = (t > a[0]) & (t < a[-1])
        slope = self.delta(clipped, nu=1) * active
        width = (self.delta(clipped)/(2*BASE.device_length) + BASE.detuning_offset)/BASE.detuning_per_width_m
        width += self.width
        half = self.middle/2
        left = np.where(t < 0.5, -half, half-gap)
        right = left + gap
        center_prime = np.where(t < 0.5, gap_prime/2, -gap_prime/2)
        return dict(gap=gap, gap_prime=gap_prime, gap_second=gap_second,
                    half_width=width, half_width_prime=slope/(2*BASE.device_length*BASE.detuning_per_width_m),
                    left=left, right=right, center_prime=center_prime)

    def check(self, length_mm):
        t = np.linspace(0, 1, 12801)
        f, s = (self.sample(t, layout) for layout in LAYOUTS)
        for key in ("gap", "half_width", "left", "right"):
            np.testing.assert_allclose(f[key][[0, -1]], s[key][[0, -1]], rtol=0, atol=1e-14)
        middle = (t >= PORT_FRACTION) & (t <= 1-PORT_FRACTION)
        for key in f:
            np.testing.assert_allclose(f[key][middle], s[key][middle], rtol=0, atol=1e-13)
        np.testing.assert_allclose(s["gap_prime"][[0,-1]], 0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(s["gap_second"][[0,-1]], 0, atol=1e-11, rtol=0)
        if any(np.min(g["gap"]) <= BASE.nominal_width or np.max(abs(g["half_width"])) >= BASE.nominal_width
               for g in (f, s)):
            raise ValueError("Cores overlap or nonpositive widths occur")
        step = length_mm*1e-3
        result = {}
        for name, g in zip(LAYOUTS, (f, s), strict=True):
            row = {}
            for label, region in (("entrance", t <= PORT_FRACTION), ("exit", t >= 1-PORT_FRACTION)):
                slope = abs(g["gap_prime"][region])/step
                curvature = abs(g["gap_second"][region])/step**2/(1+slope**2)**1.5
                row[f"{label}_max_slopes_dx_dz"] = float(slope.max())
                row[f"{label}_max_curvature_per_m"] = float(curvature.max())
            for key, values in g.items():
                if key in ("left", "right", "gap", "half_width"):
                    row[key+"_port_values_um"] = (values[[0,-1]]*1e6).tolist()
            row["min_edge_gap_um"] = float((min(g["gap"])-BASE.nominal_width)*1e6)
            result[name] = row
        return result


def tasks():
    return list(product(cd.IDS, LAYOUTS, LENGTH_MM, SPACING_UM, DETUNING_OVER_PI))


def base_row(case):
    name, layout, length, spacing, detuning = case
    return dict(protocol_id=name, layout=layout, length_mm=length, spacing_offset_um=spacing,
                detuning_over_pi_at_2mm=detuning,
                half_width_offset_nm=SOLVER.width_offset_for_detuning_error(detuning, BASE)*1e9,
                coupling_error_in_geometry_fit=float(np.expm1(-BASE.coupling_decay_per_um*spacing)))


def two_mode_eff(k, y, d, dt):
    u, v = 0j, 1+0j  # Right, left order in the projected propagation.
    for xx, yy, dd in zip(k, y, d, strict=True):
        complex_k = xx + 1j*yy
        gap = np.sqrt(dd*dd + abs(complex_k)**2)
        c = np.cos(gap*dt/2)
        s = -.5j*dt*np.sinc(gap*dt/(2*np.pi))
        u, v = (c+s*dd)*u + s*complex_k*v, s*complex_k.conjugate()*u + (c-s*dd)*v
    if abs(abs(u)**2+abs(v)**2-1) > 1e-10:
        raise ArithmeticError("Closed propagation failed its unit-norm check")
    return float(abs(u)**2)


def predict(points):
    from geometry_dynamics import Waveguide
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float64)
    project = Waveguide().layer.from_geometry
    t = (np.arange(points-1)+0.5)/points
    rows = []
    resource = {}
    for name in cd.IDS:
        design = cd.protocol(PATHS[name], name)
        for spacing, detuning in product(SPACING_UM, DETUNING_OVER_PI):
            profile = Profile(design, spacing, detuning)
            for length in LENGTH_MM:
                key = f"{name}|{length:.1f}mm|{spacing:+.1f}um|{detuning:+.1f}pi"
                resource[key] = profile.check(length)
        coefficients = {}
        for layout, spacing, detuning in product(LAYOUTS, SPACING_UM, DETUNING_OVER_PI):
            g = Profile(design, spacing, detuning).sample(t, layout)
            actual = project(*(tensor(g[key]) for key in ("gap", "half_width", "gap_prime", "half_width_prime")),
                             tensor(t), center_prime_m=tensor(g["center_prime"]))
            coefficients[layout, spacing, detuning] = tuple(actual[k].detach().numpy() for k in ("kx", "ky", "Delta"))
        for case in (case for case in tasks() if case[0] == name):
            _, layout, length, spacing, detuning = case
            nominal_k, nominal_y, nominal_d = coefficients[layout, 0.0, 0.0]
            k, y, d = coefficients[layout, spacing, detuning]
            row = base_row(case)
            ratio = length/(BASE.device_length*1e3)
            scale = 1 + row["coupling_error_in_geometry_fit"]
            row["ideal_projected"] = two_mode_eff(ratio*nominal_k*scale, nominal_y*scale,
                                                 ratio*(nominal_d+np.pi*detuning), 1/points)
            row["physical_projected"] = two_mode_eff(ratio*k, y, ratio*d, 1/points)
            if spacing == detuning == 0:
                np.testing.assert_allclose(row["ideal_projected"], row["physical_projected"], atol=1e-13)
            rows.append(row)
    return rows, resource


def bpm_task(task):
    case, points, dx_nm = task
    name, layout, length, spacing, detuning = case
    design = cd.protocol(PATHS[name], name)
    config = replace(BASE, device_length=length*1e-3, transverse_step=dx_nm*1e-9,
                     transverse_window=WINDOW_UM*1e-6, points_per_interval=points//400)
    z, dz = SOLVER.build_longitudinal_grid(design, config)
    t = z/z[-1]
    p = Profile(design, spacing, detuning)
    g = p.sample(t, layout)
    wl, wr = BASE.nominal_width+g["half_width"], BASE.nominal_width-g["half_width"]
    if length == 2.0 and layout == "frozen":
        _, _, d, left_w, right_w, left_x, right_x = geometry(design, config, p.spacing, p.width)
        np.testing.assert_allclose((g["gap"], wl, wr, g["left"], g["right"]),
                                   (d, left_w, right_w, left_x, right_x), rtol=0, atol=5e-14)
    x = np.linspace(-config.transverse_window/2, config.transverse_window/2,
                    round(config.transverse_window/config.transverse_step)+1)

    def index(mask):
        return np.where(mask, config.core_index, config.cladding_index)

    def arm(j, side):
        w = wl if side == "left" else wr
        return abs(x-g[side][j]) <= w[j]/2

    def powers(j, field):
        modes = [SOLVER.fundamental_mode(index(arm(j, side)), config)[1] for side in ("left", "right")]
        data = np.stack(modes)
        gram = np.trapezoid(data[:,None,:]*data[None,:,:], axis=-1)
        val, vec = np.linalg.eigh(gram)
        ortho_overlaps = ((vec/np.sqrt(val)) @ vec.T) @ np.trapezoid(data*field, axis=-1)
        norm = float(np.trapezoid(abs(field)**2))
        lef, rig = abs(ortho_overlaps)**2
        return dict(window_norm=norm, left_orthogonalized=float(lef), right_orthogonalized=float(rig),
                    outside_orthogonalized=float(norm-lef-rig),
                    isolated_right=float(abs(np.trapezoid(modes[1]*field))**2))

    _, launch = SOLVER.fundamental_mode(index(arm(0, "left")), config)
    field = launch.astype(complex)
    previous = index(arm(0, "left") | arm(0, "right"))
    snapshots = {0: "input", round(points*PORT_FRACTION): "entrance_join",
                 round(points*(1-PORT_FRACTION)): "exit_join", len(z)-2: "output"}
    row = base_row(case)
    row.update(dx_nm=dx_nm, points=points, output_z_mm=float(z[-2]*1e3))
    row.update({"input_"+k: val for k, val in powers(0,field).items()})
    for j in range(1,len(z)-1):
        current = index(arm(j, "left") | arm(j, "right"))
        field = SOLVER.fd_bpm_tbc_step(field, (previous+current)/2, dz, config)
        previous = current
        if j in snapshots:
            row.update({snapshots[j]+"_"+k: val for k, val in powers(j, field).items()})
    return row


def run_bpm(cases, workers, points, dx_nm):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(bpm_task,(case,points,dx_nm)): case for case in cases}
        output = {}
        for f in as_completed(futures):
            case = futures[f]
            output[case] = f.result()
            print(f"{case} {output[case]['output_isolated_right']:.10f}", flush=True)
    return output


def score(pred, observed):
    out = {}
    for name, layout, length in product(cd.IDS, LAYOUTS, LENGTH_MM):
        cases = [case for case in observed if case[:3] == (name,layout,length)]
        if not cases:
            continue
        truth = np.array([observed[case]["output_isolated_right"] for case in cases])
        records = {"bpm_worst": float(min(truth)), "bpm_passing": int(sum(truth >= 0.99)), "points":len(cases)}
        for predictor in ("ideal_projected", "physical_projected"):
            estimate = np.array([pred[case][predictor] for case in cases])
            records[predictor] = dict(mean_absolute_deviation=float(np.mean(abs(estimate-truth))),
                                      worst_absolute_deviation=float(max(abs(estimate-truth))),
                                      false_passes=[case[3:] for case,val,label in zip(cases,estimate,truth,strict=True)
                                                    if val >= 0.99 > label],
                                      false_failures=[case[3:] for case,val,label in zip(cases,estimate,truth,strict=True)
                                                      if label >= 0.99 > val])
        out["|".join((name,layout,str(length)))] = records
    return out


def read_pred():
    with PREDICTIONS.open(newline="", encoding="utf-8") as file:
        return {(r["protocol_id"],r["layout"],float(r["length_mm"]),float(r["spacing_offset_um"]),
                 float(r["detuning_over_pi_at_2mm"])):
                {key:float(r[key]) for key in ("ideal_projected","physical_projected")}
                for r in csv.DictReader(file)}


def main(args):
    cd.affinity()
    if args.stage == "predict":
        if PREDICTIONS.exists():
            raise FileExistsError(PREDICTIONS)
        sys.path.insert(0, str(cd.AUDIT / "geometry_consistent_birobust_20261204"))
        pred, resource = predict(POINTS)
        write_rows(PREDICTIONS, pred)
        cd.atomic_json(cd.HERE / "matched_port_resources.json", resource)
        print(f"Saved {len(pred)} forward predictions; no BPM used", flush=True)
        return
    pred = read_pred()
    if args.stage == "refine":
        cases = [case for case in tasks() if case[2] == 2.0 and (case[3:] == (0.0,0.0) or case[3] == 0.5)]
        results = run_bpm(cases, args.workers, 12800, DX_NM/2)
    else:
        cases = [case for case in tasks() if case[2] == 2.0 or case[3:] == (0.0,0.0)]
        results = run_bpm(cases, args.workers, POINTS, DX_NM)
        if all(results[(name,"frozen",1.8,0.0,0.0)]["output_isolated_right"] > .95 for name in cd.IDS):
            holdout = [case for case in tasks() if case[2] == 1.8 and case[3:] != (0.0,0.0)]
            results.update(run_bpm(holdout, args.workers, POINTS, DX_NM))
    out = cd.HERE / f"matched_port_{args.stage}"
    write_rows(out.with_suffix(".csv"), [dict(results[case],**pred[case]) for case in sorted(results)])
    cd.atomic_json(out.with_suffix(".json"), dict(prediction_sha256=cd.digest(PREDICTIONS),
        solver_sha256=cd.digest(Path(SOLVER.__file__)), implementation_sha256=cd.digest(Path(__file__)),
        control_files={key: dict(path=str(path), sha256=cd.digest(path)) for key,path in PATHS.items()},
        scopes=score(pred, results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict","bpm","refine"))
    parser.add_argument("--workers", type=int, default=4, choices=range(1,5))
    main(parser.parse_args())
