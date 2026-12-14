"""Physical joint-error BPM and grid checks for the matched device comparison."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import json
from pathlib import Path

import compare_devices as cd
import matplotlib.pyplot as plt
import numpy as np


SOLVER = cd.fig4.bpm
GRID = ((12.5, 40.0, 8), (6.25, 80.0, 16), (3.125, 80.0, 32))
JOINT_AXES = np.linspace(-0.5, 0.5, 5), np.linspace(-1, 1, 5)


def centers(separation):
    """Same centerline convention as the archived TBC-BPM routine."""
    middle = separation[(separation.size - 1) // 2]
    later = np.arange(separation.size) + 1 >= separation.size / 2
    return (np.where(later, -separation + middle/2, -middle/2),
            np.where(later, middle/2, separation - middle/2))


def geometry(design, config, spacing=0.0, width=0.0):
    z, dz = SOLVER.build_longitudinal_grid(design, config)
    omega, delta = SOLVER.resample_protocol(design, z/config.device_length, config.resample_mode)
    gap, _, wl, wr = SOLVER.map_controls_to_geometry(omega, delta, config, 0.5)
    gap += spacing
    wl += width
    wr -= width
    xl, xr = centers(gap)
    return z, dz, gap, wl, wr, xl, xr


def resources(design):
    z, _, d, wl, wr, xl, xr = geometry(design, cd.CONFIG)
    return dict(length_um=float(z[-1] * 1e6), min_edge_gap_um=float(min(d - (wl + wr)/2) * 1e6),
                min_width_um=float(min(min(wl), min(wr)) * 1e6),
                midpoint_command_area_rad=float(np.dot(design.rabi_frequency_tau, design.interval_width_tau)),
                interpolated_command_area_rad=float(np.trapezoid(
                    SOLVER.resample_protocol(design, z/z[-1], cd.CONFIG.resample_mode)[0], z/z[-1])),
                left_endpoint_widths_um=[float(wl[0]*1e6), float(wl[-1]*1e6)],
                right_endpoint_widths_um=[float(wr[0]*1e6), float(wr[-1]*1e6)],
                endpoint_center_gaps_um=[float(d[0]*1e6), float(d[-1]*1e6)],
                left_endpoint_centers_um=[float(xl[0]*1e6), float(xl[-1]*1e6)],
                right_endpoint_centers_um=[float(xr[0]*1e6), float(xr[-1]*1e6)])


def tbc_stream(design, config, spacing=0.0, width=0.0):
    """Same TBC step and overlap as simulate_protocol, without its x-by-z arrays."""
    z, dz, _, wl, wr, xl, xr = geometry(design, config, spacing, width)
    x = np.linspace(-config.transverse_window/2, config.transverse_window/2,
                    round(config.transverse_window/config.transverse_step)+1)

    def index(mask):
        return np.where(mask, config.core_index, config.cladding_index)

    def guide(j):
        return index((np.abs(x-xl[j]) <= wl[j]/2) | (np.abs(x-xr[j]) <= wr[j]/2))

    _, launch = SOLVER.fundamental_mode(index(np.abs(x-xl[0]) <= wl[0]/2), config)
    field = launch.astype(complex)
    previous = guide(0)
    for j in range(1, len(z)-1):
        current = guide(j)
        field = SOLVER.fd_bpm_tbc_step(field, (previous+current)/2, dz, config)
        previous = current
    _, target = SOLVER.fundamental_mode(index(np.abs(x-xr[-2]) <= wr[-2]/2), config)
    return dict(target_mode_efficiency=float(abs(np.trapezoid(np.conj(target)*field))**2),
                final_field_norm=float(np.trapezoid(abs(field)**2)),
                output_z_um=float(z[-2]*1e6))


def grid_task(task):
    design, dx, win, subdivisions = task
    cfg = replace(cd.CONFIG, transverse_step=dx*1e-9, transverse_window=win*1e-6,
                  points_per_interval=subdivisions)
    return dict(protocol_id=design.protocol_id, dx_nm=dx, window_um=win,
                longitudinal_points_per_interval=subdivisions, **tbc_stream(design,cfg))


def joint_task(task):
    design, eps, epsd = task
    spacing = SOLVER.spacing_offset_for_rabi_error(eps, cd.CONFIG)
    width = SOLVER.width_offset_for_detuning_error(epsd, cd.CONFIG)
    output = tbc_stream(design, cd.CONFIG, spacing, width)
    return dict(protocol_id=design.protocol_id, coupling_error=float(eps), detuning_over_pi=float(epsd),
                spacing_offset_um=spacing*1e6, half_width_offset_nm=width*1e9, **output)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def joint_figure(rows, output):
    value = {}
    x, y = JOINT_AXES
    for name in cd.IDS:
        z = np.full((len(y), len(x)), np.nan)
        for r in rows:
            if r["protocol_id"] == name:
                z[np.flatnonzero(y == r["detuning_over_pi"])[0],
                  np.flatnonzero(x == r["coupling_error"])[0]] = 100*r["target_mode_efficiency"]
        if not np.all(np.isfinite(z)):
            raise RuntimeError("joint-error grid is incomplete")
        value[name] = z
    old, new = (value[key] for key in cd.IDS)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), layout="constrained")
    lim = np.max(np.abs(new-old))
    for k, (title, z, ax) in enumerate(zip(("Original PINN", "Geometry-consistent PINN", "Difference (pp)"),
                                              (old, new, new-old), axes, strict=True)):
        cmap = "RdBu_r" if k == 2 else "viridis"
        image = ax.pcolormesh(100*x, y, z, cmap=cmap, shading="nearest",
                              vmin=-lim if k == 2 else min(old.min(), new.min()),
                              vmax=lim if k == 2 else 100)
        ax.set_xticks(100*x)
        ax.set_yticks(y)
        ax.tick_params(labelsize=8, pad=2)
        ax.set_xlabel(r"$\varepsilon_\Omega$ (%)", fontsize=9)
        if k == 0:
            ax.set_ylabel(r"$\delta\Delta/\pi$", fontsize=9)
        ax.set_title(title, fontsize=9)
        scale = fig.colorbar(image, ax=ax, shrink=0.82)
        scale.ax.tick_params(labelsize=8, pad=2)
    for ext in ("pdf","png"):
        fig.savefig(output.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    result = {}
    for name, grid in value.items():
        worst = np.unravel_index(grid.argmin(), grid.shape)
        result[name] = dict(worst_fraction=float(grid[worst]/100),
                            worst_coupling_error=float(x[worst[1]]), worst_detuning_over_pi=float(y[worst[0]]),
                            minimum_spacing_only_fraction=float(grid[len(y)//2,:].min()/100),
                            minimum_width_only_fraction=float(grid[:,len(x)//2].min()/100),
                            passing_99_percent_count=int(np.sum(grid>=99)),
                            central_3x3_worst_fraction=float(grid[1:-1,1:-1].min()/100))
    result["target_gain_points"] = int(np.sum(new > old))
    result["largest_decrease_percentage_points"] = float(np.min(new-old))
    result["largest_increase_percentage_points"] = float(np.max(new-old))
    return result


def main(args):
    cd.affinity()
    latest = Path(args.candidate) if args.candidate else cd.LATEST
    paths = (cd.BASELINE, latest)
    designs = [cd.protocol(path, name) for path,name in zip(paths, cd.IDS, strict=True)]
    data = dict(sources={name:dict(path=str(path.resolve()), sha256=cd.digest(path))
                        for path,name in zip(paths, cd.IDS, strict=True)},
                resources={d.protocol_id:resources(d) for d in designs})
    tasks = [(d, *grid) for d in designs for grid in GRID]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fine = [t.result() for t in as_completed([pool.submit(grid_task,task) for task in tasks])]
        nominal = [r for r in fine if r["dx_nm"] == 12.5]
        for d in designs:
            r = next(row for row in nominal if row["protocol_id"] == d.protocol_id)
            check = cd.fig4.sample("spacing_offset_um", 0.0, d)["target_mode_efficiency"]
            if abs(r["target_mode_efficiency"]-check) > 1e-10:
                raise ValueError(f"TBC stream mismatch at the original grid: {r} vs {check}")
        data["nominal_grid_study"] = sorted(fine, key=lambda r:(r["protocol_id"],-r["dx_nm"]))
        cd.atomic_json(cd.HERE / f"validation_{args.label}.json",data)
        print(json.dumps(data,indent=2),flush=True)
        joint_tasks = [(d,float(e),float(a)) for d in designs for e in JOINT_AXES[0] for a in JOINT_AXES[1]]
        result = []
        for f in as_completed([pool.submit(joint_task,task) for task in joint_tasks]):
            r = f.result()
            result.append(r)
            print(f"{len(result)}/{len(joint_tasks)} {r['protocol_id']} {r['coupling_error']:+.3f} {r['detuning_over_pi']:+.2f} {r['target_mode_efficiency']:.8f}",flush=True)
    result.sort(key=lambda r:(r["protocol_id"],r["detuning_over_pi"],r["coupling_error"]))
    write_rows(cd.HERE / f"physical_two_error_{args.label}.csv",result)
    data["channel_matched_joint_scan"] = joint_figure(result, cd.HERE / f"physical_two_error_{args.label}")
    cd.atomic_json(cd.HERE / f"validation_{args.label}.json",data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1,5))
    parser.add_argument("--candidate")
    parser.add_argument("--label",default="frozen")
    main(parser.parse_args())
