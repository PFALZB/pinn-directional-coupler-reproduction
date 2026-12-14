from __future__ import annotations

import hashlib
import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter
from scipy.interpolate import CubicHermiteSpline


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
OUTPUT_DIR = HERE / "outputs"
DATA_ROOT = PACKAGE_ROOT / "inputs" / "current_geometries"
FIG2_BUILD = PACKAGE_ROOT / "fig2"
FIG2_VERIFICATION = FIG2_BUILD / "verification.json"

GEOMETRIES = (
    {
        "panel": "a",
        "name": "CurvatureSpacing",
        "title": "Second-derivative PINN: spacing",
        "path": DATA_ROOT / "CurvatureSpacing.npz",
    },
    {
        "panel": "b",
        "name": "CurvatureContrast",
        "title": "Second-derivative PINN: index contrast",
        "path": DATA_ROOT / "CurvatureContrast.npz",
    },
    {
        "panel": "c",
        "name": "BirobustZero",
        "title": "Birobust PINN",
        "path": DATA_ROOT / "BirobustZero.npz",
    },
    {
        "panel": "d",
        "name": "CurvatureWavelength",
        "title": "Second-derivative PINN: wavelength",
        "path": DATA_ROOT / "CurvatureWavelength.npz",
    },
    {
        "panel": "e",
        "name": "CurvatureLength",
        "title": "Second-derivative PINN: device length",
        "path": DATA_ROOT / "CurvatureLength.npz",
    },
    {
        "panel": "f",
        "name": "BirobustAreaMatched",
        "title": "Area-matched birobust PINN",
        "path": DATA_ROOT / "BirobustAreaMatched.npz",
    },
)

# The 80-um window and 2-mm device are exactly divided by both grids below.
MAIN_GRID = {"dx_nm": 2.5, "steps": 8000, "x_stride": 5, "z_stride": 10}
FINE_GRID = {"dx_nm": 1.5625, "steps": 12800, "x_stride": 8, "z_stride": 16}
CONVERGENCE_LIMIT_PP = 0.0005
WINDOW_UM = 80.0
DEVICE_LENGTH_MM = 2.0

SOLVER_DIR = PACKAGE_ROOT.parent / "source_tree"
PUBFIG_DIR = PACKAGE_ROOT / "support"
sys.path.insert(0, str(PUBFIG_DIR))
import pubfig as pf


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_fig2_inputs() -> dict:
    record = json.loads(FIG2_VERIFICATION.read_text(encoding="utf-8"))
    fig2_designs = {entry["name"]: entry for entry in record["designs"]}
    if set(fig2_designs) != {spec["name"] for spec in GEOMETRIES}:
        raise ValueError("Fig. 3 geometry names differ from the Fig. 2 inputs.")
    for spec in GEOMETRIES:
        entry = fig2_designs[spec["name"]]
        if sha256(spec["path"]) != entry["source_sha256"]:
            raise ValueError(f"Geometry hash differs from Fig. 2 for {spec['name']}.")
    return record


def load_geometry(path: Path):
    with np.load(path) as archive:
        required = {"xi", "gap", "half_width", "gap_prime", "half_width_prime"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} lacks {sorted(missing)}")
        xi = np.asarray(archive["xi"], dtype=float)
        gap = np.asarray(archive["gap"], dtype=float)
        half_width = np.asarray(archive["half_width"], dtype=float)
        gap_prime = np.asarray(archive["gap_prime"], dtype=float)
        half_width_prime = np.asarray(archive["half_width_prime"], dtype=float)
    if not all(values.shape == xi.shape for values in (gap, half_width, gap_prime, half_width_prime)):
        raise ValueError(f"Geometry arrays do not share the xi grid in {path}")
    if xi.size != 12801 or not np.isclose(xi[0], 0.0) or not np.isclose(xi[-1], 1.0):
        raise ValueError(f"Unexpected geometry grid in {path}")
    if np.any(np.diff(xi) <= 0) or any(np.any(~np.isfinite(v)) for v in (gap, half_width, gap_prime, half_width_prime)):
        raise ValueError(f"Invalid geometry data in {path}")
    return (
        CubicHermiteSpline(xi, gap, gap_prime),
        CubicHermiteSpline(xi, half_width, half_width_prime),
    )


def xy_sample_indices(length: int, stride: int) -> np.ndarray:
    indexes = np.arange(0, length, stride, dtype=int)
    if indexes[-1] != length - 1:
        indexes = np.append(indexes, length - 1)
    return indexes


def simulate(spec: dict, grid: dict, capture_map: bool) -> dict:
    started = time.perf_counter()
    gap_curve, width_curve = load_geometry(spec["path"])
    cfg = replace(
        BASE_CONFIG,
        device_length=DEVICE_LENGTH_MM * 1e-3,
        transverse_window=WINDOW_UM * 1e-6,
        transverse_step=grid["dx_nm"] * 1e-9,
        points_per_interval=max(1, grid["steps"] // 400),
    )
    steps = int(grid["steps"])
    z = np.linspace(0.0, cfg.device_length, steps + 1)
    tau = z / cfg.device_length
    gap = np.asarray(gap_curve(tau), dtype=float)
    half_width = np.asarray(width_curve(tau), dtype=float)
    if np.any(gap <= cfg.nominal_width) or np.any(np.abs(half_width) >= cfg.nominal_width):
        raise ValueError(f"Overlapping or nonpositive waveguides in panel ({spec['panel']}).")

    middle_gap = float(gap_curve(np.asarray([0.5]))[0])
    left_center = np.where(tau < 0.5, -middle_gap / 2.0, middle_gap / 2.0 - gap)
    right_center = left_center + gap
    widths = np.stack((cfg.nominal_width + half_width, cfg.nominal_width - half_width))
    centers = np.stack((left_center, right_center))

    x_count = round(cfg.transverse_window / cfg.transverse_step)
    x = np.linspace(-cfg.transverse_window / 2.0, cfg.transverse_window / 2.0, x_count + 1)
    if np.max(np.abs(centers) + widths / 2.0) >= cfg.transverse_window / 2.0:
        raise ValueError(f"Waveguide leaves the transverse window in panel ({spec['panel']}).")

    low = np.searchsorted(x, centers - widths / 2.0, side="left")
    high = np.searchsorted(x, centers + widths / 2.0, side="right")

    def profile(node: int, sides=(0, 1)) -> np.ndarray:
        index = np.full(x.shape, cfg.cladding_index, dtype=float)
        for side in sides:
            index[low[side, node] : high[side, node]] = cfg.core_index
        return index

    _, field = SOLVER.fundamental_mode(profile(0, (0,)), cfg)
    field = field.astype(complex)
    # Keep the same discrete inner-product convention as the existing Fig. 4
    # BPM scan for modal efficiencies.  Separately retain the x-weighted
    # integral for input-normalized intensity in physical transverse units.
    input_norm = float(np.trapezoid(np.abs(field) ** 2))
    input_power = float(np.trapezoid(np.abs(field) ** 2, x))
    if not np.isfinite((input_norm, input_power)).all() or min(input_norm, input_power) <= 0.0:
        raise ArithmeticError(f"Invalid launch power in panel ({spec['panel']}).")

    if capture_map:
        x_sample = xy_sample_indices(x.size, int(grid["x_stride"]))
        z_sample = xy_sample_indices(z.size, int(grid["z_stride"]))
        z_lookup = {int(index): slot for slot, index in enumerate(z_sample)}
        sampled_intensity = np.empty((x_sample.size, z_sample.size), dtype=np.float32)
        sampled_intensity[:, z_lookup[0]] = (
            np.abs(field[x_sample]) ** 2 / input_power * 1e-6
        ).astype(np.float32)
    else:
        x_sample = z_sample = sampled_intensity = None
        z_lookup = {}

    previous = profile(0)
    dz = cfg.device_length / steps
    for node in range(1, steps + 1):
        current = profile(node)
        field = SOLVER.fd_bpm_tbc_step(field, 0.5 * (previous + current), dz, cfg)
        previous = current
        if capture_map and node in z_lookup:
            sampled_intensity[:, z_lookup[node]] = (
                np.abs(field[x_sample]) ** 2 / input_power * 1e-6
            ).astype(np.float32)

    _, target_mode = SOLVER.fundamental_mode(profile(steps, (1,)), cfg)
    eta = float(np.abs(np.trapezoid(np.conj(target_mode) * field)) ** 2 / input_norm)
    final_norm = float(np.trapezoid(np.abs(field) ** 2) / input_norm)
    if not np.isfinite((eta, final_norm)).all() or eta < 0.0 or eta > final_norm + 1e-9:
        raise ArithmeticError(f"Invalid BPM readout in panel ({spec['panel']}): {eta}, {final_norm}")

    result = {
        "panel": spec["panel"],
        "name": spec["name"],
        "title": spec["title"],
        "dx_nm": float(grid["dx_nm"]),
        "dz_um": float(dz * 1e6),
        "steps": steps,
        "x_points": int(x.size),
        "eta": eta,
        "final_norm": final_norm,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if capture_map:
        result.update(
            x_um=(x[x_sample] * 1e6).astype(np.float32),
            z_mm=(z[z_sample] * 1e3).astype(np.float32),
            intensity=sampled_intensity,
            left_center_um=(left_center[z_sample] * 1e6).astype(np.float32),
            right_center_um=(right_center[z_sample] * 1e6).astype(np.float32),
            left_width_um=(widths[0, z_sample] * 1e6).astype(np.float32),
            right_width_um=(widths[1, z_sample] * 1e6).astype(np.float32),
        )
    print(
        f"({spec['panel']}) {spec['name']}: eta={eta:.12f}, "
        f"norm={final_norm:.12f}, dx={grid['dx_nm']} nm, "
        f"dz={dz * 1e6:.5f} um, elapsed={result['elapsed_seconds']:.1f} s",
        flush=True,
    )
    return result


def export_maps(results: list[dict]) -> Path:
    payload = {}
    first = results[0]
    payload["x_um"] = first["x_um"]
    payload["z_mm"] = first["z_mm"]
    for result in results:
        panel = result["panel"]
        payload[f"intensity_{panel}"] = result["intensity"]
        payload[f"left_center_um_{panel}"] = result["left_center_um"]
        payload[f"right_center_um_{panel}"] = result["right_center_um"]
        payload[f"left_width_um_{panel}"] = result["left_width_um"]
        payload[f"right_width_um_{panel}"] = result["right_width_um"]
    output = OUTPUT_DIR / "six_bpm_maps.npz"
    np.savez_compressed(output, **payload)
    return output


def plot_results(
    results: list[dict],
    maps_path: Path,
    formats: tuple[str, ...] = ("pdf", "svg", "png"),
) -> dict:
    pf.setup("default")
    plt.rcParams.update({
        "font.family": "cmr10",
        "font.size": 9,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Keep the six Fig. 2 geometries, but order the propagation panels so that
    # (a)-(d) follow the four device-error panels in Fig. 4; (e)-(f) compare
    # the two birobust designs with different coupling areas.
    display_order = (
        ("a", "CurvatureSpacing", "a"),
        ("b", "CurvatureContrast", "b"),
        ("c", "CurvatureWavelength", "d"),
        ("d", "CurvatureLength", "e"),
        ("e", "BirobustZero", "c"),
        ("f", "BirobustAreaMatched", "f"),
    )
    result_by_name = {result["name"]: result for result in results}
    for _, name, data_panel in display_order:
        if result_by_name.get(name, {}).get("panel") != data_panel:
            raise ValueError(f"BPM result and stored map key disagree for {name}.")

    with np.load(maps_path) as maps:
        common_peak = max(float(np.max(maps[f"intensity_{data_panel}"]))
                          for _, _, data_panel in display_order)
        fig, axes = plt.subplots(
            nrows=3,
            ncols=2,
            figsize=(170.0 / 25.4, 65.0 / 25.4),
            sharex=True,
            sharey=True,
            constrained_layout=False,
        )
        fig.subplots_adjust(
            left=0.14, right=0.89, bottom=0.19, top=0.90,
            wspace=0.12, hspace=0.42,
        )
        image = None
        for ax, (panel, name, data_panel) in zip(axes.ravel(), display_order, strict=True):
            x_um = maps["x_um"]
            z_mm = maps["z_mm"]
            intensity = maps[f"intensity_{data_panel}"] / common_peak
            image = ax.imshow(
                intensity,
                origin="lower",
                aspect="auto",
                extent=(float(z_mm[0]), float(z_mm[-1]), float(x_um[0]), float(x_um[-1])),
                cmap="viridis",
                norm=Normalize(vmin=0.0, vmax=1.0),
                interpolation="nearest",
            )
            zline = z_mm
            for center_key, width_key in (
                (f"left_center_um_{data_panel}", f"left_width_um_{data_panel}"),
                (f"right_center_um_{data_panel}", f"right_width_um_{data_panel}"),
            ):
                center = maps[center_key]
                width = maps[width_key]
                ax.plot(zline, center - width / 2.0, color="white", linewidth=0.5, alpha=0.9)
                ax.plot(zline, center + width / 2.0, color="white", linewidth=0.5, alpha=0.9)
            import matplotlib.patheffects as path_effects

            text_outline = [path_effects.Stroke(linewidth=1.5, foreground="#17202A"),
                            path_effects.Normal()]
            ax.text(
                0.98, 0.94, f"{panel}", transform=ax.transAxes,
                ha="right", va="top", fontsize=12, fontfamily="cmb10",
                color="white", path_effects=text_outline,
            )
            ax.set_xlim(0.0, DEVICE_LENGTH_MM)
            # Keep the full 80-um BPM window for the calculation, but crop
            # the display around the guides so the transfer paths are legible.
            ax.set_ylim(-25.0, 25.0)
            ax.set_xticks((0.0, 1.0, 2.0))
            ax.set_yticks((-25.0, 0.0, 25.0))
            ax.tick_params(direction="out", length=2.5, width=0.65, labelsize=11, pad=2)
            ax.grid(False)
        for ax in axes[-1, :]:
            ax.set_xlabel(r"$z$ (mm)", fontsize=12, labelpad=2)
        # Match the colorbar to the full three-row axis stack, and show one
        # common global normalization rather than independent panel scaling.
        fig.canvas.draw()
        top = axes[0, 0].get_position().y1
        bottom = axes[-1, 0].get_position().y0
        fig.supylabel(
            r"$x$ ($\mu$m)", x=0.060, y=(top + bottom) / 2.0,
            fontsize=12, va="center",
        )
        colorbar_ax = fig.add_axes([0.93, bottom, 0.014, top - bottom])
        colorbar = fig.colorbar(image, cax=colorbar_ax, ticks=(0, 0.25, 0.5, 0.75, 1.0))
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2g"))
        fig.text(
            0.937, bottom - 0.040, r"$I/I_{\max}$",
            ha="center", va="top", fontsize=9,
        )
        colorbar.ax.tick_params(labelsize=11, length=2.5, width=0.65, pad=2)
        print("pubfig.check:", pf.check(fig), flush=True)
        paths = pf.save(
            fig, "fig3_six_bpm_propagation", formats=formats, dpi=600,
            outdir=OUTPUT_DIR,
        )
        plt.close(fig)
    return {extension: str(path) for extension, path in paths.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate PDF/SVG/PNG from the saved six BPM maps without rerunning propagation.",
    )
    parser.add_argument(
        "--png-only",
        action="store_true",
        help="When combined with --plot-only, update only the PNG from saved BPM maps.",
    )
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        summary_path = HERE / "results.json"
        maps_path = PACKAGE_ROOT / "inputs" / "fig3" / "six_bpm_maps.npz"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        formats = ("png",) if args.png_only else ("pdf", "svg", "png")
        plot_results(summary["results"], maps_path, formats=formats)
        print(f"Replotted from saved BPM maps: {maps_path}", flush=True)
        return

    # Load the same scalar solver and base configuration used by the archived run.
    global SOLVER, BASE_CONFIG
    sys.path.insert(0, str(SOLVER_DIR))
    import splitting_2waveguides_python as SOLVER
    BASE_CONFIG = SOLVER.SimulationConfig(
        points_per_interval=8, transverse_window=4e-5,
        transverse_step=1.25e-8, requested_longitudinal_step=1e-6,
    )

    fig2_record = verify_fig2_inputs()
    fastest = max(
        GEOMETRIES,
        key=lambda spec: max(
            float(np.max(np.abs(np.load(spec["path"])["gap_prime"]))),
            float(np.max(np.abs(np.load(spec["path"])["half_width_prime"]))),
        ),
    )
    print(
        f"Grid pilot uses fastest-changing profile ({fastest['panel']}): {fastest['name']}",
        flush=True,
    )

    coarse_pilot = simulate(fastest, MAIN_GRID, capture_map=True)
    fine_pilot = simulate(fastest, FINE_GRID, capture_map=False)
    difference_pp = abs(coarse_pilot["eta"] - fine_pilot["eta"]) * 100.0
    use_fine = difference_pp > CONVERGENCE_LIMIT_PP
    print(
        f"Grid-pilot difference={difference_pp:.9g} percentage points; "
        f"threshold={CONVERGENCE_LIMIT_PP}; selected={'fine' if use_fine else 'integer main'} grid.",
        flush=True,
    )

    selected_grid = FINE_GRID if use_fine else MAIN_GRID
    results = []
    for spec in GEOMETRIES:
        if spec["name"] == fastest["name"]:
            if use_fine:
                results.append(simulate(spec, FINE_GRID, capture_map=True))
            else:
                results.append(coarse_pilot)
        else:
            results.append(simulate(spec, selected_grid, capture_map=True))

    if len({result["intensity"].shape for result in results}) != 1:
        raise RuntimeError("The six exported intensity maps do not share a common sampled grid.")
    maps_path = export_maps(results)
    figure_paths = plot_results(results, maps_path)
    caption = (
        "Scalar paraxial BPM propagation of the six waveguide geometries in Fig. 2, "
        "with panels (a)–(f) matched one-to-one to Fig. 2. The color scale is shared "
        "across panels and shows intensity divided by the common maximum; white curves "
        "indicate the waveguide boundaries."
    )
    (OUTPUT_DIR / "caption_draft.txt").write_text(caption + "\n", encoding="utf-8")

    results_for_json = [
        {key: value for key, value in result.items() if key not in {
            "x_um", "z_mm", "intensity", "left_center_um", "right_center_um",
            "left_width_um", "right_width_um",
        }}
        for result in results
    ]
    summary = {
        "description": "Six-panel nominal full-field scalar BPM propagation, matched to current Fig. 2 geometries.",
        "figure2_order": [entry["name"] for entry in fig2_record["designs"]],
        "layout": "2 columns x 3 rows; displayed panels (a)-(f) match Fig. 2",
        "grid_selection": {
            "main_candidate": MAIN_GRID,
            "fine_check": FINE_GRID,
            "pilot_design": fastest["name"],
            "pilot_panel": fastest["panel"],
            "pilot_main_eta": coarse_pilot["eta"],
            "pilot_fine_eta": fine_pilot["eta"],
            "difference_percentage_points": difference_pp,
            "acceptance_limit_percentage_points": CONVERGENCE_LIMIT_PP,
            "selected_grid": selected_grid,
        },
        "device": {
            "length_mm": DEVICE_LENGTH_MM,
            "transverse_window_um": WINDOW_UM,
            "core_index": BASE_CONFIG.core_index,
            "cladding_index": BASE_CONFIG.cladding_index,
            "wavelength_um": BASE_CONFIG.wavelength * 1e6,
            "output_plane": "z=L; discrete overlap with normalized right-guide fundamental mode, matching Fig. 4 BPM",
        },
        "map_sampling": {
            "map_shape_per_panel": list(results[0]["intensity"].shape),
            "intensity_units": "micrometer^-1, normalized to launched input power with the transverse integral",
            "shared_color_scale_max": float(max(np.max(r["intensity"]) for r in results)),
        },
        "results": results_for_json,
        "input_sha256": {
            "generator_script": sha256(Path(__file__)),
            "fig2_script": sha256(FIG2_BUILD / "plot_fig2_six_device_geometries.py"),
            "fig2_verification": sha256(FIG2_VERIFICATION),
            **{spec["name"]: sha256(spec["path"]) for spec in GEOMETRIES},
            "bpm_solver": sha256(Path(SOLVER.__file__)),
        },
        "generated_files": {
            "maps": str(maps_path),
            "figure": figure_paths,
            "caption": str(OUTPUT_DIR / "caption_draft.txt"),
        },
        "caption": caption,
    }
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(summary["input_sha256"], indent=2) + "\n", encoding="utf-8")
    print(f"Saved compressed maps: {maps_path}", flush=True)
    for extension, path in figure_paths.items():
        print(f"{extension}: {path}", flush=True)
    print("BPM efficiencies:", flush=True)
    for result in results:
        print(f"  ({result['panel']}) {result['name']}: {100*result['eta']:.8f}%", flush=True)
    print(f"Results metadata: {HERE / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
