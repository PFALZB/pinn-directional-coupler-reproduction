"""Repropagate both Tseng 2014 analytic couplers for manuscript Fig. 4.

Physics contract: Eq. (14) with the Omega-coupler q_Omega=0 branch and
Eqs. (18)--(20) with alpha=-0.206 define dimensionless controls on tau=z/L.
The source's 1 mm polymer devices are not reproduced.  Each control is mapped
to the manuscript's nominal 2 mm geometry with the same adopted geometry map,
scalar paraxial BPM, fixed-grid settings, and input-normalized target-mode
efficiency as the frozen learned controls.  Three physical-error panels use
the Omega-coupler; wavelength uses the Delta-coupler.  No BPM optimization is
performed.  Output grade: manuscript comparison within this parameterized model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = PAPER_DIR.parents[1]
sys.path.insert(0, str(ROOT))

import splitting_2waveguides_python as bpm  # noqa: E402
from reproduce_tseng2014 import analytic_fields  # noqa: E402


SOURCE_CSV = ROOT / "paper_build_audit_20260921" / "no_terminal_fidelity_20260924" / "refined_variable_robustness" / "refined_variable_robustness.csv"
STEM = "refined_variable_robustness_with_2014_dual"
OUTPUT_DIR = PAPER_DIR / "figures"
OMEGA_ID = "tseng_2014_omega_coupler"
DELTA_ID = "tseng_2014_delta_coupler"
GOLDEN_RATIO = (1.0 + np.sqrt(5.0)) / 2.0
CMR_FONT = font_manager.FontProperties(
    fname=str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "cmr10.ttf"),
    size=12,
)

PANEL_IDS = {
    "spacing_offset_um": (
        "free_rabi_amplitude_robust_smoothed", "free_joint_two_error_robust", OMEGA_ID
    ),
    "core_cladding_contrast_change_percent": (
        "free_rabi_amplitude_robust_smoothed", "free_joint_two_error_robust", OMEGA_ID
    ),
    "wavelength_um": (
        "free_static_detuning_robust", "free_joint_two_error_robust", DELTA_ID
    ),
    "longitudinal_scale": (
        "free_rabi_amplitude_robust_smoothed", "free_joint_two_error_robust", OMEGA_ID
    ),
}

STYLES = {
    "free_rabi_amplitude_robust_smoothed": ("#D17C62", "--", r"$\Omega$-only PINN"),
    "free_static_detuning_robust": ("#4C78A8", "--", r"$\Delta$-only PINN"),
    "free_joint_two_error_robust": ("#4E8B78", "-", "Birobust PINN"),
    OMEGA_ID: ("#4B4B4B", ":", r"Tseng 2014 $\Omega$-coupler"),
    DELTA_ID: ("#8A7698", "-.", r"Tseng 2014 $\Delta$-coupler"),
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_rows() -> list[dict[str, str]]:
    with SOURCE_CSV.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for sweep in bpm.physical_sweeps():
        for protocol_id in PANEL_IDS[sweep.identifier][:2]:
            count = sum(
                row["sweep_id"] == sweep.identifier and row["protocol_id"] == protocol_id
                for row in rows
            )
            if count != 21:
                raise ValueError(f"expected 21 saved samples for {sweep.identifier}/{protocol_id}; got {count}")
    return rows


def analytic_protocol(design: str) -> tuple[bpm.Protocol, float]:
    fields = analytic_fields(400, t_final=3.0, design=design)
    tau = np.asarray(fields["s"], dtype=float)
    protocol = bpm.Protocol(
        protocol_id=OMEGA_ID if design == "omega" else DELTA_ID,
        interval_index=np.arange(tau.size),
        tau_midpoint=tau,
        interval_width_tau=np.full(tau.size, 1.0 / tau.size),
        rabi_frequency_tau=3.0 * np.asarray(fields["omega"], dtype=float),
        detuning_tau=3.0 * np.asarray(fields["detuning"], dtype=float),
    )
    if bpm.exact_two_level_target(protocol) < 0.999999:
        raise ValueError(f"{design} analytic protocol fails nominal two-level transfer")
    return protocol, float(fields["signed_area"])


def config() -> bpm.SimulationConfig:
    return bpm.SimulationConfig(
        device_length=2.0e-3,
        transverse_window=40.0e-6,
        transverse_step=12.5e-9,
        points_per_interval=8,
        requested_longitudinal_step=1.0e-6,
    )


def run_reference(
    rows: list[dict[str, str]], protocols: dict[str, bpm.Protocol]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for sweep in bpm.physical_sweeps():
        sweep_id = sweep.identifier
        reference_id = PANEL_IDS[sweep_id][2]
        values = sorted({
            float(row["parameter_value"])
            for row in rows
            if row["sweep_id"] == sweep_id and row["protocol_id"] == PANEL_IDS[sweep_id][0]
        })
        if len(values) != 21:
            raise ValueError(f"expected 21 scan values for {sweep_id}")
        for value in values:
            case_config, spacing_offset, longitudinal_scale = bpm.perturbation_configuration(
                config(), sweep_id, value
            )
            result = bpm.simulate_protocol(
                protocols[reference_id],
                case_config,
                convention_scale=0.5,
                spacing_offset=spacing_offset,
                longitudinal_scale=longitudinal_scale,
            )
            output.append(
                {
                    "sweep_id": sweep_id,
                    "protocol_id": reference_id,
                    "parameter_value": value,
                    "target_mode_efficiency": float(result.normalized_eff_right),
                    "raw_target_mode_efficiency": float(result.matlab_eff_right),
                    "final_field_norm": float(result.final_field_norm),
                }
            )
            print(sweep_id, f"{value:g}", f"{result.normalized_eff_right:.8f}", flush=True)
    return output


def cached_reference(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Reuse saved 2014 BPM samples only if code, grid, and scan keys match."""
    metadata = json.loads((OUTPUT_DIR / f"{STEM}_manifest.json").read_text(encoding="utf-8"))
    for key, path in (
        ("bpm_backend", ROOT / "splitting_2waveguides_python.py"),
        ("analytic_module", PAPER_DIR / "scripts" / "reproduce_tseng2014.py"),
    ):
        if metadata["source_sha256"][key] != digest(path):
            raise ValueError(f"{key} changed; use --recompute-reference")
    expected_grid = {"window_um": 40.0, "dx_nm": 12.5,
                     "points_per_interval": 8, "requested_dz_um": 1.0}
    if metadata["grid"] != expected_grid:
        raise ValueError("Cached reference grid differs; use --recompute-reference")
    with (OUTPUT_DIR / f"{STEM}.csv").open(newline="", encoding="utf-8") as stream:
        reference = [row for row in csv.DictReader(stream)
                     if row["protocol_id"] in (OMEGA_ID, DELTA_ID)]
    keys = [(row["sweep_id"], row["protocol_id"], float(row["parameter_value"]))
            for row in reference]
    expected = {(row["sweep_id"], PANEL_IDS[row["sweep_id"]][2],
                 float(row["parameter_value"])) for row in rows}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Incomplete cached reference samples; use --recompute-reference")
    if "reference_rows_sha256" in metadata:
        if reference_digest(reference) != metadata["reference_rows_sha256"]:
            raise ValueError("Cached reference values changed; use --recompute-reference")
    return reference


def reference_digest(rows: list[dict[str, object]]) -> str:
    normalized = [{key: (str(value) if key in ("sweep_id", "protocol_id") else float(value))
                   for key, value in row.items()} for row in rows]
    normalized.sort(key=lambda row: (row["sweep_id"], row["protocol_id"], row["parameter_value"]))
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()


def selected_rows(
    source: list[dict[str, str]], reference: list[dict[str, object]]
) -> list[dict[str, object]]:
    return [
        row for row in source
        if row["protocol_id"] in PANEL_IDS[row["sweep_id"]][:2]
    ] + reference


def plot(rows: list[dict[str, object]], *, output_stem: Path | None = None) -> None:
    if output_stem is None:
        output_stem = OUTPUT_DIR / STEM
    labels = {
        "spacing_offset_um": r"$\delta D$ ($\mu$m)",
        "core_cladding_contrast_change_percent": r"$\delta n$ (%)",
        "wavelength_um": r"$\Delta\lambda/\lambda_0$ (%)",
        "longitudinal_scale": r"$\Delta L/L_0$ (%)",
    }
    figure, axes = plt.subplots(
        2, 2, figsize=(5.0925, 3.85), sharey=True, constrained_layout=True
    )
    for panel_index, (axis, sweep_id) in enumerate(zip(axes.flat, PANEL_IDS, strict=True)):
        panel_x = None
        is_wavelength = sweep_id == "wavelength_um"
        sample_counts = (21, 23) if is_wavelength else (21,)
        for protocol_id in PANEL_IDS[sweep_id]:
            selected = sorted(
                (
                    row for row in rows
                    if row["sweep_id"] == sweep_id and row["protocol_id"] == protocol_id
                ),
                key=lambda row: float(row["parameter_value"]),
            )
            if len(selected) not in sample_counts:
                raise ValueError(f"incomplete figure curve: {sweep_id}/{protocol_id}")
            x = np.asarray([float(row["parameter_value"]) for row in selected])
            if is_wavelength:
                x = 100.0 * (x - 1.55) / 1.55
            elif sweep_id == "longitudinal_scale":
                x = 100.0 * (x - 1.0)
            y = [float(row["target_mode_efficiency"]) for row in selected]
            if not np.all(np.isfinite(y)):
                raise ValueError(f"nonfinite figure data: {sweep_id}/{protocol_id}")
            if panel_x is None:
                panel_x = x
            elif x.shape != panel_x.shape or not np.allclose(x, panel_x, rtol=0.0, atol=1e-10):
                raise ValueError(f"curve grids differ in {sweep_id}")
            color, linestyle, label = STYLES[protocol_id]
            axis.plot(x, y, color=color, linestyle=linestyle, linewidth=1.4, label=label)
        if is_wavelength and len(panel_x) == 23:
            ticks = [-30, -15, 0, 15, 30]
            if not np.allclose(panel_x[[0, -1]], [-30, 30], rtol=0.0, atol=1e-10):
                raise ValueError("wavelength endpoints must be at -30% and +30%")
            xlim = (-30, 30)
        else:
            tick_indices = np.linspace(0, len(panel_x) - 1, 5, dtype=int)
            ticks = panel_x[tick_indices]
            xlim = (float(panel_x[0]), float(panel_x[-1]))
            if is_wavelength:
                axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axis.set(xlabel=labels[sweep_id], ylim=(0, 1.15), xlim=xlim)
        axis.set_xticks(ticks)
        axis.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axis.set_box_aspect(1.0 / GOLDEN_RATIO)
        axis.annotate(
            f"({chr(97 + panel_index)})",
            xy=(1.0, 0.0),
            xycoords="axes fraction",
            xytext=(-4.0, 4.0),
            textcoords="offset points",
            ha="right",
            va="bottom",
            clip_on=True,
            fontproperties=CMR_FONT,
        )
    axes[0, 0].set_ylabel(r"$\eta$")
    axes[1, 0].set_ylabel(r"$\eta$")
    axes[0, 1].tick_params(labelleft=False)
    axes[1, 1].tick_params(labelleft=False)
    figure.savefig(output_stem.with_suffix(".pdf"))
    figure.savefig(output_stem.with_suffix(".png"), dpi=300)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-reference", action="store_true",
                        help="Repeat the 84 analytic-reference BPM samples instead of using the verified cache.")
    parser.add_argument("--plot-only", action="store_true",
                        help="Update images using verified saved data without rewriting CSV or scientific metadata.")
    args = parser.parse_args()
    if args.plot_only and args.recompute_reference:
        parser.error("--plot-only cannot be combined with --recompute-reference")
    rows = source_rows()
    omega_protocol, omega_area = analytic_protocol("omega")
    delta_protocol, delta_area = analytic_protocol("detuning")
    reference = (run_reference(rows, {OMEGA_ID: omega_protocol, DELTA_ID: delta_protocol})
                 if args.recompute_reference else cached_reference(rows))
    combined = selected_rows(rows, reference)
    if args.plot_only:
        plot(combined)
        print("Updated Fig. 4 images only; saved scan samples and metadata were preserved.", flush=True)
        return
    output_csv = OUTPUT_DIR / f"{STEM}.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        columns = (
            "sweep_id", "protocol_id", "parameter_value", "target_mode_efficiency",
            "raw_target_mode_efficiency", "final_field_norm",
        )
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(combined)
    plot(combined)
    manifest = {
        "source_paper": "Tseng et al., Optics Express 22, 18849 (2014), DOI 10.1364/OE.22.018849",
        "analytic_designs": {
            OMEGA_ID: {"condition": "q_Omega=0 finite Fig. 2(a) branch", "area_over_pi": omega_area / np.pi},
            DELTA_ID: {"condition": "q_Delta=0 ansatz, printed alpha=-0.206", "area_over_pi": delta_area / np.pi},
        },
        "source_fidelity": {
            OMEGA_ID: bpm.exact_two_level_target(omega_protocol),
            DELTA_ID: bpm.exact_two_level_target(delta_protocol),
        },
        "mapping": "tau=z/L, kappa=Omega_tau/(2L), delta=Delta_tau/(2L), L=2 mm",
        "observable": "input-normalized target fundamental-mode efficiency",
        "grid": {"window_um": 40.0, "dx_nm": 12.5, "points_per_interval": 8, "requested_dz_um": 1.0},
        "panel_protocols": PANEL_IDS,
        "saved_learned_bpm_csv": str(SOURCE_CSV.resolve()),
        "reference_rows_sha256": reference_digest(reference),
        "source_sha256": {
            "saved_learned_bpm_csv": digest(SOURCE_CSV),
            "bpm_backend": digest(ROOT / "splitting_2waveguides_python.py"),
            "analytic_module": digest(PAPER_DIR / "scripts" / "reproduce_tseng2014.py"),
        },
        "limits": "Repropagation on the present parameterized 2 mm scalar BPM platform; not a reproduction of the 2014 polymer device.",
    }
    (OUTPUT_DIR / f"{STEM}_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("Wrote", OUTPUT_DIR / f"{STEM}.pdf", flush=True)


if __name__ == "__main__":
    main()
