from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PUBFIG_DIR = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(PUBFIG_DIR))
import pubfig as pf

OUT_DIR = Path(__file__).resolve().parent
DATA = Path(__file__).resolve().parents[1] / "inputs" / "current_geometries"
L0_MM = 2.0
W0_UM = 2.0
D_COLOR = "#0072B2"  # Fig. 4 second-derivative blue
WIDTH_COLOR = "#C49A00"  # Fig. 4 birobust yellow

DESIGNS = [
    {
        "name": "CurvatureSpacing",
        "title": "Second-derivative PINN (spacing)",
        "path": DATA / "CurvatureSpacing.npz",
        "color": "#0072B2",
    },
    {
        "name": "CurvatureContrast",
        "title": "Second-derivative PINN (index contrast)",
        "path": DATA / "CurvatureContrast.npz",
        "color": "#0072B2",
    },
    {
        "name": "BirobustZero",
        "title": "Birobust PINN",
        "path": DATA / "BirobustZero.npz",
        "color": "#C49A00",
    },
    {
        "name": "CurvatureWavelength",
        "title": "Second-derivative PINN (wavelength)",
        "path": DATA / "CurvatureWavelength.npz",
        "color": "#0072B2",
    },
    {
        "name": "CurvatureLength",
        "title": "Second-derivative PINN (device length)",
        "path": DATA / "CurvatureLength.npz",
        "color": "#0072B2",
    },
    {
        "name": "BirobustAreaMatched",
        "title": "Area-matched birobust PINN",
        "path": DATA / "BirobustAreaMatched.npz",
        "color": "#C49A00",
    },
]

# Panel order aligned with Fig. 3: spacing, index contrast, wavelength, length,
# birobust, then area-matched birobust.
DESIGN_ORDER = [
    "CurvatureSpacing",
    "CurvatureContrast",
    "CurvatureWavelength",
    "CurvatureLength",
    "BirobustZero",
    "BirobustAreaMatched",
]
DESIGNS = sorted(DESIGNS, key=lambda spec: DESIGN_ORDER.index(spec["name"]))

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_design(spec: dict) -> dict:
    path = spec["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as archive:
        required = {"xi", "gap", "half_width"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        xi = np.asarray(archive["xi"], dtype=float)
        gap = np.asarray(archive["gap"], dtype=float)
        half_width = np.asarray(archive["half_width"], dtype=float)
    if not (xi.ndim == gap.ndim == half_width.ndim == 1):
        raise ValueError(f"Expected 1-D geometry arrays in {path}")
    if not (xi.size == gap.size == half_width.size):
        raise ValueError(f"Geometry array lengths differ in {path}")
    if np.any(~np.isfinite(xi)) or np.any(~np.isfinite(gap)) or np.any(~np.isfinite(half_width)):
        raise ValueError(f"Non-finite geometry values in {path}")
    if np.any(np.diff(xi) <= 0) or not np.isclose(xi[0], 0) or not np.isclose(xi[-1], 1):
        raise ValueError(f"Unexpected normalized coordinate in {path}")

    z_mm = xi * L0_MM
    D_um = gap * 1e6
    wL_um = W0_UM + half_width * 1e6
    wR_um = W0_UM - half_width * 1e6
    if np.any(wL_um <= 0) or np.any(wR_um <= 0):
        raise ValueError(f"Non-positive reconstructed waveguide width in {path}")
    return {
        **spec,
        "xi": xi,
        "z_mm": z_mm,
        "D_um": D_um,
        "wL_um": wL_um,
        "wR_um": wR_um,
        "sha256": sha256(path),
    }


def main() -> None:
    designs = [load_design(spec) for spec in DESIGNS]
    xi0 = designs[0]["xi"]
    for design in designs[1:]:
        if design["xi"].shape != xi0.shape or not np.allclose(design["xi"], xi0, rtol=0, atol=1e-13):
            raise ValueError(f"Normalized grids differ for {design['name']}")

    pf.setup("default")
    plt.rcParams.update({
        "font.family": "cmr10",
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = pf.figure(
        "double", height=105, nrows=2, ncols=3, sharex=True, sharey=True,
        constrained_layout=False,
    )
    fig.set_layout_engine(None)
    figure_width_mm = 170.0
    figure_height_mm = 105.0
    fig.set_size_inches(figure_width_mm / 25.4, figure_height_mm / 25.4, forward=True)
    flat_axes = np.asarray(axes, dtype=object).ravel()
    letters = "abcdef"
    panel_width_mm = 41.36
    panel_height_mm = 38.28
    panel_gap_x_mm = 5.70
    panel_gap_y_mm = 9.24
    panel_left_mm = 16.0
    panel_bottom_mm = 14.0
    panel_width = panel_width_mm / figure_width_mm
    panel_height = panel_height_mm / figure_height_mm
    panel_gap_x = panel_gap_x_mm / figure_width_mm
    panel_bottom = panel_bottom_mm / figure_height_mm
    panel_top = (panel_bottom_mm + panel_height_mm + panel_gap_y_mm) / figure_height_mm
    panel_left = panel_left_mm / figure_width_mm
    panel_positions = [
        (panel_left + 0 * (panel_width + panel_gap_x), panel_top, panel_width, panel_height),
        (panel_left + 1 * (panel_width + panel_gap_x), panel_top, panel_width, panel_height),
        (panel_left + 2 * (panel_width + panel_gap_x), panel_top, panel_width, panel_height),
        (panel_left + 0 * (panel_width + panel_gap_x), panel_bottom, panel_width, panel_height),
        (panel_left + 1 * (panel_width + panel_gap_x), panel_bottom, panel_width, panel_height),
        (panel_left + 2 * (panel_width + panel_gap_x), panel_bottom, panel_width, panel_height),
    ]

    for panel_index, (letter, ax, design, position) in enumerate(
        zip(letters, flat_axes, designs, panel_positions, strict=True)
    ):
        ax.set_position(position)
        z = design["z_mm"]
        ax2 = ax.twinx()
        ax2.set_position(position)
        ax.plot(z, design["D_um"], color=D_COLOR, linestyle="-", linewidth=1.875, zorder=3)
        ax2.plot(z, design["wL_um"], color=WIDTH_COLOR, linestyle="--", linewidth=1.575, zorder=3)
        ax2.plot(z, design["wR_um"], color=WIDTH_COLOR, linestyle=":", linewidth=1.575, zorder=3)

        ax.set_xlim(0, L0_MM)
        ax.set_ylim(0, 30)
        ax2.set_ylim(0, 3)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 10, 20, 30])
        ax2.set_yticks([0, 1, 2, 3])
        ax.text(0.025, 0.965, f"({letter})", transform=ax.transAxes,
                ha="left", va="top", fontsize=12, fontfamily="cmb10", zorder=10)
        ax.tick_params(direction="out", length=2.5, width=0.65, labelsize=11)
        ax.tick_params(axis="y", left=True, right=False, labelright=False,
                       pad=3.5, colors=D_COLOR)
        show_width_axis = panel_index % 3 == 2
        ax2.tick_params(direction="out", length=2.5, width=0.65, labelsize=11,
                        axis="y", left=False, right=show_width_axis,
                        labelleft=False, labelright=show_width_axis, pad=6,
                        colors=WIDTH_COLOR)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#555555")
            spine.set_linewidth(0.7)
        ax.spines["left"].set_color(D_COLOR)
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["bottom"].set_visible(False)
        ax2.spines["right"].set_visible(show_width_axis)
        ax2.spines["right"].set_color(WIDTH_COLOR)
        ax2.spines["right"].set_linewidth(0.7)

    bottom_row_y = 6.3 / figure_height_mm
    fig.supylabel(r"$D$ ($\mu$m)", x=0.028, y=0.54, rotation=90,
                  fontsize=12, color=D_COLOR)
    fig.text(0.95, 0.54, r"$w_L,w_R$ ($\mu$m)", rotation=90,
             ha="center", va="center", fontsize=12, color=WIDTH_COLOR)
    fig.supxlabel(r"$z$ (mm)", x=0.5, y=bottom_row_y,
                  ha="center", va="center", fontsize=12)
    issues = pf.check(fig)
    print("pubfig.check:", issues)
    paths = pf.save(fig, "fig2_six_device_geometries",
                    formats=("pdf", "svg", "png"), dpi=600, outdir=OUT_DIR)
    for fmt, path in paths.items():
        print(f"{fmt}: {path}")

    summary = {
        "figure": "Six optimized device geometries: four second-derivative and two birobust designs",
        "coordinate": "z_mm = xi * 2.0 mm",
        "geometry_conversion": {
            "D_um": "gap[m] * 1e6",
            "wL_um": "2.0 + half_width[m] * 1e6",
            "wR_um": "2.0 - half_width[m] * 1e6",
        },
        "axis_limits": {"D_um": [0, 30], "width_um": [0, 3], "z_mm": [0, 2]},
        "axis_ticks": {"D_um": [0, 10, 20, 30], "width_um": [0, 1, 2, 3]},
        "canvas_mm": [figure_width_mm, figure_height_mm],
        "layout": {
            "legend_and_x_label_same_row": True,
            "legend_left_of_x_label": True,
            "legend_center_x": 0.23,
            "x_label": r"$z$ (mm)",
            "x_label_center_x": 0.5,
            "left_y_label": r"$D$ ($\mu$m)",
            "right_y_label": r"$w_L,w_R$ ($\mu$m)",
            "right_y_label_rotation_deg": 90,
            "left_y_label_x": 0.028,
            "right_y_label_x": 0.95,
            "panel_size_mm": [panel_width_mm, panel_height_mm],
            "panel_gap_mm": [panel_gap_x_mm, panel_gap_y_mm],
            "top_and_bottom_crop_mm": [4.5, 4.5],
        },
        "style": {
            "D_color": D_COLOR,
            "width_color": WIDTH_COLOR,
            "background_gridlines": False,
            "line_width_pt": {"D": 1.875, "wL": 1.575, "wR": 1.575},
            "font_size_pt": {"axis_labels": 12, "ticks": 11, "panel_tags": 12, "legend": 11},
            "spine_width_pt": 0.7,
            "right_axis_panels": ["c", "f"],
        },
        "designs": [
            {
                "name": d["name"],
                "title": d["title"],
                "source": str(d["path"]),
                "source_sha256": d["sha256"],
                "samples": int(d["xi"].size),
                "D_um_range": [float(np.min(d["D_um"])), float(np.max(d["D_um"]))],
                "wL_um_range": [float(np.min(d["wL_um"])), float(np.max(d["wL_um"]))],
                "wR_um_range": [float(np.min(d["wR_um"])), float(np.max(d["wR_um"]))],
            }
            for d in designs
        ],
        "pubfig_check": [str(issue) for issue in issues],
    }
    (OUT_DIR / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
