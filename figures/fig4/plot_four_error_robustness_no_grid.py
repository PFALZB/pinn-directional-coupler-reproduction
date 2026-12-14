"""Plot the four full-BPM robustness sweeps from the archived CSV data."""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PUBFIG_DIR = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(PUBFIG_DIR))
import pubfig as pf


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
CURVES = OUT_DIR / "bpm_curves.csv"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PANELS = [
    {
        "axis": "spacing",
        "title": "Waveguide spacing error",
        "xlabel": r"$\delta D$ ($\mu$m)",
        "xlim": (-1.0, 1.0),
    },
    {
        "axis": "contrast",
        "title": "Refractive-index contrast error",
        "xlabel": r"$\delta n$ (%)",
        "xlim": (-80.0, 80.0),
    },
    {
        "axis": "wavelength",
        "title": "Wavelength error",
        "xlabel": r"$\Delta\lambda/\lambda_0$ (%)",
        "xlim": (-20.0, 20.0),
    },
    {
        "axis": "length",
        "title": "Device-length error",
        "xlabel": r"$\Delta L/L_0$ (%)",
        "xlim": (-80.0, 80.0),
    },
]

SERIES = {
    "reference": {"color": "#858585", "linestyle": "--"},
    "birobust": {"color": "#C49A00", "linestyle": "-"},
    "target": {"color": "#0072B2", "linestyle": "-"},
}


def load_plot_rows(panel: dict) -> dict[str, list[tuple[float, float]]]:
    groups = defaultdict(list)
    with CURVES.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["axis"] == panel["axis"]:
                x, y = float(row["display_offset"]), float(row["efficiency"])
                if not np.isfinite(x) or not 0 <= y <= 1.000001:
                    raise ValueError(f"Invalid BPM record: {row}")
                groups[row["design"]].append((x, y))
    for role in SERIES:
        groups[role].sort()
        samples = groups[role]
        offsets = [round(x, 10) for x, _ in samples]
        if len(samples) < 3 or len(set(offsets)) != len(offsets) or 0.0 not in offsets:
            raise ValueError(f"Invalid scan grid for {panel['axis']}/{role}")
    if len({tuple(x for x, _ in rows) for rows in groups.values()}) != 1:
        raise ValueError(f"Mismatched comparison grids for {panel['axis']}")
    return groups


def add_panel_tag(ax, letter: str) -> None:
    fig = ax.figure
    # Search near the upper-left, below the 99% threshold, and test the tag's
    # rendered bounding box against the plotted curves and guide lines.
    for x in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18):
        for y in (0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78):
            tag = ax.text(x, y, f"({letter})", transform=ax.transAxes,
                          ha="left", va="top", fontsize=12, fontfamily="cmb10",
                          zorder=10)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            box = tag.get_window_extent(renderer).expanded(1.04, 1.12)
            threshold_y = ax.transData.transform((0.0, 99.0))[1]
            if box.y1 >= threshold_y:
                tag.remove()
                continue
            lines = list(ax.lines) + list(ax.get_xgridlines()) + list(ax.get_ygridlines())
            overlaps = False
            for line in lines:
                if not line.get_visible():
                    continue
                path = line.get_transform().transform_path(line.get_path())
                if path.intersects_bbox(box, filled=False):
                    overlaps = True
                    break
            if not overlaps:
                print(f"panel ({letter}) tag axes position: x={x:.2f}, y={y:.2f}; clear of plotted lines")
                return
            tag.remove()
    raise RuntimeError(f"Could not place panel ({letter}) below the 99% line without line overlap")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pf.setup("default")
    plt.rcParams.update({
        "font.family": "cmr10",
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = pf.figure(
        "double", height=132, nrows=2, ncols=2, sharey=True, constrained_layout=False
    )
    fig.set_layout_engine(None)
    # Trim only the outer right margin while preserving the original physical
    # panel widths, inter-panel gap, and left margin.
    original_width = fig.get_figwidth()
    figure_height = fig.get_figheight()
    crop_right_in = 6.0 / 25.4
    new_width = original_width - crop_right_in
    original_gap_in = 0.055 * original_width
    panel_height = 0.32
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    panel_width_in = panel_height * phi * figure_height
    original_side_margin_in = (
        original_width - 2.0 * panel_width_in - original_gap_in
    ) / 2.0
    fig.set_size_inches(new_width, figure_height, forward=True)
    flat_axes = np.asarray(axes, dtype=object).ravel()
    panel_width = panel_width_in / new_width
    panel_gap = original_gap_in / new_width
    side_margin = original_side_margin_in / new_width
    panel_positions = [
        (side_margin, 0.55, panel_width, panel_height),
        (side_margin + panel_width + panel_gap, 0.55, panel_width, panel_height),
        (side_margin, 0.14, panel_width, panel_height),
        (side_margin + panel_width + panel_gap, 0.14, panel_width, panel_height),
    ]

    for letter, ax, panel, position in zip("abcd", flat_axes, PANELS, panel_positions):
        ax.set_position(position)
        groups = load_plot_rows(panel)
        for series_name in ("reference", "birobust", "target"):
            style = SERIES[series_name]
            values = groups[series_name]
            if len(values) < 3:
                raise ValueError(f"Too few BPM samples for {panel['axis']}/{series_name}")
            x = np.asarray([point[0] for point in values])
            y = 100.0 * np.asarray([point[1] for point in values])
            ax.plot(
                x,
                y,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=1.875 if series_name == "target" else 1.575,
                zorder=3 if series_name == "target" else 2,
            )

        ax.axhline(99, color="#777777", linestyle=(0, (4, 2)), linewidth=0.8, zorder=1)
        ax.axvline(0, color="#B0B0B0", linestyle=(0, (1, 2)), linewidth=0.65, zorder=0)
        ax.set_ylim(80, 100.6)
        ax.set_xlim(*panel["xlim"])
        ax.set_yticks([80, 85, 90, 95, 100])
        ax.set_xticks(np.linspace(panel["xlim"][0], panel["xlim"][1], 5))
        ax.set_xlabel(panel["xlabel"], fontsize=12)
        ax.set_box_aspect(1.0 / phi)
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.tick_params(direction="out", length=2.5, width=0.65, labelsize=11)
        ax.tick_params(axis="y", pad=6)
        add_panel_tag(ax, letter)

    fig.supylabel(r"$\eta$ (%)", x=0.06, fontsize=12)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ylabel_box = fig._supylabel.get_window_extent(renderer)
    first_y_tick_boxes = [
        text.get_window_extent(renderer)
        for text in flat_axes[0].yaxis.get_ticklabels()
        if text.get_visible() and text.get_text()
    ]
    ylabel_tick_gap_mm = (
        min(box.x0 for box in first_y_tick_boxes) - ylabel_box.x1
    ) * 25.4 / fig.dpi
    print(f"eta label to y-tick-label gap={ylabel_tick_gap_mm:.2f} mm")
    for letter, axis in zip("abcd", flat_axes, strict=True):
        box = axis.get_window_extent()
        ratio = box.width / box.height
        print(f"panel ({letter}) frame width/height={ratio:.6f}")
        if abs(ratio - phi) > 1e-3:
            raise RuntimeError(f"Panel ({letter}) aspect mismatch: {ratio} != {phi}")
    issues = pf.check(fig)
    print("pubfig.check:", issues)
    paths = pf.save(
        fig,
        "figure4_bpm_robustness_preview",
        formats=("pdf", "svg", "png"),
        dpi=600,
        outdir=Path(os.environ.get("FOUR_ERROR_OUTPUT_DIR", str(OUT_DIR))),
    )
    for fmt, path in paths.items():
        print(f"{fmt}: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
