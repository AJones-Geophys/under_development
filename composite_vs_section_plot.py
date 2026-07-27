#!/usr/bin/env python3
"""
Create a composite A4 landscape figure showing:
- Topography along survey line
- Dam-toe projection line
- Filled material zones
- Embedded 1D Vs profiles positioned by chainage/elevation
- Dam-toe-referenced Vs30 values for each profile

Inputs
------
1. starting_depth_L1_dam_toe_detailed.csv
   Required columns:
     ID, Filename, Chainage, SurfaceElevation, DamToeElevation

2. SL1_topography.csv
   Two columns with no header:
     chainage, elevation

3. Dam_tam_projection.csv
   Two columns with no header:
     chainage, elevation

4. Directory containing STEP3 *.sac.txt files

Outputs
-------
- composite_vs_section.png
- composite_vs_section.pdf

Notes
-----
- Only files listed in the summary CSV are plotted.
- Extra *.sac.txt files in the working directory are reported and skipped.
- If a listed file is missing, it is reported and skipped.
- Vs30 is computed over a 30 m interval beginning at DamToeElevation,
  using the same trimming/slicing/basal-extension logic as
  Vs30_with_varying_depth_v2.py.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator


PLOT_X_MIN = 10.0
PLOT_X_MAX = 90.0
PLOT_Y_MIN = 180.0
PLOT_Y_MAX = 265.0
PROFILE_WIDTH_M = 3.0
VS_MIN_MS = 0.0
VS_MAX_MS = 3000.0
VS30_WINDOW_M = 30.0
PROFILE_EXTRA_BELOW_VS30_M = 5.0
A4_LANDSCAPE_IN = (11.69, 8.27)
EPS = 1e-12

TOPO_FILL_COLOR = "white"
BETWEEN_FILL_COLOR = "#FFF4B3"   # yellow = Dam
BELOW_DAM_FILL_COLOR = "#F6D3A3" # orange = local geology
DAM_BAND_COLOR = "#BDBDBD"       # grey


# -----------------------------------------------------------------------------
# Parsing helpers from Vs30_with_varying_depth_v2.py logic
# -----------------------------------------------------------------------------
def parse_sac_txt(filepath: Path) -> List[Tuple[float, float]]:
    """Extract (thickness_km, vs_km_s) from STEP3 .sac.txt model output."""
    with filepath.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    data: List[Tuple[float, float]] = []
    for line in lines:
        match = re.match(r"\s*(\d+\.\d+)\s+\d+\.\d+\s+(\d+\.\d+)", line)
        if match:
            d_km = float(match.group(1))
            vs_km_s = float(match.group(2))
            data.append((d_km, vs_km_s))
    return data


def calculate_vs30_from_start_depth_km(
    layers: List[Tuple[float, float]],
    start_depth_km: float,
    filename: Optional[str] = None,
) -> Tuple[Optional[float], str]:
    """
    Compute time-averaged shear-wave velocity over a 30 m window starting at
    start_depth_km, matching Vs30_with_varying_depth_v2.py logic.

    Returns (vs30_m_s or None, comment).
    """
    target_window_km = VS30_WINDOW_M / 1000.0
    total_time = 0.0
    accumulated_depth = 0.0
    current_depth = 0.0
    last_vs = None
    used_any_layer = False
    target_abs_depth = start_depth_km + target_window_km

    for d_km, vs_km_s in layers:
        if current_depth + d_km <= start_depth_km + EPS:
            current_depth += d_km
            continue

        if current_depth < start_depth_km - EPS:
            d_km = d_km - (start_depth_km - current_depth)
            current_depth = start_depth_km

        if d_km <= EPS:
            continue

        if accumulated_depth + d_km > target_window_km:
            d_km = target_window_km - accumulated_depth

        if vs_km_s <= 0:
            loc = current_depth * 1000.0
            return None, (
                f"{filename}: Invalid Vs (<=0) encountered at ~{loc:.1f} m "
                f"(Vs={vs_km_s} km/s)."
            )

        total_time += d_km / vs_km_s
        accumulated_depth += d_km
        current_depth += d_km
        last_vs = vs_km_s
        used_any_layer = True

        if accumulated_depth >= target_window_km - EPS:
            break

    if not used_any_layer:
        return None, (
            f"{filename}: Start depth {start_depth_km*1000:.1f} m is below available model depth."
        )

    if accumulated_depth < target_window_km - EPS:
        if last_vs is None or last_vs <= 0:
            return None, (
                f"{filename}: Model too shallow to reach 30 m and no valid basal Vs available."
            )

        remaining = target_window_km - accumulated_depth
        extend_from = current_depth
        extend_to = target_abs_depth
        total_time += remaining / last_vs
        comment = (
            f"{filename}: Model ended at {extend_from*1000:.1f} m; "
            f"extended lowest layer to {extend_to*1000:.1f} m "
            f"using Vs = {last_vs*1000:.1f} m/s."
        )
        vs30 = target_window_km / total_time * 1000.0
        return vs30, comment

    vs30 = target_window_km / total_time * 1000.0
    return vs30, ""


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
def load_xy_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, header=None, names=["Chainage", "Elevation"])
    df["Chainage"] = pd.to_numeric(df["Chainage"], errors="coerce")
    df["Elevation"] = pd.to_numeric(df["Elevation"], errors="coerce")
    df = df.dropna().sort_values("Chainage").reset_index(drop=True)
    return df


def load_summary_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = ["ID", "Filename", "Chainage", "SurfaceElevation", "DamToeElevation"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Summary CSV missing required columns: {missing}")

    for col in ["ID", "Chainage", "SurfaceElevation", "DamToeElevation"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Filename"] = df["Filename"].astype(str).str.strip()
    df = df.dropna(subset=["ID", "Filename", "Chainage", "SurfaceElevation", "DamToeElevation"])
    df = df.sort_values("Chainage").reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Plotting helpers
# -----------------------------------------------------------------------------
def velocity_to_chainage_x(vs_m_s: np.ndarray, x_center: float, width_m: float) -> np.ndarray:
    return x_center - width_m / 2.0 + (vs_m_s - VS_MIN_MS) / (VS_MAX_MS - VS_MIN_MS) * width_m


def build_step_xy_from_layers(
    layers: List[Tuple[float, float]],
    surface_elev_m: float,
    bottom_elev_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return step-plot arrays in data coordinates: x=Vs(m/s), y=Elevation(m)."""
    xs: List[float] = []
    ys: List[float] = []

    current_depth_m = 0.0

    for thickness_km, vs_km_s in layers:
        thickness_m = thickness_km * 1000.0
        vs_m_s = vs_km_s * 1000.0

        top_elev = surface_elev_m - current_depth_m
        bottom_elev = surface_elev_m - (current_depth_m + thickness_m)

        if top_elev < bottom_elev_m:
            break

        clipped_bottom = max(bottom_elev, bottom_elev_m)

        xs.extend([vs_m_s, vs_m_s])
        ys.extend([top_elev, clipped_bottom])

        current_depth_m += thickness_m

        if clipped_bottom <= bottom_elev_m + EPS:
            break

    if len(xs) == 0:
        return np.array([]), np.array([])

    return np.asarray(xs), np.asarray(ys)


def draw_profile_frame_and_ticks(ax, x_center: float, width_m: float, y_top: float, y_bottom: float) -> None:
    tick_values = [0, 1000, 2000, 3000]
    tick_labels = ["0", "1", "2", "3"]
    bottom_tick_len = 0.9
    frame_lw = 1.3

    x_left = x_center - width_m / 2.0
    x_right = x_center + width_m / 2.0

    # Full frame, thicker
    ax.plot([x_left, x_right], [y_top, y_top], color="black", lw=frame_lw, zorder=5)
    ax.plot([x_left, x_right], [y_bottom, y_bottom], color="black", lw=frame_lw, zorder=5)
    ax.plot([x_left, x_left], [y_bottom, y_top], color="black", lw=frame_lw, zorder=5)
    ax.plot([x_right, x_right], [y_bottom, y_top], color="black", lw=frame_lw, zorder=5)

    # Thin internal grid lines at 1 and 2 km/s
    for v in [1000, 2000]:
        xg = velocity_to_chainage_x(np.array([v]), x_center, width_m)[0]
        ax.plot([xg, xg], [y_bottom, y_top], color="0.75", lw=0.5, zorder=3)

    # Bottom ticks/labels only. No outside ticks on top axis.
    for v, lab in zip(tick_values, tick_labels):
        x = velocity_to_chainage_x(np.array([v]), x_center, width_m)[0]
        ax.plot([x, x], [y_bottom, y_bottom - bottom_tick_len], color="black", lw=0.8, zorder=5)
        ax.text(x, y_bottom - 1.3, lab, ha="center", va="top", fontsize=5.8)


# -----------------------------------------------------------------------------
# Main figure
# -----------------------------------------------------------------------------
def create_composite_figure(
    sac_dir: Path,
    summary_csv: Path,
    topography_csv: Path,
    dam_projection_csv: Path,
    output_base: Path,
) -> None:
    topo = load_xy_csv(topography_csv)
    dam = load_xy_csv(dam_projection_csv)
    summary = load_summary_csv(summary_csv)

    listed_files = set(summary["Filename"].tolist())
    found_files = {p.name for p in sac_dir.glob("*.sac.txt")}

    extra_files = sorted(found_files - listed_files)
    missing_files = sorted(listed_files - found_files)

    if extra_files:
        print("Additional .sac.txt files found in directory but not listed in summary CSV; skipping:")
        for name in extra_files:
            print(f"  - {name}")

    if missing_files:
        print("Files listed in summary CSV but missing from directory; skipping:")
        for name in missing_files:
            print(f"  - {name}")

    fig, ax = plt.subplots(figsize=A4_LANDSCAPE_IN)

    dam_on_topo = np.interp(
        topo["Chainage"].to_numpy(),
        dam["Chainage"].to_numpy(),
        dam["Elevation"].to_numpy(),
    )

    ax.fill_between(topo["Chainage"], topo["Elevation"], PLOT_Y_MAX, color=TOPO_FILL_COLOR, zorder=0)
    ax.fill_between(topo["Chainage"], dam_on_topo, topo["Elevation"], color=BETWEEN_FILL_COLOR, zorder=0)
    ax.fill_between(topo["Chainage"], PLOT_Y_MIN, dam_on_topo, color=BELOW_DAM_FILL_COLOR, zorder=0)

    topography_line, = ax.plot(topo["Chainage"], topo["Elevation"], color="black", lw=1.5, zorder=2, label="Topography")
    dam_line, = ax.plot(dam["Chainage"], dam["Elevation"], color="black", lw=1.2, ls="--", zorder=2, label="Base of dam")

    plotted_vs30_rows = []

    for _, row in summary.iterrows():
        filename = row["Filename"]
        filepath = sac_dir / filename
        if not filepath.is_file():
            continue

        chainage = float(row["Chainage"])
        surface_elev = float(row["SurfaceElevation"])
        dam_toe_elev = float(row["DamToeElevation"])
        survey_id = int(row["ID"])

        layers = parse_sac_txt(filepath)
        if not layers:
            print(f"WARNING: No valid layer rows parsed from {filename}; skipping.")
            continue

        start_depth_m = surface_elev - dam_toe_elev
        start_depth_km = start_depth_m / 1000.0
        vs30, comment = calculate_vs30_from_start_depth_km(layers, start_depth_km, filename=filename)
        if comment:
            print("NOTE:", comment)

        band_top = dam_toe_elev
        band_bottom = dam_toe_elev - VS30_WINDOW_M
        profile_bottom_elev = band_bottom - PROFILE_EXTRA_BELOW_VS30_M
        profile_bottom_elev = max(profile_bottom_elev, PLOT_Y_MIN)

        x_left = chainage - PROFILE_WIDTH_M / 2.0
        x_right = chainage + PROFILE_WIDTH_M / 2.0
        ax.fill_between(
            [x_left, x_right],
            [band_bottom, band_bottom],
            [band_top, band_top],
            color=DAM_BAND_COLOR,
            alpha=0.45,
            zorder=1,
        )

        vs_vals, elev_vals = build_step_xy_from_layers(layers, surface_elev, profile_bottom_elev)
        if vs_vals.size:
            plot_x = velocity_to_chainage_x(vs_vals, chainage, PROFILE_WIDTH_M)
            ax.plot(plot_x, elev_vals, color="red", lw=1.0, zorder=4)

        draw_profile_frame_and_ticks(ax, chainage, PROFILE_WIDTH_M, surface_elev, profile_bottom_elev)

        ax.plot(chainage, surface_elev, marker="o", markersize=3.8, color="black", zorder=6)
        ax.text(
            chainage,
            surface_elev + 2.0,
            f"{survey_id}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            zorder=6,
        )

        vs30_label = "N/A" if vs30 is None else f"{int(round(vs30))}"
        ax.text(chainage, profile_bottom_elev - 3.0, vs30_label, ha="center", va="top", fontsize=6.2, zorder=6)

        plotted_vs30_rows.append([
            survey_id,
            filename,
            chainage,
            surface_elev,
            dam_toe_elev,
            "" if vs30 is None else round(vs30, 2),
            comment,
        ])

    ax.set_xlim(PLOT_X_MIN, PLOT_X_MAX)
    ax.set_ylim(PLOT_Y_MIN, PLOT_Y_MAX)
    ax.set_ylabel("Elevation (m)")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Chainage (m)")
    ax.set_xticks(np.arange(10, 95, 5))
    ax.tick_params(axis="x", which="both", direction="out", top=True, bottom=False)
    ax.tick_params(axis="y", which="both", direction="out")
    ax.yaxis.set_major_locator(MultipleLocator(10))

    ax.text(PLOT_X_MAX - 0.3, PLOT_Y_MIN + 1.0, "Profile x-scale: Vs (km/s)", ha="right", va="bottom", fontsize=8)

    legend_handles = [
        Line2D([], [], color="black", lw=1.5, label="Topography"),
        Line2D([], [], color="black", lw=1.2, linestyle="--", label="Base of dam"),
        Patch(facecolor=BETWEEN_FILL_COLOR, edgecolor="none", label="Dam"),
        Patch(facecolor=BELOW_DAM_FILL_COLOR, edgecolor="none", label="Local geology"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=4,
        frameon=False,
        fontsize=9,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.16)

    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")

    summary_out = output_base.with_name(output_base.name + "_vs30_summary.csv")
    with summary_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ID",
            "Filename",
            "Chainage",
            "SurfaceElevation",
            "DamToeElevation",
            "Vs30_m_s",
            "Comment",
        ])
        writer.writerows(plotted_vs30_rows)
    print(f"Saved Vs30 summary CSV: {summary_out}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create composite Chainage-Elevation figure with embedded 1D Vs profiles."
    )
    parser.add_argument(
        "--sac-dir",
        default=".",
        help="Directory containing STEP3 .sac.txt files (default: current directory)",
    )
    parser.add_argument(
        "--summary-csv",
        default="starting_depth_L1_dam_toe_detailed.csv",
        help="Path to starting depth / dam toe summary CSV",
    )
    parser.add_argument(
        "--topography-csv",
        default="SL1_topography.csv",
        help="Path to topography CSV",
    )
    parser.add_argument(
        "--dam-projection-csv",
        default="Dam_tam_projection.csv",
        help="Path to dam toe projection CSV",
    )
    parser.add_argument(
        "--output-base",
        default="composite_vs_section",
        help="Output basename without extension",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_composite_figure(
        sac_dir=Path(args.sac_dir),
        summary_csv=Path(args.summary_csv),
        topography_csv=Path(args.topography_csv),
        dam_projection_csv=Path(args.dam_projection_csv),
        output_base=Path(args.output_base),
    )


if __name__ == "__main__":
    main()
