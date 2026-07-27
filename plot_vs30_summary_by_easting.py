import os
import csv
import statistics
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from collections import defaultdict

# =============================================================================
# PURPOSE
# =============================================================================
# Reads Vs30 summary CSV with columns:
#   FileName, chainage, starting depth (m), vs30 (m/s), Easting, Northing,
#   SurfaceElevation, DamToeElevation, Depth, Line
#
# Outputs:
#   1) Vs30_histogram.png
#   2) Vs30_vs_Easting_by_Line.png
#
# Scatter:
#   - X-axis: Easting
#   - Y-axis: Vs30 (m/s)
#   - Points colored by Line (e.g., L1/L2/L3)
#   - Legend includes line categories + n/mean/median/68% band
# =============================================================================


def read_vs30_summary(csv_path):
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            def g(*keys):
                for k in keys:
                    if k in r and r[k] is not None:
                        return str(r[k]).strip()
                return ""

            fname = g("FileName", "Filename", "fileName", "filename")
            chainage = g("chainage", "Chainage")
            start_depth = g("starting depth (m)", "Depth")
            vs30 = g("vs30 (m/s)", "Vs30", "vs30")
            easting = g("Easting", "easting", "X", "x")
            northing = g("Northing", "northing", "Y", "y")
            line = g("Line", "line")

            rows.append({
                "FileName": fname,
                "chainage": chainage,
                "starting_depth_m": start_depth,
                "vs30": vs30,
                "Easting": easting,
                "Northing": northing,
                "Line": line
            })
    return rows


def to_float(val):
    try:
        return float(val)
    except Exception:
        return None


def plot_histogram(vs30_values, outpath_png, heading_text):
    min_vs30 = round(min(vs30_values))
    max_vs30 = round(max(vs30_values))
    mean_vs30 = round(statistics.mean(vs30_values))
    med_vs30 = round(statistics.median(vs30_values))
    std_vs30 = statistics.stdev(vs30_values) if len(vs30_values) > 1 else 0.0
    lo = round(mean_vs30 - std_vs30)
    hi = round(mean_vs30 + std_vs30)
    n_points = len(vs30_values)

    fig = plt.figure(figsize=(6, 4))
    ax1 = fig.add_axes([0, 0, 0.8, 0.5])
    ax1.hist(vs30_values, bins=10, alpha=0.5, histtype='stepfilled',
             color='steelblue', edgecolor='black')

    statsstr = '\n'.join((
        r'Min={:.0f}'.format(min_vs30),
        r'Max={:.0f}'.format(max_vs30),
        r'68% [{:.0f}, {:.0f}]'.format(lo, hi)
    ))
    bbox_props = dict(boxstyle='round', facecolor='wheat',
                      edgecolor='black', linewidth=0.5, alpha=0.5)
    ax1.text(0.78, 0.97, statsstr, transform=ax1.transAxes, fontsize=8,
             verticalalignment='top', bbox=bbox_props)

    _, max_ylim = ax1.get_ylim()
    ax1.axvline(mean_vs30, color='k', linestyle='dashed', linewidth=1)
    ax1.text(mean_vs30 * 1.01, max_ylim * 0.9, f"Mean={mean_vs30:.0f}", fontsize=8)

    ax1.axvline(med_vs30, color='r', linestyle='dashed', linewidth=1)
    ax1.text(med_vs30 * 1.01, max_ylim * 0.8, f"Median={med_vs30:.0f}",
             c='red', fontsize=8)

    ax1.text(0.02, 0.98, f'n={n_points}', transform=ax1.transAxes, fontsize=8,
             verticalalignment='top')

    ax1.set_xlabel('Vs30 (m/s)')
    ax1.set_ylabel('Frequency')
    ax1.set_title(heading_text)

    plt.savefig(outpath_png, bbox_inches='tight', dpi=300)
    plt.close()


def plot_vs30_vs_easting_by_line(eastings, vs30_vals, lines, outpath_png, heading_text):
    # Global stats
    mean_v = round(statistics.mean(vs30_vals))
    med_v = round(statistics.median(vs30_vals))
    std_v = statistics.stdev(vs30_vals) if len(vs30_vals) > 1 else 0.0
    lo = round(mean_v - std_v)
    hi = round(mean_v + std_v)
    n = len(vs30_vals)

    # Group data by line
    grouped = defaultdict(lambda: {"x": [], "y": []})
    for x, y, ln in zip(eastings, vs30_vals, lines):
        grouped[ln]["x"].append(x)
        grouped[ln]["y"].append(y)

    # Stable colors for common lines
    default_line_colors = {
        "L1": "tab:blue",
        "L2": "tab:orange",
        "L3": "tab:green"
    }
    fallback_cycle = ["tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"]

    plt.figure(figsize=(10, 5.5))
    ax = plt.gca()

    # 68% band and global lines
    ax.axhspan(lo, hi, color="lightgrey", alpha=0.5)
    ax.axhline(mean_v, color="black", linestyle="--", linewidth=1.5)
    ax.axhline(med_v, color="red", linestyle="--", linewidth=1.5)

    # Scatter by line
    line_handles = []
    fallback_i = 0
    for ln in sorted(grouped.keys()):
        color = default_line_colors.get(ln)
        if color is None:
            color = fallback_cycle[fallback_i % len(fallback_cycle)]
            fallback_i += 1

        xs = grouped[ln]["x"]
        ys = grouped[ln]["y"]
        ax.scatter(xs, ys, s=40, color=color, label=ln)

        line_handles.append(
            Line2D([], [], marker='o', linestyle='None', color=color, label=f"{ln} (n={len(xs)})")
        )

    # axes / title
    ax.set_xlabel("Easting (m)", fontsize=12)
    ax.set_ylabel("Vs30 (m/s)", fontsize=12)
    ax.set_title(heading_text, fontsize=14)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.7)

    # Auto-set x-axis limits from data range (with small padding)
    x_min = min(eastings)
    x_max = max(eastings)
    if x_max > x_min:
        pad = 0.05 * (x_max - x_min)  # 5% padding each side
    else:
        pad = 1.0  # fallback if all eastings identical
    ax.set_xlim(x_min - pad, x_max + pad)

    # Avoid offset/scientific formatting surprises
    ax.ticklabel_format(style='plain', axis='x', useOffset=False)

    # Legend: lines + summary entries
    summary_handles = [
        Line2D([], [], color='none', label=f"All data n={n}"),
        Line2D([], [], color='black', linestyle='--', linewidth=1.5, label=f"Mean={mean_v:.0f}"),
        Line2D([], [], color='red', linestyle='--', linewidth=1.5, label=f"Median={med_v:.0f}"),
        Patch(facecolor='lightgrey', edgecolor='none', alpha=0.5, label=f"68% [{lo:.0f}, {hi:.0f}]")
    ]
    ax.legend(handles=line_handles + summary_handles, loc="upper left", frameon=False)

    plt.tight_layout()
    plt.savefig(outpath_png, dpi=300, bbox_inches="tight")
    plt.close()


# =============================================================================
# MAIN
# =============================================================================
work_dir = input("Enter working directory (blank = current directory): ").strip() or "."
in_csv = input("Enter Vs30 summary CSV filename/path (blank = Vs30_Summary_L1-L3.csv): ").strip() or "Vs30_Summary_L1-L3.csv"
heading = input("Enter plot heading/title text (blank = Vs30 results by Easting): ").strip() or "Vs30 results by Easting"

print("\nWARNING: This action will overwrite existing output plot files in the directory.")
resp = input("Are you sure you want to continue (Y/N?) ").strip().lower()
if resp not in ("y", "yes"):
    print("Action cancelled. No files were written.")
    raise SystemExit(0)

csv_path = os.path.join(work_dir, in_csv)
rows = read_vs30_summary(csv_path)

eastings = []
vs30_vals = []
lines = []

for r in rows:
    x = to_float(r["Easting"])
    v = to_float(r["vs30"])
    ln = (r["Line"] or "Unknown").strip()

    if x is None or v is None:
        continue

    eastings.append(x)
    vs30_vals.append(v)
    lines.append(ln)

if not vs30_vals:
    raise RuntimeError("No valid Vs30 rows found (check vs30/easting columns).")

# Outputs
hist_png = os.path.join(work_dir, "Vs30_histogram.png")
scatter_png = os.path.join(work_dir, "Vs30_vs_Easting_by_Line.png")

plot_histogram(vs30_vals, hist_png, heading)
plot_vs30_vs_easting_by_line(eastings, vs30_vals, lines, scatter_png, heading)

print(f"Vs30 histogram written to: {hist_png}")
print(f"Vs30 vs Easting (by Line) written to: {scatter_png}")
