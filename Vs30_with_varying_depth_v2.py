import os
import re
import csv
import statistics
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# =============================================================================
# PURPOSE
# =============================================================================
# Computes Vs30 from layered Vs models saved in *.sac.txt files, using a per-file
# starting depth and chainage specified in an input CSV with headers:
#   Filename, Chainage, Depth
#
# Outputs written to the chosen working directory:
#   1) VS_Summary.csv
#        Columns: FileName, chainage, starting depth (m), vs30 (m/s), comment
#      - comment includes extension notes and any errors (file not found, Vs<=0, etc.)
#
#   2) Vs30_histogram.png
#      - Styled to match your legacy histogram template
#      - Mean (black dashed) and Median (red dashed)
#      - 68% range shown as [mean-std, mean+std]
#
#   3) Vs30_vs_Chainage.png
#      - Scatter plot of Vs30 vs chainage (m)
#      - Point labels with collision-avoidance offsets
#      - Mean (black dashed) and Median (red dashed)
#      - 68% band (grey) for ±1σ
#      - Legend (top-left) contains: n, mean, median, 68% [low, high]
#
# Vs30 method:
#   Travel-time average over a 30 m window:
#     Vs30 = 30 / Σ(hi / Vsi)
#   - If a layer exceeds the window: it is sliced.
#   - If the model ends before completing the window: extend the last valid layer
#     to reach 30 m using its Vs (and log a note).
# =============================================================================

VS30_DEPTH = 0.03  # 30 meters in km
EPS = 1e-12        # float tolerance


# -----------------------------------------------------------------------------
# parse_file(): extract (d, Vs) from the first 3 numeric columns of layer rows
# -----------------------------------------------------------------------------
def parse_file(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    data = []
    for line in lines:
        # expects: d  vp  vs  ...
        match = re.match(r'\s*(\d+\.\d+)\s+\d+\.\d+\s+(\d+\.\d+)', line)
        if match:
            d = float(match.group(1))   # thickness [km]
            vs = float(match.group(2))  # Vs [km/s]
            data.append((d, vs))
    return data


# -----------------------------------------------------------------------------
# calculate_vs30(): computes Vs30 for one file given start depth (km)
# Handles: trim to start depth, slice to 30m, extend basal layer if too shallow
# Returns: (vs30_m_s or None, comment string)
# -----------------------------------------------------------------------------
def calculate_vs30(layers, start_elev_km, filename=None):
    total_time = 0.0
    accumulated_depth = 0.0   # within the 30m window
    current_depth = 0.0       # absolute depth from surface

    last_vs = None
    used_any_layer = False
    target_abs_depth = start_elev_km + VS30_DEPTH

    for d, vs in layers:

        # Skip layers entirely above start depth
        if current_depth + d <= start_elev_km + EPS:
            current_depth += d
            continue

        # Trim top of layer if start depth falls within it
        if current_depth < start_elev_km - EPS:
            d = d - (start_elev_km - current_depth)
            current_depth = start_elev_km

        if d <= EPS:
            continue

        # Slice layer if it overshoots the 30 m window
        if accumulated_depth + d > VS30_DEPTH:
            d = VS30_DEPTH - accumulated_depth

        # Guard against invalid Vs
        if vs <= 0:
            return None, (
                f"{filename}: Invalid Vs (<=0) encountered at ~{current_depth*1000:.1f} m "
                f"(Vs={vs} km/s)."
            )

        total_time += d / vs
        accumulated_depth += d
        current_depth += d

        last_vs = vs
        used_any_layer = True

        if accumulated_depth >= VS30_DEPTH - EPS:
            break

    # If nothing contributed, start depth is below model
    if not used_any_layer:
        return None, (
            f"{filename}: Start depth {start_elev_km*1000:.1f} m is below available model depth."
        )

    # Extend basal layer if model ends before reaching 30 m window
    if accumulated_depth < VS30_DEPTH - EPS:
        if last_vs is None or last_vs <= 0:
            return None, (
                f"{filename}: Model too shallow to reach 30 m and no valid basal Vs available."
            )

        remaining = VS30_DEPTH - accumulated_depth
        extend_from = current_depth
        extend_to = target_abs_depth

        total_time += remaining / last_vs
        accumulated_depth = VS30_DEPTH
        current_depth += remaining

        note = (
            f"{filename}: Model ended at {extend_from*1000:.1f} m; "
            f"extended lowest layer to {extend_to*1000:.1f} m "
            f"using Vs = {last_vs*1000:.1f} m/s."
        )

        vs30 = VS30_DEPTH / total_time * 1000.0
        return vs30, note

    vs30 = VS30_DEPTH / total_time * 1000.0
    return vs30, ""


# -----------------------------------------------------------------------------
# read input CSV with headers: Filename, Chainage, Depth
# -----------------------------------------------------------------------------
def read_starting_depths_with_chainage(csv_path):
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            def get_any(keys):
                for k in keys:
                    if k in r and r[k] is not None:
                        return str(r[k]).strip()
                return ""

            fname = get_any(["Filename", "filename", "FileName", "fileName"])
            chainage = get_any(["Chainage", "chainage"])
            depth = get_any(["Depth", "depth"])

            rows.append({"Filename": fname, "Chainage": chainage, "Depth": depth})
    return rows


# -----------------------------------------------------------------------------
# Histogram styled to match your legacy template (with rounding to whole numbers)
# -----------------------------------------------------------------------------
def plot_histogram(vs30_values, outpath_png, heading_text):
    min_vs30 = round(min(vs30_values))
    max_vs30 = round(max(vs30_values))
    mean_vs30 = round(statistics.mean(vs30_values))
    med_vs30 = round(statistics.median(vs30_values))
    std_vs30 = statistics.stdev(vs30_values) if len(vs30_values) > 1 else 0.0
    vs30_CI_68_low = round(mean_vs30 - std_vs30)
    vs30_CI_68_hi = round(mean_vs30 + std_vs30)
    n_points = len(vs30_values)

    figheight = 4
    figwidth = 6
    fig = plt.figure(figsize=(figwidth, figheight))

    ax1 = fig.add_axes([0, 0, 0.8, 0.5])
    histkwargs = dict(bins=10, alpha=0.5, histtype='stepfilled',
                      color='steelblue', edgecolor='black')
    ax1.hist(vs30_values, **histkwargs)

    # stats box (kept consistent with your template)
    statsstr = '\n'.join((
        r'Min={:.0f}'.format(min_vs30),
        r'Max={:.0f}'.format(max_vs30),
        r'68% [{:.0f}, {:.0f}]'.format(vs30_CI_68_low, vs30_CI_68_hi)
    ))
    bbox_props = dict(boxstyle='round', facecolor='wheat',
                      edgecolor='black', linewidth=0.5, alpha=0.5)
    ax1.text(0.78, 0.97, statsstr, transform=ax1.transAxes, fontsize=8,
             verticalalignment='top', bbox=bbox_props)

    # mean + median
    _, max_ylim = ax1.get_ylim()
    ax1.axvline(mean_vs30, color='k', linestyle='dashed', linewidth=1)
    ax1.text(mean_vs30 * 1.01, max_ylim * 0.9, f"Mean={mean_vs30:.0f}", fontsize=8)

    ax1.axvline(med_vs30, color='r', linestyle='dashed', linewidth=1)
    ax1.text(med_vs30 * 1.01, max_ylim * 0.8, f"Median={med_vs30:.0f}",
             c='red', fontsize=8)

    # n in top-left
    ax1.text(0.02, 0.98, f'n={n_points}', transform=ax1.transAxes, fontsize=8,
             verticalalignment='top')

    ax1.set_xlabel('Vs30(m/s)')
    ax1.set_ylabel('Frequency')
    ax1.set_title(heading_text)

    plt.savefig(outpath_png, bbox_inches='tight', dpi=300)
    plt.close()


# -----------------------------------------------------------------------------
# Collision-avoiding label offsets for scatter labels
# (simple heuristic based on proximity in x/y data space)
# -----------------------------------------------------------------------------
def annotate_with_collision_avoidance(ax, x_sorted, y_sorted):
    if len(x_sorted) < 2:
        # trivial case
        ax.annotate(f"{y_sorted[0]:.0f}", (x_sorted[0], y_sorted[0]),
                    textcoords="offset points", xytext=(6, 6), fontsize=9)
        return

    xr = max(x_sorted) - min(x_sorted) if max(x_sorted) != min(x_sorted) else 1.0
    yr = max(y_sorted) - min(y_sorted) if max(y_sorted) != min(y_sorted) else 1.0

    # threshold for considering labels "too close"
    dx_thresh = 0.02 * xr
    dy_thresh = 0.03 * yr

    placed = []  # store placed label anchor points (x, y)
    base_offsets = [(6, 6), (6, 14), (6, -8), (12, 10), (12, -10), (18, 8), (18, -8)]

    for xi, yi in zip(x_sorted, y_sorted):
        # choose an offset that avoids being too close to previously placed labels
        chosen = base_offsets[0]
        for ox, oy in base_offsets:
            collision = False
            # estimate "label position" in data space by slight vertical shift heuristic
            # (not perfect, but reliably reduces overlaps in practice)
            y_est = yi + (oy / 72.0) * yr * 0.05  # scale points->data approx
            x_est = xi + (ox / 72.0) * xr * 0.02
            for px, py in placed:
                if abs(x_est - px) < dx_thresh and abs(y_est - py) < dy_thresh:
                    collision = True
                    break
            if not collision:
                chosen = (ox, oy)
                placed.append((x_est, y_est))
                break

        # if all collide, just use the last offset
        if len(placed) < 1 or placed[-1] != (xi, yi):
            if len(placed) == 0:
                placed.append((xi, yi))

        ax.annotate(f"{yi:.0f}", (xi, yi),
                    textcoords="offset points",
                    xytext=chosen,
                    fontsize=9)


# -----------------------------------------------------------------------------
# Scatter plot (legend only, top-left; no yellow stats box)
# Adds mean (black dashed) + median (red dashed), 68% band,
# rounds mean/median/68% to whole numbers, legend lines separate.
# -----------------------------------------------------------------------------
def plot_scatter_chainage(chainage_vals, vs30_vals, outpath_png, heading_text):
    pairs = sorted(zip(chainage_vals, vs30_vals), key=lambda x: x[0])
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]

    mean_v = round(statistics.mean(y))
    med_v = round(statistics.median(y))
    std_v = statistics.stdev(y) if len(y) > 1 else 0.0
    lo = round(mean_v - std_v)
    hi = round(mean_v + std_v)
    n = len(y)

    plt.figure(figsize=(10, 5.5))
    ax = plt.gca()

    # scatter points
    ax.scatter(x, y, s=40)

    # 68% band (±1σ)
    ax.axhspan(lo, hi, color="lightgrey", alpha=0.5)

    # mean and median lines
    ax.axhline(mean_v, color="black", linestyle="--", linewidth=1.5)
    ax.axhline(med_v, color="red", linestyle="--", linewidth=1.5)

    # point labels with collision avoidance
    annotate_with_collision_avoidance(ax, x, y)

    # axes / title
    ax.set_xlabel("Chainage (m)", fontsize=12)
    ax.set_ylabel("Vs30 (m/s)", fontsize=12)
    ax.set_title(heading_text, fontsize=14)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.7)

    # Legend ONLY (top-left). Separate entries (no wheat/yellow box).
    handles = [
        Line2D([], [], color='none', label=f"n={n}"),
        Line2D([], [], color='black', linestyle='--', linewidth=1.5, label=f"Mean={mean_v:.0f}"),
        Line2D([], [], color='red', linestyle='--', linewidth=1.5, label=f"Median={med_v:.0f}"),
        Patch(facecolor='lightgrey', edgecolor='none', alpha=0.5, label=f"68% [{lo:.0f}, {hi:.0f}]")
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False)

    plt.tight_layout()
    plt.savefig(outpath_png, dpi=300, bbox_inches="tight")
    plt.close()


# =============================================================================
# MAIN
# =============================================================================
work_dir = input("Enter directory containing .sac.txt files (blank = current directory): ").strip() or "."
depth_csv = input("Enter starting depth CSV filename/path (blank = starting_depth_L1.csv): ").strip() or "starting_depth_L1.csv"
heading_text = input("Enter plot heading/title text (e.g., 'Vs30 results - L1'): ").strip() or "Vs30 results"

# SAFETY PROMPT BEFORE WRITING OUTPUTS
print("\nWARNING: This action will save over any Vs30 summary files already saved in the directory.")
resp = input("Are you sure you want to continue (Y/N?) ").strip().lower()
if resp not in ("y", "yes"):
    print("Action cancelled. No files were written.")
    raise SystemExit(0)

# Read input CSV
csv_rows = read_starting_depths_with_chainage(depth_csv)

# Output accumulators
vs30_results_rows = []
vs30_values = []
chainage_values = []
vs30_scatter = []

for r in csv_rows:
    fname = r["Filename"]
    chainage_str = r["Chainage"]
    depth_str = r["Depth"]

    if not fname:
        vs30_results_rows.append(["", "", "", "", "Missing Filename in input CSV row"])
        continue

    # Parse chainage (optional)
    try:
        chainage = float(chainage_str)
    except Exception:
        chainage = None

    # Parse depth in meters
    try:
        start_depth_m = float(depth_str)
    except Exception:
        vs30_results_rows.append([fname, chainage_str, "", "", f"{fname}: Invalid Depth value in CSV ('{depth_str}')"])
        continue

    start_depth_km = start_depth_m / 1000.0
    full_path = os.path.join(work_dir, fname)

    # File not found -> do not crash; record in comment
    if not os.path.isfile(full_path):
        vs30_results_rows.append([fname, chainage_str, start_depth_m, "", f"{fname}: File not found in directory '{work_dir}'"])
        continue

    layers = parse_file(full_path)
    if not layers:
        vs30_results_rows.append([fname, chainage_str, start_depth_m, "", f"{fname}: No valid layer rows parsed from file"])
        continue

    vs30, comment = calculate_vs30(layers, start_depth_km, filename=fname)

    if vs30 is None:
        vs30_results_rows.append([fname, chainage_str, start_depth_m, "", comment])
    else:
        vs30_results_rows.append([fname, chainage_str, start_depth_m, f"{vs30:.2f}", comment])
        vs30_values.append(vs30)
        if chainage is not None:
            chainage_values.append(chainage)
            vs30_scatter.append(vs30)
        if comment:
            print("NOTE:", comment)

# Write VS_Summary.csv (overwrites safely)
summary_csv = os.path.join(work_dir, "Vs30_summary.csv")
with open(summary_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["FileName", "chainage", "starting depth (m)", "vs30 (m/s)", "comment"])
    writer.writerows(vs30_results_rows)

print(f"VS_Summary.csv written to: {summary_csv}")

# Histogram output (overwrites safely)
if vs30_values:
    hist_png = os.path.join(work_dir, "Vs30_histogram.png")
    plot_histogram(vs30_values, hist_png, heading_text)
    print(f"Vs30 histogram written to: {hist_png}")
else:
    print("No valid Vs30 values available for histogram.")

# Scatter output (overwrites safely)
if len(chainage_values) >= 1 and len(chainage_values) == len(vs30_scatter):
    scatter_png = os.path.join(work_dir, "Vs30_vs_Chainage.png")
    plot_scatter_chainage(chainage_values, vs30_scatter, scatter_png, heading_text)
    print(f"Vs30 vs chainage scatter written to: {scatter_png}")
else:
    print("No valid chainage+Vs30 pairs available for scatter plot.")