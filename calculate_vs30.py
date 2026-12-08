import os
import re
import statistics

# Prompt user for starting depth beneath surface in km
start_elevation_km = float(
    input("Enter the starting depth beneath the surface in km (e.g., 0.003 = 3 m): ")
)
start_elevation_m = int(start_elevation_km * 1000)

# Constants
VS30_DEPTH = 0.03  # 30 meters in km
EPS = 1e-12

# Prepare output
vs30_results = []
notes = []
warnings = []

# ---------------------------------------------------------
# Function to parse a file and extract d and vs columns
# ---------------------------------------------------------
def parse_file(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    data = []
    for line in lines:
        match = re.match(r'\s*(\d+\.\d+)\s+\d+\.\d+\s+(\d+\.\d+)', line)
        if match:
            d = float(match.group(1))   # thickness [km]
            vs = float(match.group(2))  # Vs [km/s]
            data.append((d, vs))
    return data

# ---------------------------------------------------------
# Function to calculate Vs30
# ---------------------------------------------------------
def calculate_vs30(layers, start_elev_km, filename=None):
    total_time = 0.0
    accumulated_depth = 0.0  # depth accumulated within the 30 m window
    current_depth = 0.0      # absolute depth from surface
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
                f"{filename}: Invalid Vs (<=0) encountered at ~{current_depth*1000:.1f} m. "
                "File skipped."
            )

        total_time += d / vs
        accumulated_depth += d
        current_depth += d

        last_vs = vs
        used_any_layer = True

        if accumulated_depth >= VS30_DEPTH - EPS:
            break

    # If nothing contributed
    if not used_any_layer:
        return None, (
            f"{filename}: Start depth {start_elev_km*1000:.1f} m is below available model depth. "
            "File skipped."
        )

    # Extend basal layer if model ends before 30 m
    if accumulated_depth < VS30_DEPTH - EPS:
        if last_vs is None or last_vs <= 0:
            return None, (
                f"{filename}: Model too shallow and no valid basal Vs available for extension. "
                "File skipped."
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
        return VS30_DEPTH / total_time * 1000, note

    return VS30_DEPTH / total_time * 1000, None

# ---------------------------------------------------------
# Process all .sac.txt files in current directory
# ---------------------------------------------------------
for filename in os.listdir():
    if filename.endswith(".sac.txt"):
        layers = parse_file(filename)
        vs30, msg = calculate_vs30(layers, start_elevation_km, filename)

        if vs30 is not None:
            vs30_results.append((filename, vs30))
            if msg:
                notes.append(msg)
                print("NOTE:", msg)
        else:
            if msg:
                warnings.append(msg)
                print("WARNING:", msg)

# ---------------------------------------------------------
# Statistics and output
# ---------------------------------------------------------
vs30_values = [v for _, v in vs30_results]

if vs30_values:
    min_vs30 = min(vs30_values)
    max_vs30 = max(vs30_values)
    mean_vs30 = statistics.mean(vs30_values)
    med_vs30 = statistics.median(vs30_values)
    std_vs30 = statistics.stdev(vs30_values) if len(vs30_values) > 1 else 0
    vs30_CI_68_low = mean_vs30 - std_vs30
    vs30_CI_68_hi = mean_vs30 + std_vs30
    n_points = len(vs30_values)

    print("Vs30 values (m/s):", vs30_values)
    print(f"min_vs30       = {min_vs30:.2f}")
    print(f"max_vs30       = {max_vs30:.2f}")
    print(f"mean_vs30      = {mean_vs30:.2f}")
    print(f"med_vs30       = {med_vs30:.2f}")
    print(f"std_vs30       = {std_vs30:.2f}")
    print(f"vs30_CI_68_low = {vs30_CI_68_low:.2f}")
    print(f"vs30_CI_68_hi  = {vs30_CI_68_hi:.2f}")
    print(f"n_points       = {n_points}")

    output_lines = [
        f"Starting depth beneath surface: {start_elevation_km:.4f} km\n",
        "\nVs30 Results (m/s):\n"
    ]

    for fname, v in vs30_results:
        output_lines.append(f"{fname}: {v:.2f}\n")

    output_lines += [
        "\nStatistics:\n",
        f"min_vs30       = {min_vs30:.2f}\n",
        f"max_vs30       = {max_vs30:.2f}\n",
        f"mean_vs30      = {mean_vs30:.2f}\n",
        f"med_vs30       = {med_vs30:.2f}\n",
        f"std_vs30       = {std_vs30:.2f}\n",
        f"vs30_CI_68_low = {vs30_CI_68_low:.2f}\n",
        f"vs30_CI_68_hi  = {vs30_CI_68_hi:.2f}\n",
        f"n_points       = {n_points}\n"
    ]

    if notes:
        output_lines += ["\nNotes (layer extension applied):\n"]
        output_lines += [f"{n}\n" for n in notes]

    if warnings:
        output_lines += ["\nWarnings (files skipped):\n"]
        output_lines += [f"{w}\n" for w in warnings]

    output_filename = f"Vs30_summary_Depth(m){start_elevation_m:03d}.txt"
    with open(output_filename, 'w') as out:
        out.writelines(output_lines)

    print(f"Vs30 summary written to {output_filename}")

else:
    print("No valid Vs30 values calculated. Check input files or elevation range.")