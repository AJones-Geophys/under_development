import pandas as pd
import numpy as np

# -------------------------------------------------------------------
# INPUT FILES
# -------------------------------------------------------------------
FTAN_FILE = "FTAN_L1_DZXY_DATA_3D_XYZVCD_filtered.csv"
DAM_FILE = "Geophys L1 Projection Base of Dam.csv"
START_FILE = "starting_depth_L1_apx.csv"

# -------------------------------------------------------------------
# OUTPUT FILES
# -------------------------------------------------------------------
OUT_TARGET_DETAILED = "starting_depth_L1_dam_toe_detailed.csv"
OUT_TARGET_MINIMAL = "starting_depth_L1_dam_toe.csv"
OUT_PROFILE_05M = "dam_toe_profile_every_0.5m.csv"

# If nearest dam-toe point is farther than this, QA flag it
DAM_NEAREST_WARN_M = 5.0


def interp_1d(xq, x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xq = np.asarray(xq, dtype=float)

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    ux, inv = np.unique(x, return_inverse=True)
    ysum = np.zeros_like(ux, dtype=float)
    cnt = np.zeros_like(ux, dtype=float)
    for i, j in enumerate(inv):
        ysum[j] += y[i]
        cnt[j] += 1
    yavg = ysum / cnt

    xq_clip = np.clip(xq, ux.min(), ux.max())
    yq = np.interp(xq_clip, ux, yavg)
    out_of_range = (xq < ux.min()) | (xq > ux.max())
    return yq, out_of_range


def nearest_dam_elev_and_distance(xq, yq, dam_x, dam_y, dam_z):
    dx = dam_x - xq
    dy = dam_y - yq
    d2 = dx * dx + dy * dy
    i = int(np.argmin(d2))
    return float(dam_z[i]), float(np.sqrt(d2[i]))


# -------------------------------------------------------------------
# LOAD
# -------------------------------------------------------------------
ftan = pd.read_csv(FTAN_FILE)
dam = pd.read_csv(DAM_FILE)
start = pd.read_csv(START_FILE)

# -------------------------------------------------------------------
# EXPLICIT COLUMN MAPPING (from provided schema)
# FTAN: X, Y, Z, Vs, Chainage, Depth
# DAM : Easting,Northing,Elevation,...
# START: Filename,Chainage,Depth
# -------------------------------------------------------------------
required_ftan = ["X", "Y", "Z", "Chainage", "Depth"]
for c in required_ftan:
    if c not in ftan.columns:
        raise ValueError(f"FTAN missing required column '{c}'. Columns found: {list(ftan.columns)}")

required_dam = ["Easting", "Northing", "Elevation"]
for c in required_dam:
    if c not in dam.columns:
        raise ValueError(f"DAM file missing required column '{c}'. Columns found: {list(dam.columns)}")

required_start = ["Filename", "Chainage"]
for c in required_start:
    if c not in start.columns:
        raise ValueError(f"Starting-depth file missing required column '{c}'. Columns found: {list(start.columns)}")

# Numeric conversion
for c in ["X", "Y", "Z", "Chainage", "Depth"]:
    ftan[c] = pd.to_numeric(ftan[c], errors="coerce")
for c in ["Easting", "Northing", "Elevation"]:
    dam[c] = pd.to_numeric(dam[c], errors="coerce")
start["Chainage"] = pd.to_numeric(start["Chainage"], errors="coerce")

ftan = ftan.dropna(subset=["X", "Y", "Z", "Chainage", "Depth"]).copy()
dam = dam.dropna(subset=["Easting", "Northing", "Elevation"]).copy()

# -------------------------------------------------------------------
# BUILD SURFACE LINE FROM FTAN
# Surface elevation = Z + Depth
# -------------------------------------------------------------------
ftan["SurfaceElevation"] = ftan["Z"] + ftan["Depth"]

# collapse duplicates at same chainage
surf = (
    ftan.groupby("Chainage", as_index=False)
        .agg({
            "X": "mean",
            "Y": "mean",
            "SurfaceElevation": "mean"
        })
        .sort_values("Chainage")
)

ch = surf["Chainage"].to_numpy()
sx = surf["X"].to_numpy()
sy = surf["Y"].to_numpy()
sz = surf["SurfaceElevation"].to_numpy()

dam_x = dam["Easting"].to_numpy()
dam_y = dam["Northing"].to_numpy()
dam_z = dam["Elevation"].to_numpy()

# -------------------------------------------------------------------
# OUTPUT 1: target chainages from starting file
# -------------------------------------------------------------------
out = start.copy()
valid = out["Chainage"].notna()

qch = out.loc[valid, "Chainage"].to_numpy()
qx, x_oor = interp_1d(qch, ch, sx)
qy, y_oor = interp_1d(qch, ch, sy)
qsurf, s_oor = interp_1d(qch, ch, sz)

qtoe = np.zeros_like(qsurf)
qdist = np.zeros_like(qsurf)

for i in range(len(qch)):
    ztoe, dxy = nearest_dam_elev_and_distance(qx[i], qy[i], dam_x, dam_y, dam_z)
    qtoe[i] = ztoe
    qdist[i] = dxy

qdepth = qsurf - qtoe

out.loc[valid, "Easting"] = qx
out.loc[valid, "Northing"] = qy
out.loc[valid, "SurfaceElevation"] = qsurf
out.loc[valid, "DamToeElevation"] = qtoe
out.loc[valid, "Depth"] = qdepth
out.loc[valid, "DamToeNearestDistXY_m"] = qdist

qa = []
for i in range(len(qch)):
    flags = []
    if x_oor[i] or y_oor[i] or s_oor[i]:
        flags.append("chainage_clipped_to_ftan_range")
    if qdepth[i] < 0:
        flags.append("negative_depth_check_alignment")
    if qdist[i] > DAM_NEAREST_WARN_M:
        flags.append(f"toe_point_far_gt{DAM_NEAREST_WARN_M}m")
    qa.append(";".join(flags))
out.loc[valid, "QA"] = qa
out.loc[~valid, "QA"] = "invalid_chainage"

# save detailed
detailed_cols = [
    "Filename", "Chainage", "Easting", "Northing",
    "SurfaceElevation", "DamToeElevation", "Depth",
    "DamToeNearestDistXY_m", "QA"
]
out[detailed_cols].to_csv(OUT_TARGET_DETAILED, index=False)

# save minimal for Vs30 script input
out[["Filename", "Chainage", "Depth"]].to_csv(OUT_TARGET_MINIMAL, index=False)

# -------------------------------------------------------------------
# OUTPUT 2: continuous every 0.5 m chainage
# -------------------------------------------------------------------
ch_min = float(np.nanmin(ch))
ch_max = float(np.nanmax(ch))
grid = np.arange(ch_min, ch_max + 0.25, 0.5)

gx, _ = interp_1d(grid, ch, sx)
gy, _ = interp_1d(grid, ch, sy)
gsurf, _ = interp_1d(grid, ch, sz)

gtoe = np.zeros_like(gsurf)
gdist = np.zeros_like(gsurf)

for i in range(len(grid)):
    ztoe, dxy = nearest_dam_elev_and_distance(gx[i], gy[i], dam_x, dam_y, dam_z)
    gtoe[i] = ztoe
    gdist[i] = dxy

gdepth = gsurf - gtoe

profile = pd.DataFrame({
    "Chainage": grid,
    "Easting": gx,
    "Northing": gy,
    "SurfaceElevation": gsurf,
    "DamToeElevation": gtoe,
    "Depth": gdepth,
    "DamToeNearestDistXY_m": gdist
})

profile["QA"] = ""
profile.loc[profile["Depth"] < 0, "QA"] = "negative_depth_check_alignment"
profile.loc[profile["DamToeNearestDistXY_m"] > DAM_NEAREST_WARN_M, "QA"] = (
    profile["QA"].where(profile["QA"] == "", profile["QA"] + ";") + f"toe_point_far_gt{DAM_NEAREST_WARN_M}m"
)

profile.to_csv(OUT_PROFILE_05M, index=False)

print("Done. Files written:")
print(f" - {OUT_TARGET_DETAILED}")
print(f" - {OUT_TARGET_MINIMAL}")
print(f" - {OUT_PROFILE_05M}")
