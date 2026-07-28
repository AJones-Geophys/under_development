"""
kriging_section.py
==================
Ordinary Kriging gridding of seismic velocity sections with a Tkinter GUI.
Produces a Surfer-like colourised PNG cross-section and an ASCII grid file.

Dependencies:
    pip install numpy scipy matplotlib pykrige
    (tkinter ships with most Python distributions)

Data format (whitespace-delimited, 3 columns, no header):
    chainage(m)   elevation(m)   velocity(m/s)   [nan rows are ignored]

Author: AJones-Geophys
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import sys

import numpy as np
from scipy.interpolate import griddata
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MultipleLocator
from pykrige.ok import OrdinaryKriging

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def load_data(filepath):
    """Load 3-column (chainage, elevation, velocity) file, skip nan rows."""
    data = np.genfromtxt(filepath, invalid_raise=False)
    mask = np.isfinite(data[:, 2])
    return data[mask, 0], data[mask, 1], data[mask, 2]


def build_velocity_colormap():
    """
    Build a blue-white-yellow-orange-red colourmap similar to the
    example image (high Vs = warm, low Vs = cool).
    """
    colors_list = [
        (0.00, "#0000AA"),   # deep blue  – lowest
        (0.15, "#0080FF"),
        (0.30, "#00FFFF"),
        (0.45, "#AAFFAA"),
        (0.55, "#FFFF00"),   # yellow    – mid
        (0.70, "#FFA500"),
        (0.85, "#FF4500"),
        (1.00, "#8B0000"),   # dark red  – highest
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "seismic_vel",
        [(v, c) for v, c in colors_list],
        N=512,
    )
    return cmap


def write_ascii_grid(filename, grid_z, x_vec, y_vec):
    """Write a Surfer-compatible ASCII grid (GS ASCII / DSAA format)."""
    nrows, ncols = grid_z.shape
    xmin, xmax = x_vec[0], x_vec[-1]
    ymin, ymax = y_vec[0], y_vec[-1]
    zmin = np.nanmin(grid_z)
    zmax = np.nanmax(grid_z)

    with open(filename, "w") as f:
        f.write("DSAA\n")
        f.write(f"{ncols} {nrows}\n")
        f.write(f"{xmin:.6f} {xmax:.6f}\n")
        f.write(f"{ymin:.6f} {ymax:.6f}\n")
        f.write(f"{zmin:.6f} {zmax:.6f}\n")
        for row in grid_z:
            vals = " ".join(
                "1.70141e+38" if np.isnan(v) else f"{v:.4f}" for v in row
            )
            f.write(vals + "\n")


# ---------------------------------------------------------------------------
# Core kriging routine
# ---------------------------------------------------------------------------

def _resolve(val, fallback):
    """Return val if it is not None, else fallback."""
    return val if val is not None else fallback


def run_kriging(params, log_fn, done_fn):
    """
    Execute ordinary kriging in a background thread.

    params : dict            – collected from the GUI
    log_fn : callable(str)   – send a status line to the GUI
    done_fn: callable()      – called when finished (success or failure)
    """
    try:
        # ---- load ----
        log_fn("Loading data …")
        x, y, v = load_data(params["input_file"])
        log_fn(f"  {len(x)} valid data points loaded.")
        log_fn(f"  Chainage range : {x.min():.1f} – {x.max():.1f} m")
        log_fn(f"  Elevation range: {y.min():.1f} – {y.max():.1f} m")
        log_fn(f"  Velocity range : {v.min():.0f} – {v.max():.0f} m/s")

        if v.min() < 0:
            log_fn(f"  ⚠ Negative velocities present ({v.min():.0f} m/s). "
                   "Consider setting colour-scale min = 0 in the Plot tab.")

        # ---- build grid vectors ----
        # Use _resolve() so that an explicit None from the GUI falls back to
        # the data extent (dict.get() only uses its default when the key is
        # *absent*, not when the stored value is None).
        x_step = params["x_spacing"]
        y_step = params["y_spacing"]

        x_min = _resolve(params.get("x_min"), x.min())
        x_max = _resolve(params.get("x_max"), x.max())
        y_min = _resolve(params.get("y_min"), y.min())
        y_max = _resolve(params.get("y_max"), y.max())

        xi = np.arange(x_min, x_max + x_step * 0.5, x_step)
        yi = np.arange(y_min, y_max + y_step * 0.5, y_step)
        log_fn(f"  Extents  X: {x_min:.1f} – {x_max:.1f}  "
               f"Y: {y_min:.1f} – {y_max:.1f}")
        log_fn(f"  Grid size: {len(xi)} × {len(yi)}  "
               f"({len(xi) * len(yi):,} nodes)")

        # ---- variogram parameters ----
        variogram_model  = params["variogram_model"]   # default "spherical"
        variogram_params = None  # None → PyKrige auto-fits

        if params["manual_variogram"]:
            variogram_params = {
                "sill"  : params["sill"],
                "range" : params["range_m"],
                "nugget": params["nugget"],
            }
            log_fn(
                f"  Manual variogram: sill={params['sill']:.1f}, "
                f"range={params['range_m']:.1f} m, nugget={params['nugget']:.1f}"
            )
        else:
            log_fn("  Auto-fitting variogram …")

        # ---- ordinary kriging ----
        log_fn(f"Running Ordinary Kriging ({variogram_model} variogram) …")
        ok = OrdinaryKriging(
            x, y, v,
            variogram_model=variogram_model,
            variogram_parameters=variogram_params,
            nlags=params["nlags"],
            weight=params["weight_lags"],
            anisotropy_scaling=params["aniso_scaling"],
            anisotropy_angle=params["aniso_angle"],
            verbose=False,
            enable_plotting=False,
        )

        # Log fitted parameters when auto-fit
        if not params["manual_variogram"]:
            fp = ok.variogram_model_parameters
            log_fn(
                f"  Fitted params → "
                f"psill={fp[0]:.2f}, range={fp[1]:.2f}, nugget={fp[2]:.2f}"
            )

        log_fn("Executing kriging grid estimation …")
        z_grid, ss_grid = ok.execute("grid", xi, yi)
        z_grid = np.ma.filled(z_grid, np.nan)

        # ---- write grid ----
        grid_out = params["output_grid"]
        write_ascii_grid(grid_out, z_grid, xi, yi)
        log_fn(f"Grid saved → {grid_out}")

        # ---- plot ----
        log_fn("Rendering section image …")
        fig, ax = plt.subplots(
            figsize=(params["fig_width"], params["fig_height"]),
            dpi=params["dpi"],
        )

        cmap = build_velocity_colormap()

        # Colour scale: explicit GUI value → else data range (floored at 0 for
        # velocity so kriging artefacts below zero don't steal colour budget)
        vmin_param = params.get("vmin")
        vmax_param = params.get("vmax")
        plot_vmin  = vmin_param if vmin_param is not None else max(0.0, float(np.nanmin(z_grid)))
        plot_vmax  = vmax_param if vmax_param is not None else float(np.nanmax(z_grid))
        log_fn(f"  Colour scale: {plot_vmin:.0f} – {plot_vmax:.0f} m/s")

        XI, YI = np.meshgrid(xi, yi)
        im = ax.pcolormesh(
            XI, YI, z_grid,
            cmap=cmap,
            vmin=plot_vmin,
            vmax=plot_vmax,
            shading="auto",
        )

        # optional: overlay data points
        if params["show_data_pts"]:
            ax.scatter(x, y, c="k", s=4, zorder=5, alpha=0.5, label="Data")

        # optional: draw topography outline (max elevation per chainage)
        if params["show_topo"]:
            sort_idx = np.argsort(x)
            xs, ys   = x[sort_idx], y[sort_idx]
            ux       = np.unique(xs)
            top_y    = np.array([ys[xs == cx].max() for cx in ux])
            ax.step(ux, top_y, color="k", linewidth=0.8, label="Topo", where="mid")

        cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
        cbar.set_label("Vs (m/s)", fontsize=10)

        ax.set_xlabel("Chainage (m)", fontsize=11)
        ax.set_ylabel("Elevation (m)", fontsize=11)
        ax.set_title(params.get("title", "Seismic Velocity Section"), fontsize=12)

        ax.xaxis.set_major_locator(MultipleLocator(params["x_tick"]))
        ax.yaxis.set_major_locator(MultipleLocator(params["y_tick"]))
        ax.set_xlim(xi[0], xi[-1])
        ax.set_ylim(yi[0], yi[-1])

        if params["invert_y"]:
            ax.invert_yaxis()

        ax.grid(visible=params["show_grid"], linestyle=":", linewidth=0.4, alpha=0.5)
        ax.set_aspect(params["aspect"])

        png_out = params["output_png"]
        fig.tight_layout()
        fig.savefig(png_out, dpi=params["dpi"], bbox_inches="tight")
        plt.close(fig)
        log_fn(f"PNG saved  → {png_out}")
        log_fn("✔ Done!")

    except Exception as exc:
        import traceback
        log_fn(f"\n✘ ERROR: {exc}")
        log_fn(traceback.format_exc())
    finally:
        done_fn()


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class KrigingGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Kriging Seismic Section Tool")
        self.resizable(True, True)
        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=6, pady=6)

        self.tab_io      = ttk.Frame(nb)
        self.tab_grid    = ttk.Frame(nb)
        self.tab_vario   = ttk.Frame(nb)
        self.tab_plot    = ttk.Frame(nb)
        self.tab_log     = ttk.Frame(nb)

        nb.add(self.tab_io,    text="  I/O  ")
        nb.add(self.tab_grid,  text="  Grid  ")
        nb.add(self.tab_vario, text="  Variogram  ")
        nb.add(self.tab_plot,  text="  Plot  ")
        nb.add(self.tab_log,   text="  Log  ")

        self._build_io_tab()
        self._build_grid_tab()
        self._build_vario_tab()
        self._build_plot_tab()
        self._build_log_tab()

        run_frame = ttk.Frame(self)
        run_frame.pack(fill="x", padx=6, pady=(0, 6))
        self.run_btn = ttk.Button(run_frame, text="▶  Run Kriging", command=self._on_run)
        self.run_btn.pack(side="right", padx=4)

    # --- I/O tab ---
    def _build_io_tab(self):
        f   = self.tab_io
        pad = {"padx": 8, "pady": 4}

        self.input_var = tk.StringVar()
        self.grid_var  = tk.StringVar(value="output.grd")
        self.png_var   = tk.StringVar(value="section.png")
        self.title_var = tk.StringVar(value="Seismic Velocity Section")

        ttk.Label(f, text="Input data file (.dat / .txt):").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.input_var, width=45).grid(row=0, column=1, **pad)
        ttk.Button(f, text="Browse…", command=lambda: self._browse(self.input_var)).grid(row=0, column=2, **pad)

        ttk.Label(f, text="Output grid file (.grd):").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.grid_var, width=45).grid(row=1, column=1, **pad)
        ttk.Button(f, text="Browse…", command=lambda: self._save_browse(self.grid_var, "grd")).grid(row=1, column=2, **pad)

        ttk.Label(f, text="Output PNG file (.png):").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.png_var, width=45).grid(row=2, column=1, **pad)
        ttk.Button(f, text="Browse…", command=lambda: self._save_browse(self.png_var, "png")).grid(row=2, column=2, **pad)

        ttk.Label(f, text="Plot title:").grid(row=3, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.title_var, width=45).grid(row=3, column=1, **pad)

    # --- Grid tab ---
    def _build_grid_tab(self):
        f   = self.tab_grid
        pad = {"padx": 8, "pady": 4}

        self.x_step_var = tk.DoubleVar(value=1.0)
        self.y_step_var = tk.DoubleVar(value=1.0)
        self.x_min_var  = tk.StringVar(value="")
        self.x_max_var  = tk.StringVar(value="")
        self.y_min_var  = tk.StringVar(value="")
        self.y_max_var  = tk.StringVar(value="")

        ttk.Label(f, text="X (chainage) spacing (m):").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.x_step_var, width=12).grid(row=0, column=1, **pad)

        ttk.Label(f, text="Y (elevation) spacing (m):").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.y_step_var, width=12).grid(row=1, column=1, **pad)

        ttk.Separator(f, orient="horizontal").grid(row=2, column=0, columnspan=4, sticky="ew", pady=6)
        ttk.Label(f, text="Override extents (leave blank = auto from data):").grid(
            row=3, column=0, columnspan=4, sticky="w", **pad)

        for i, (lbl, var) in enumerate([
            ("X min:", self.x_min_var), ("X max:", self.x_max_var),
            ("Y min:", self.y_min_var), ("Y max:", self.y_max_var),
        ]):
            r, c = divmod(i, 2)
            ttk.Label(f, text=lbl).grid(row=4+r, column=c*2,   sticky="w", **pad)
            ttk.Entry(f, textvariable=var, width=12).grid(row=4+r, column=c*2+1, **pad)

    # --- Variogram tab ---
    def _build_vario_tab(self):
        f   = self.tab_vario
        pad = {"padx": 8, "pady": 4}

        self.vario_model_var = tk.StringVar(value="spherical")
        self.manual_var      = tk.BooleanVar(value=False)
        self.sill_var        = tk.DoubleVar(value=500000.0)
        self.range_var       = tk.DoubleVar(value=50.0)
        self.nugget_var      = tk.DoubleVar(value=0.0)
        self.nlags_var       = tk.IntVar(value=20)
        self.weight_var      = tk.BooleanVar(value=True)
        self.aniso_scale_var = tk.DoubleVar(value=1.0)
        self.aniso_angle_var = tk.DoubleVar(value=0.0)

        ttk.Label(f, text="Variogram model:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Combobox(
            f, textvariable=self.vario_model_var,
            values=["spherical", "exponential", "gaussian", "linear", "power"],
            state="readonly", width=14,
        ).grid(row=0, column=1, **pad)

        ttk.Label(f, text="Number of lags:").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.nlags_var, width=8).grid(row=1, column=1, **pad)

        ttk.Checkbutton(f, text="Weight lags by number of pairs",
                        variable=self.weight_var).grid(row=2, column=0, columnspan=2, sticky="w", **pad)

        ttk.Separator(f, orient="horizontal").grid(row=3, column=0, columnspan=3, sticky="ew", pady=6)

        ttk.Checkbutton(f, text="Manual variogram parameters (uncheck = auto-fit)",
                        variable=self.manual_var,
                        command=self._toggle_manual).grid(row=4, column=0, columnspan=2, sticky="w", **pad)

        self.sill_lbl   = ttk.Label(f, text="Sill (variance):")
        self.range_lbl  = ttk.Label(f, text="Range (m):")
        self.nugget_lbl = ttk.Label(f, text="Nugget:")
        self.sill_ent   = ttk.Entry(f, textvariable=self.sill_var,   width=14)
        self.range_ent  = ttk.Entry(f, textvariable=self.range_var,  width=14)
        self.nugget_ent = ttk.Entry(f, textvariable=self.nugget_var, width=14)

        for r, (lbl, ent) in enumerate([
            (self.sill_lbl, self.sill_ent),
            (self.range_lbl, self.range_ent),
            (self.nugget_lbl, self.nugget_ent),
        ]):
            lbl.grid(row=5+r, column=0, sticky="w", **pad)
            ent.grid(row=5+r, column=1, **pad)

        ttk.Separator(f, orient="horizontal").grid(row=8, column=0, columnspan=3, sticky="ew", pady=6)
        ttk.Label(f, text="Anisotropy scaling (Y/X ratio):").grid(row=9,  column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.aniso_scale_var, width=8).grid(row=9,  column=1, **pad)
        ttk.Label(f, text="Anisotropy angle (°, CCW from East):").grid(row=10, column=0, sticky="w", **pad)
        ttk.Entry(f, textvariable=self.aniso_angle_var, width=8).grid(row=10, column=1, **pad)

        self._toggle_manual()

    def _toggle_manual(self):
        state = "normal" if self.manual_var.get() else "disabled"
        for w in [self.sill_ent, self.range_ent, self.nugget_ent]:
            w.configure(state=state)

    # --- Plot tab ---
    def _build_plot_tab(self):
        f   = self.tab_plot
        pad = {"padx": 8, "pady": 4}

        self.vmin_var      = tk.StringVar(value="")
        self.vmax_var      = tk.StringVar(value="")
        self.x_tick_var    = tk.DoubleVar(value=10.0)
        self.y_tick_var    = tk.DoubleVar(value=10.0)
        self.fig_w_var     = tk.DoubleVar(value=14.0)
        self.fig_h_var     = tk.DoubleVar(value=8.0)
        self.dpi_var       = tk.IntVar(value=200)
        self.aspect_var    = tk.StringVar(value="auto")
        self.invert_y_var  = tk.BooleanVar(value=False)
        self.show_pts_var  = tk.BooleanVar(value=False)
        self.show_topo_var = tk.BooleanVar(value=True)
        self.show_grid_var = tk.BooleanVar(value=True)

        rows = [
            ("Colour scale min (blank = auto, floored at 0):", self.vmin_var),
            ("Colour scale max (blank = auto):",               self.vmax_var),
            ("X tick interval (m):",                           self.x_tick_var),
            ("Y tick interval (m):",                           self.y_tick_var),
            ("Figure width (inches):",                         self.fig_w_var),
            ("Figure height (inches):",                        self.fig_h_var),
            ("DPI:",                                           self.dpi_var),
            ("Aspect ratio (auto / equal / number):",         self.aspect_var),
        ]
        for i, (lbl, var) in enumerate(rows):
            ttk.Label(f, text=lbl).grid(row=i, column=0, sticky="w", **pad)
            ttk.Entry(f, textvariable=var, width=12).grid(row=i, column=1, **pad)

        n = len(rows)
        ttk.Checkbutton(f, text="Invert Y-axis (depth increases downward)",
                        variable=self.invert_y_var).grid(row=n,   column=0, columnspan=2, sticky="w", **pad)
        ttk.Checkbutton(f, text="Overlay data points",
                        variable=self.show_pts_var).grid(row=n+1, column=0, columnspan=2, sticky="w", **pad)
        ttk.Checkbutton(f, text="Draw topography step-line",
                        variable=self.show_topo_var).grid(row=n+2, column=0, columnspan=2, sticky="w", **pad)
        ttk.Checkbutton(f, text="Show grid lines",
                        variable=self.show_grid_var).grid(row=n+3, column=0, columnspan=2, sticky="w", **pad)

    # --- Log tab ---
    def _build_log_tab(self):
        f = self.tab_log
        self.log_text = tk.Text(
            f, wrap="word", state="disabled",
            font=("Courier", 9), bg="#1e1e1e", fg="#d4d4d4",
        )
        sb = ttk.Scrollbar(f, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _browse(self, var):
        p = filedialog.askopenfilename(
            title="Select input data file",
            filetypes=[("Data files", "*.dat *.txt *.csv"), ("All files", "*.*")],
        )
        if p:
            var.set(p)

    def _save_browse(self, var, ext):
        p = filedialog.asksaveasfilename(
            defaultextension=f".{ext}",
            filetypes=[(f"{ext.upper()} files", f"*.{ext}"), ("All files", "*.*")],
        )
        if p:
            var.set(p)

    def _log(self, msg):
        """Append a line to the log widget (thread-safe)."""
        def _append():
            self.log_text.configure(state="normal")
            self.log_text.insert("end", msg + "\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")
        self.after(0, _append)

    def _set_running(self, is_running):
        self.after(0, lambda: self.run_btn.configure(
            state="disabled" if is_running else "normal",
            text="⏳ Running…" if is_running else "▶  Run Kriging",
        ))

    # ------------------------------------------------------------------
    # Collect params and run
    # ------------------------------------------------------------------
    def _on_run(self):
        params = self._collect_params()
        if params is None:
            return
        self._set_running(True)
        self._log("\n" + "=" * 55)
        self._log("Starting kriging run …")
        threading.Thread(
            target=run_kriging,
            args=(params, self._log, lambda: self._set_running(False)),
            daemon=True,
        ).start()
        # Switch to Log tab automatically
        for child in self.children.values():
            if isinstance(child, ttk.Notebook):
                child.select(4)
                break

    def _collect_params(self):
        """Validate and return params dict, or None if validation fails."""
        inp = self.input_var.get().strip()
        if not inp or not os.path.isfile(inp):
            messagebox.showerror("Input error", "Please select a valid input data file.")
            return None

        def _float_or_none(var):
            s = var.get().strip()
            return float(s) if s else None

        p = {
            "input_file"      : inp,
            "output_grid"     : self.grid_var.get().strip() or "output.grd",
            "output_png"      : self.png_var.get().strip()  or "section.png",
            "title"           : self.title_var.get().strip(),
            # grid
            "x_spacing"       : self.x_step_var.get(),
            "y_spacing"       : self.y_step_var.get(),
            "x_min"           : _float_or_none(self.x_min_var),
            "x_max"           : _float_or_none(self.x_max_var),
            "y_min"           : _float_or_none(self.y_min_var),
            "y_max"           : _float_or_none(self.y_max_var),
            # variogram
            "variogram_model" : self.vario_model_var.get(),
            "manual_variogram": self.manual_var.get(),
            "sill"            : self.sill_var.get(),
            "range_m"         : self.range_var.get(),
            "nugget"          : self.nugget_var.get(),
            "nlags"           : self.nlags_var.get(),
            "weight_lags"     : self.weight_var.get(),
            "aniso_scaling"   : self.aniso_scale_var.get(),
            "aniso_angle"     : self.aniso_angle_var.get(),
            # plot
            "vmin"            : _float_or_none(self.vmin_var),
            "vmax"            : _float_or_none(self.vmax_var),
            "x_tick"          : self.x_tick_var.get(),
            "y_tick"          : self.y_tick_var.get(),
            "fig_width"       : self.fig_w_var.get(),
            "fig_height"      : self.fig_h_var.get(),
            "dpi"             : self.dpi_var.get(),
            "aspect"          : self.aspect_var.get().strip() or "auto",
            "invert_y"        : self.invert_y_var.get(),
            "show_data_pts"   : self.show_pts_var.get(),
            "show_topo"       : self.show_topo_var.get(),
            "show_grid"       : self.show_grid_var.get(),
        }

        # Convert numeric-string aspect ("1.5") → float; keep "auto"/"equal" as str
        try:
            p["aspect"] = float(p["aspect"])
        except ValueError:
            pass

        return p


# ---------------------------------------------------------------------------
# CLI / headless mode  (python kriging_section.py --cli input.dat)
# ---------------------------------------------------------------------------

def cli_run():
    import argparse
    parser = argparse.ArgumentParser(description="Kriging seismic section (headless)")
    parser.add_argument("input",                                    help="Input data file")
    parser.add_argument("--grid",   default="output.grd",          help="Output grid file")
    parser.add_argument("--png",    default="section.png",         help="Output PNG file")
    parser.add_argument("--xstep", type=float, default=1.0,        help="X grid spacing (m)")
    parser.add_argument("--ystep", type=float, default=1.0,        help="Y grid spacing (m)")
    parser.add_argument("--model", default="spherical",            help="Variogram model")
    parser.add_argument("--sill",  type=float, default=None)
    parser.add_argument("--range", type=float, default=None,       dest="range_m")
    parser.add_argument("--nugget",type=float, default=None)
    parser.add_argument("--nlags", type=int,   default=20)
    parser.add_argument("--vmin",  type=float, default=None)
    parser.add_argument("--vmax",  type=float, default=None)
    parser.add_argument("--dpi",   type=int,   default=200)
    args = parser.parse_args(sys.argv[2:])

    manual = all(v is not None for v in [args.sill, args.range_m, args.nugget])
    params = {
        "input_file"      : args.input,
        "output_grid"     : args.grid,
        "output_png"      : args.png,
        "title"           : "Seismic Velocity Section",
        "x_spacing"       : args.xstep,
        "y_spacing"       : args.ystep,
        "x_min"           : None,
        "x_max"           : None,
        "y_min"           : None,
        "y_max"           : None,
        "variogram_model" : args.model,
        "manual_variogram": manual,
        "sill"            : args.sill   or 500000.0,
        "range_m"         : args.range_m or 50.0,
        "nugget"          : args.nugget  or 0.0,
        "nlags"           : args.nlags,
        "weight_lags"     : True,
        "aniso_scaling"   : 1.0,
        "aniso_angle"     : 0.0,
        "vmin"            : args.vmin,
        "vmax"            : args.vmax,
        "x_tick"          : 10.0,
        "y_tick"          : 10.0,
        "fig_width"       : 14.0,
        "fig_height"      : 8.0,
        "dpi"             : args.dpi,
        "aspect"          : "auto",
        "invert_y"        : False,
        "show_data_pts"   : False,
        "show_topo"       : True,
        "show_grid"       : True,
    }
    run_kriging(params, print, lambda: None)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        cli_run()
    else:
        app = KrigingGUI()
        app.mainloop()
