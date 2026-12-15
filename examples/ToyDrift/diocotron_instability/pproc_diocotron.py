"""Post-process and plot the diocotron instability.

Run as ``python pproc_diocotron.py [sim_1 sim_2 ...] [flags of params_diocotron.py] [--show]`` to compare several
runs; with more than one folder only the growth-rate comparison is made. The figures are written into
``<sim_folder>/results`` of the (first) run, where the profiling packaging picks them up and uploads them with the
run (``--show`` shows them instead): the azimuthal Fourier modes of phi with the fitted growth rate of the l = 4
mode, the electrostatic energy, the equilibrium profiles, the standard
plots of the examples (slices in the physical planes and 3D views of phi) and the snapshots of the products below
at the first, middle and last saved time, and the marker trajectories.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import xarray as xr
from matplotlib import pyplot as plt

from struphy import Output
from struphy.post_processing.plot_3d import plot_field_3d
from struphy.post_processing.slices import plot_physical_slices

SCRIPT_DIR = Path(__file__).resolve().parent

# evaluation points per cell of the VTK files, i.e. the resolution of the 3D plots
CELLDIVIDE = 2

# The flags of the run are parsed by params_diocotron.py (imported from the same command line).
sys.path.insert(0, str(SCRIPT_DIR))
import params_diocotron as params  # noqa: E402

DEFAULT_OUTPUT = Path(params.args.out_folder) / params.args.sim_folder

# Growth rate: exponential fit of the amplitude of the azimuthal Fourier mode MODE of phi on the circle r = FIT_RADIUS,
# in the linear phase FIT_WINDOW (Struphy time units). Linear theory (step profile, walls at r = 1 and 10): 0.192.
# (en_phi is not suited for the fit: it contains the constant energy of the equilibrium field and a term linear in
# the perturbation.)
MODE = 4
FIT_RADIUS = 4.5
FIT_WINDOW = (15.0, 35.0)
GAMMA_THEORY = 0.192
N_THETA = 128

SHOW_EQUIL_PROFILE = True

# products shown at the standard snapshots in the physical XY plane
SNAPSHOTS = [
    ("kinetic_ions", "e1_e2_density", "f"),
    ("kinetic_ions", "e1_e2_density", "delta_f"),
    ("em_fields", "phi_xyz"),
]


def product(run, parts):
    """Look up a saved product such as ``("kinetic_ions", "e1_e2_density", "f")`` via evaluate()."""
    species, *rest = parts
    if len(rest) == 1:
        return run.evaluate("/".join(parts))
    return run.evaluate(f"{species}/{rest[-1]}", dataset="/".join(rest))


def plot_equilibrium(path_out):
    """Radial equilibrium profiles from the geometry written at the start of the run."""
    equilibrium = pv.read(str(Path(path_out) / "geometry.vts"))
    shape = equilibrium.dimensions
    grid = np.reshape(equilibrium.points, shape + (3,))
    radius = np.sqrt(grid[..., 0] ** 2 + grid[..., 1] ** 2)[0, 0]
    pressure = np.reshape(equilibrium.point_data["p0"], shape)[0, 0]
    fig, ax = plt.subplots()
    ax.plot(radius, pressure, label=r"$p_0$")
    if "n0" in equilibrium.point_data:
        density = np.reshape(equilibrium.point_data["n0"], shape)[0, 0]
        ax.plot(radius, density, label=r"$n_0$")
        ax.plot(radius, pressure / density, label=r"$T_0$")
    ax.set(xlabel=r"$R$", title="Radial equilibrium profiles")
    ax.legend()
    return fig, ax


def fit_growth(series, window=(None, None)):
    """Fit ``exp(rate * t + intercept)`` to the positive samples inside ``window``."""
    time, values = series.t.values, series.values
    lo = time[0] if window[0] is None else window[0]
    hi = time[-1] if window[1] is None else window[1]
    mask = (time >= lo) & (time <= hi) & np.isfinite(values) & (values > 0)
    if np.count_nonzero(mask) < 2:
        return None
    rate, intercept = np.polyfit(time[mask], np.log(values[mask]), 1)
    return rate, intercept, time[mask]


def phi_modes(run):
    """Amplitudes |rfft(phi)| / N_THETA (half the cosine amplitude for l >= 1) of the azimuthal Fourier modes of phi on
    the circle r = FIT_RADIUS (z = 0), shape (time, mode)."""
    a1, a2 = run.domain.params["a1"], run.domain.params["a2"]
    eta2 = np.linspace(0.0, 1.0, N_THETA, endpoint=False)
    phi = run.evaluate("em_fields/phi", eta1=[(FIT_RADIUS - a1) / (a2 - a1)], eta2=eta2, eta3=[0.0])
    values = phi.values[:, 0, :, 0]
    return phi.t.values, np.abs(np.fft.rfft(values, axis=-1)) / N_THETA


def main(paths=(DEFAULT_OUTPUT,), save_figs=True):
    runs = [Output(path) for path in paths]
    run = runs[0]
    snapshots = run.standard_snapshots()
    # VTK files (for the 3D views) of the standard snapshots only; the other runs only give their scalars
    run.pproc(physical=True, create_vtk=True, celldivide=CELLDIVIDE, vtk_steps=snapshots)

    # The profiling packaging picks these files up from here and uploads them with the run.
    results_dir = run.path_out / "results"
    results_dir.mkdir(exist_ok=True)

    def save(figs):
        """Save the figures as ``<name>.png`` into the results folder and close them, or keep them for plt.show()."""
        if save_figs:
            for name, fig in figs.items():
                fig.savefig(results_dir / f"{name}.png")
                plt.close(fig)

    # growth rate of the mode MODE of phi, one curve per run (all modes l = 1..6 for a single run)
    fig, ax = plt.subplots()
    for each in runs:
        time, modes = phi_modes(each)
        modes_shown = range(1, min(7, modes.shape[1])) if len(runs) == 1 else [MODE]
        for mode in modes_shown:
            label = f"l = {mode}" if len(runs) == 1 else each.path_out.name
            (line,) = ax.plot(time, modes[:, mode], label=label, lw=2.0 if mode == MODE else 1.0)
            if mode != MODE:
                continue
            series = xr.DataArray(modes[:, mode], coords={"t": time}, dims="t")
            result = fit_growth(series, FIT_WINDOW)
            if result is not None:
                rate, intercept, fit_time = result
                ax.plot(
                    fit_time,
                    np.exp(rate * fit_time + intercept),
                    "--",
                    color="k" if len(runs) == 1 else line.get_color(),
                    label=f"fit: gamma = {rate:.4f}",
                )
            print(
                f"{each.path_out.name}: growth rate of the l = {MODE} mode of phi at r = {FIT_RADIUS} = "
                f"{None if result is None else result[0]} (linear theory {GAMMA_THEORY})"
            )
    ax.set(xlabel="time", yscale="log", title=rf"$|\hat\phi_l|$ at $r = {FIT_RADIUS}$")
    ax.legend(fontsize=8)
    save({"phi_modes": fig})

    # electrostatic energy (including the constant energy of the equilibrium field), one curve per run; the first
    # value (t = 0) is skipped, it is 0 (not computed before the first time step)
    fig, ax = plt.subplots()
    for each in runs:
        series = each.evaluate("scalars", variables="en_phi")["en_phi"]
        ax.plot(series.t[1:], series[1:], label=each.path_out.name)
    ax.set(xlabel="time", title="Electrostatic energy en_phi")
    ax.legend()
    save({"en_phi": fig})

    if len(runs) == 1:
        if SHOW_EQUIL_PROFILE:
            save({"equilibrium": plot_equilibrium(run.path_out)[0]})

        # at the first, middle and last saved time, e.g. phi_slices_xy_t1.5.png and phi_3d_t1.5.png
        for n in snapshots:
            t = float(run.time[n])
            figs = {}
            for path in SNAPSHOTS:
                snapshot = product(run, path).isel(t=n)
                if "eta3" in snapshot.dims:
                    snapshot = snapshot.isel(eta3=0)
                fig, ax = plt.subplots()
                snapshot.plot(x="X", y="Y", ax=ax)
                ax.set(aspect="equal", title=f"{'/'.join(path)}, t = {t:.3g}")
                figs[f"{'_'.join(path)}_t{t:.6g}"] = fig
            field = ("phi", f"phi at t = {t:.3g}", "em_fields/phi", n, None, None)
            slices = plot_physical_slices(run, run.domain, run.grid.num_elements, [field], components=True)
            figs.update({f"{name}_t{t:.6g}": fig for name, fig in slices.items()})
            save(figs)
            plot_field_3d(run.path_out, "phi", snapshot=n, filename=results_dir / f"phi_3d_t{t:.6g}.png")

        orbits = run.evaluate("kinetic_ions/orbits").isel(marker=slice(0, 1000))
        fig, ax = plt.subplots()
        ax.plot(orbits.x, orbits.y, lw=0.5)
        ax.set(xlabel="$x$", ylabel="$y$", title="Marker trajectories", aspect="equal")
        save({"orbits": fig})

    if not save_figs:
        plt.show()


if __name__ == "__main__":
    # the flags of the run are parsed by params_diocotron.py, the rest here
    _, other_flags = params.parser.parse_known_args()
    parser = argparse.ArgumentParser(description="Plot saved simulation runs.")
    parser.add_argument(
        "paths",
        nargs="*",
        default=[DEFAULT_OUTPUT],
        help="Simulation output folders (default: the output folder of the run flags, sim_1 beside this script)",
    )
    parser.add_argument("--show", action="store_true", help="Show the figures instead of saving them.")
    # the figures are saved by default; the flag is still passed by submit_diocotron_instability.py
    parser.add_argument("--save-results", action="store_true", help="Save the figures (the default).")
    args = parser.parse_args(other_flags)
    main(args.paths, save_figs=not args.show)
