"""Post-process and plot the slab ITG of the drift-kinetic model.

Run as ``python pproc_slab_itg.py [sim_folder] [flags of params_slab_itg.py] [--window T0 T1] [--show]``; the flags
must be those of the run. The figures are written into ``<sim_folder>/results`` (``--show`` shows them instead):
the amplitude of the (k_y, k_z) mode projected on the eigenfunction of the reference with the fitted and the
reference growth, the sliding growth rate and frequency, the mode structure in x against the eigenfunction, the
field energy, and phi in the (x, y) plane at the first, middle and last saved time. The growth rate and frequency
are fitted on the linear window ``--window`` (default 2000-5000 / Omega_ci, before the saturation).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from struphy import Output
from struphy.models.tests.verification.dk_slab_itg_utils import fit_growth, project

SCRIPT_DIR = Path(__file__).resolve().parent

# The setup of the run (parsed from the same command line).
sys.path.insert(0, str(SCRIPT_DIR))
import params_slab_itg as params  # noqa: E402

DEFAULT_OUTPUT = Path(params.args.out_folder) / params.args.sim_folder
N_X, N_YZ = 33, 16


def saver(run, save_figs):
    """A function saving figures as ``<name>.png`` into ``<path_out>/results`` and closing them (``save_figs``)."""
    results_dir = Path(run.path_out) / "results"
    results_dir.mkdir(exist_ok=True)

    def save(figs):
        if save_figs:
            for name, fig in figs.items():
                fig.savefig(results_dir / f"{name}.png")
                plt.close(fig)

    return save


def mode_profiles(run):
    """The (k_y, k_z) Fourier coefficient of phi on N_X points in x at every saved time: (t, eta1, hat[t, x])."""
    e1 = np.linspace(0.0, 1.0, N_X)
    e23 = (np.arange(N_YZ) + 0.5) / N_YZ
    phase = np.exp(-2j * np.pi * (e23[:, None] + e23[None, :]))
    phi = run.evaluate("em_fields/phi", eta1=e1, eta2=e23, eta3=e23).transpose("t", "eta1", "eta2", "eta3")
    hat = np.einsum("txyz,yz->tx", np.asarray(phi.values), phase) / N_YZ**2
    return np.asarray(phi.t.values), e1, hat


def sliding(t, amp, width):
    """Growth rate and frequency of amp(t) ~ exp(-i omega t) from linear fits over sliding windows of ``width``."""
    centres = t[(t >= t[0] + width / 2) & (t <= t[-1] - width / 2)][::5]
    out = np.array([fit_growth(t, amp, (c - width / 2, c + width / 2)) for c in centres])
    return centres, out


def main(path_out=DEFAULT_OUTPUT, save_figs=True, window=(2000.0, 5000.0)):
    run = Output(path_out)
    snapshots = run.standard_snapshots()
    save = saver(run, save_figs)
    omega_ref = params.omega_ref

    t, e1, hat = mode_profiles(run)
    ref = params.reference.eigenfunction(params.Lx * e1)
    amp = np.array([project(h, ref) for h in hat])
    has_window = t[-1] >= window[1]
    omega = fit_growth(t, amp, window) if has_window else None
    if omega is not None:
        print(
            f"window {window[0]:g}-{window[1]:g}: omega = {omega.real:.3e} + {omega.imag:.3e} i "
            f"(reference {omega_ref.real:.3e} + {omega_ref.imag:.3e} i, gamma {omega.imag / omega_ref.imag - 1:+.1%})"
        )

    # growth of the projected mode, sliding growth rate and frequency
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(7, 8))
    la = np.log(np.abs(amp) / np.abs(amp[0]))
    axs[0].plot(t, la, label="projection on the eigenfunction")
    if omega is not None:
        m = (t >= window[0]) & (t <= window[1])
        axs[0].axvspan(*window, color="0.9")
        axs[0].plot(
            t[m],
            la[m][0] + omega_ref.imag * (t[m] - t[m][0]),
            "k--",
            label=rf"reference $\gamma$ = {omega_ref.imag:.2e}",
        )
    axs[0].set(ylabel=r"$\ln|\hat\phi| / |\hat\phi(0)|$")
    axs[0].legend()
    if t[-1] - t[0] > 1000:
        tc, w = sliding(t, amp, 500.0)
        axs[1].plot(tc, w.imag)
        axs[2].plot(tc, w.real)
    axs[1].axhline(omega_ref.imag, color="k", ls="--")
    axs[2].axhline(omega_ref.real, color="k", ls="--")
    axs[1].set(ylabel=r"$\gamma(t)\ [\Omega_{ci}]$")
    axs[2].set(ylabel=r"$\omega(t)\ [\Omega_{ci}]$", xlabel=r"$t\,\Omega_{ci}$")
    title = f"reference omega = {omega_ref.real:.2e} + {omega_ref.imag:.2e} i"
    if omega is not None:
        title = f"fit omega = {omega.real:.2e} + {omega.imag:.2e} i, " + title
    fig.suptitle(title, fontsize=9)
    save({"growth": fig})

    # mode structure in x in the linear phase against the eigenfunction
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    x = params.Lx * e1
    i0 = np.argmin(np.abs(x - params.Lx / 2))
    picks = [np.argmin(np.abs(t - tt)) for tt in (window[0], 0.5 * (window[0] + window[1]), window[1]) if tt <= t[-1]]
    for i in sorted(set(picks)):
        h = hat[i] / hat[i][np.argmax(np.abs(hat[i]))]
        axs[0].plot(x, np.abs(h), label=f"t = {t[i]:.0f}")
        axs[1].plot(x, np.angle(h * np.conj(h[i0]) / np.abs(h[i0])), label=f"t = {t[i]:.0f}")
    axs[0].plot(x, np.abs(ref), "k--", label="eigenfunction")
    axs[1].plot(x, np.angle(ref * np.conj(ref[i0])), "k--", label="eigenfunction")
    axs[0].set(xlabel=r"$x/\rho_i$", ylabel=r"$|\hat\phi(x)|$ (normalized)")
    axs[1].set(xlabel=r"$x/\rho_i$", ylabel="phase - phase(Lx/2)")
    axs[0].legend()
    save({"mode": fig})

    energy = run.evaluate("scalars", variables="en_phi")["en_phi"]
    fig, ax = plt.subplots()
    ax.plot(energy.t, energy)
    ax.set(xlabel=r"$t\,\Omega_{ci}$", yscale="log", title="Field energy en_phi")
    save({"en_phi": fig})

    # phi in the (x, y) plane at the first, middle and last saved time
    plane = run.evaluate("em_fields/phi", t=list(snapshots), eta3=0.0)
    grid = plane.plot(x="eta2", y="eta1", col="t")
    save({"phi_xy": grid.fig})

    if not save_figs:
        plt.show()


if __name__ == "__main__":
    # the flags of the run are parsed by params_slab_itg.py, the rest here
    _, other_flags = params.parser.parse_known_args()
    parser = argparse.ArgumentParser(description="Plot a saved simulation run.")
    parser.add_argument(
        "path_out",
        nargs="?",
        default=DEFAULT_OUTPUT,
        help="Simulation output folder (default: the output folder of the run flags, beside this script)",
    )
    parser.add_argument("--window", type=float, nargs=2, default=(2000.0, 5000.0), help="Linear fit window.")
    parser.add_argument("--show", action="store_true", help="Show the figures instead of saving them.")
    args = parser.parse_args(other_flags)
    main(args.path_out, save_figs=not args.show, window=tuple(args.window))
