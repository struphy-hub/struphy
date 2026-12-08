"""Post-process the omega_H mode example: frequency of the potential from en_phi, compared with the analytic value.

Run as ``python pproc_omega_h_mode.py [--alpha-par A]`` (same flags as the params file) or with the path of the
output folder. Writes ``energies.png`` into ``<sim_folder>/results`` and prints the fitted frequency.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from struphy import Output

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from params_omega_h_mode import EPSILON, LX, LZ, MASS_RATIO, args  # noqa: E402

DEFAULT_OUTPUT = Path(args.out_folder) / args.sim_folder


def omega_exact(alpha_par):
    """omega^2 = kz^2 (1 + M) / (epsilon_i^2 P (kx^2 + alpha_par kz^2)), P = 1 + 1/M."""
    kx, kz = 2 * np.pi / LX, 2 * np.pi / LZ
    pol = 1.0 + 1.0 / MASS_RATIO
    return np.sqrt(kz**2 * (1.0 + MASS_RATIO) / (EPSILON**2 * pol * (kx**2 + alpha_par * kz**2)))


def main(path_out=DEFAULT_OUTPUT):
    out = Output(path_out)
    scalars = out.scalars
    t = scalars["en_phi"].t.values
    en_phi = scalars["en_phi"].values

    results_dir = Path(path_out) / "results"
    results_dir.mkdir(exist_ok=True)

    w_exact = omega_exact(args.alpha_par)
    omega = None
    if len(t) > 10:
        # en_phi ~ cos^2(omega t) = (1 + cos(2 omega t)) / 2
        popt, _ = curve_fit(
            lambda t, a, b, c, w: a * np.cos(2 * w * t) + b * np.sin(2 * w * t) + c,
            t,
            en_phi / en_phi[0],
            p0=(0.5, 0.0, 0.5, w_exact),
        )
        omega = abs(popt[3])
        print(f"fitted omega = {omega:.4f}, analytical omega = {w_exact:.4f} (rel. error {omega / w_exact - 1:.2%})")
    else:
        print("Too few saved time steps for a frequency fit.")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t, en_phi / en_phi[0], label="en_phi / en_phi(0)")
    ax.plot(t, np.cos(w_exact * t) ** 2, "r:", label=f"cos^2, omega = {w_exact:.4f}")
    ax.set_xlabel("t")
    ax.legend()
    ax.set_title(f"omega_H mode, {out.path_out.name}")
    fig.tight_layout()
    fig.savefig(results_dir / "energies.png")
    plt.close(fig)


if __name__ == "__main__":
    pproc_parser = argparse.ArgumentParser(description="Post-process a saved simulation run.")
    pproc_parser.add_argument("path_out", nargs="?", default=DEFAULT_OUTPUT, help="Output folder of the run.")
    pproc_args, _ = pproc_parser.parse_known_args()
    main(pproc_args.path_out)
