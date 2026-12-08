"""Inertial Alfvén wave of a cold ion-electron plasma with the DriftKineticMaxwellTwoSpecies model, in the
quasi-neutral limit, with or without the regularization (`--alpha-par 1` or `--alpha-par 0`) and with the implicit or
explicit coupling step (`--algo explicit`, needs `--alpha-par > 0`)."""

import argparse
from pathlib import Path

# Command line options
# no -h here when imported by the pproc script, which has its own help
parser = argparse.ArgumentParser(add_help=__name__ == "__main__")
parser.add_argument(
    "--out-folder",
    default=str(Path(__file__).resolve().parent),
    help="Folder in which the output folder is created (default: beside this file).",
)
parser.add_argument(
    "--sim-folder", default=None, help="Name of the output folder (default: sim_alpha<alpha_par>_<algo>)."
)
parser.add_argument(
    "--alpha-par",
    type=float,
    default=0.0,
    help="Parallel polarization alpha_par (0: unregularized quasi-neutral limit, 1: isotropic polarization).",
)
parser.add_argument(
    "--algo", default="implicit", choices=("implicit", "explicit"), help="Time stepping of the coupling step."
)
parser.add_argument("--dt", type=float, default=0.25, help="Time step.")
parser.add_argument("--tend", type=float, default=40.0, help="End time.")
parser.add_argument(
    "--test-run",
    action="store_true",
    help="Few markers and three saved time steps, for the tests (test_examples.py).",
)
args, _ = parser.parse_known_args()
if args.sim_folder is None:
    args.sim_folder = f"sim_alpha{args.alpha_par:g}_{args.algo}"
if args.test_run:
    args.tend = 2 * args.dt

name = "Inertial Alfven wave of an ion-electron plasma in the drift-kinetic Maxwell model"

description = f"""
Shear (inertial) Alfven wave in a cold plasma of drift-kinetic ions and electrons with the
DriftKineticMaxwellTwoSpecies model, in the quasi-neutral limit (no displacement current), in a periodic slab with
the uniform field B0 = e_z. Here alpha_par = {args.alpha_par:g}, coupling step "{args.algo}".

Physics. Both species are guiding centers (PIC, Particles5D), coupled to Maxwell's equations by one
DriftKineticMaxwellCoupling step. Ampere's law in the quasi-neutral limit reads
    chi n0 / |B0|^2 (dE_perp/dt + alpha_par dE_par/dt b0) = curl B - sum_s c2_s J_s,
with chi = sum_s (epsilon_s kappa_s)^2 and c2_s = epsilon_s kappa_s^2 (proportional to q_s n_s: the E x B currents of
ions and electrons cancel). The parallel force of species s has c3_s = 1 / epsilon_s. For a cold plasma and
k = (kx, 0, kz), the shear mode (E_x, E_z, B_y) obeys, for alpha_par = 0,
    omega^2 = (1 / chi) kz^2 / (1 + kx^2 / P),   P = sum_s c2_s c3_s n0,
where P is dominated by the electrons (electron inertia, inertial length 1 / sqrt(P)). For alpha_par = 0, E_par has
no evolution equation (a constraint, the coupling step projects the initial state onto it); alpha_par > 0
regularizes it, adds a parallel oscillation near omega^2 = (P + kx^2) / (chi alpha_par) and allows the explicit
(Stormer-Verlet) coupling step.

Setup. Ions epsilon = 0.5, lam = 2, kappa = 6; electrons with the mass ratio 25 (epsilon_e = -0.02, kappa_e = 30):
chi = 9.36, P = 936, c2_i = -c2_e = 18. Box 1 x 1 x 4 with 8 x 1 x 8 cells and cubic splines in x and z, kx = 2 pi,
kz = pi / 2; cold guiding centers (vth = 1e-6, full-f weights, 50 markers per cell and species), initial
B_y = 1e-2 sin(kx x + kz z). Time step dt = {args.dt:g} up to t = {args.tend:g} (the explicit step needs
dt < 2 / omega_reg ~ 0.2 for alpha_par = 1), Lie-Trotter splitting with the guiding-center pushers of both species.

Expected result. Analytical shear frequency omega = 0.5029 (alpha_par = 0), lower by 5e-5 for alpha_par = 1
(regularization mode at omega = 10.2); with the ions alone (and their E x B current, which no longer cancels) it would
be 0.264. The pproc fits omega to the magnetic energy and compares; the
verification test test_verif_DriftKineticMaxwellTwoSpecies.py checks the same setup to 2 %. The total energy en_tot
is conserved by the implicit step up to the solver tolerance (cold plasma, uniform B0), by the explicit one up to
O(dt^2).

References:
- A. J. Brizard and T. S. Hahm, "Foundations of nonlinear gyrokinetic theory", Rev. Mod. Phys. 79, 421 (2007).
"""

# ------------------
# Import Struphy API
# ------------------

import logging

from struphy import (
    BaseUnits,
    DerhamOptions,
    EnvironmentOptions,
    LoadingParameters,
    SavingParameters,
    Simulation,
    Time,
    WeightsParameters,
    domains,
    equils,
    grids,
    maxwellians,
    perturbations,
    set_logging_level,
)

set_logging_level(logging.WARNING)

# ---------------------
# Instance of the model
# ---------------------

from struphy.models import DriftKineticMaxwellTwoSpecies

EPSILON, LAM, KAPPA = 0.5, 2.0, 6.0
MASS_RATIO = 25.0
LX, LZ = 1.0, 4.0
VTH = 1e-6

model = DriftKineticMaxwellTwoSpecies(
    base_units=BaseUnits(kBT=1.0),
    epsilon=EPSILON,
    lam=LAM,
    kappa=KAPPA,
    mass_number_e=1.0 / MASS_RATIO,
    epsilon_e=-EPSILON / MASS_RATIO,
    lam_e=-LAM * MASS_RATIO,
    kappa_e=KAPPA * MASS_RATIO**0.5,
)

model.em_fields.e_field.save_data = True
model.em_fields.b_field.save_data = True
model.kinetic_ions.var.save_data = False
model.kinetic_electrons.var.save_data = False

# --------------------------
# Instance of the simulation
# --------------------------

env = EnvironmentOptions(out_folders=args.out_folder, sim_folder=args.sim_folder)
time_opts = Time(dt=args.dt, Tend=args.tend, split_algo="LieTrotter")
domain = domains.Cuboid(r1=LX, r2=1.0, r3=LZ)
equil = equils.HomogenSlab(B0z=1.0)
grid = grids.TensorProductGrid(num_elements=(8, 1, 8))
derham_opts = DerhamOptions(degree=(3, 1, 3))

sim = Simulation(
    model=model,
    name=name,
    description=description,
    params_path=__file__,
    env=env,
    time_opts=time_opts,
    domain=domain,
    equil=equil,
    grid=grid,
    derham_opts=derham_opts,
)

# -------------------
# Particle parameters
# -------------------

for species, seed in ((model.kinetic_ions, 1234), (model.kinetic_electrons, 4321)):
    species.set_markers(
        loading_params=LoadingParameters(
            ppc=5 if args.test_run else 50,
            moments=(0.0, 0.0, VTH, VTH),
            B0=1.0,
            seed=seed,
        ),
        weights_params=WeightsParameters(control_variate=False),
        saving_params=SavingParameters(n_markers=0),
    )

# ------------------
# Propagator options
# ------------------

prop = model.propagators.coupling
# the E x B current (cancelling between the species) needs a general solver, and matrix_free for the explicit step
prop.options = prop.Options(lam=0.0, alpha_par=args.alpha_par, algo=args.algo, matrix_free=True)
for push in ("push_parallel", "push_parallel_e"):
    getattr(model.propagators, push).options = getattr(model.propagators, push).Options()
# with the electric field (not a potential) only the explicit E* x b0 push is consistent
for push in ("push_bxe", "push_bxe_e"):
    getattr(model.propagators, push).options = getattr(model.propagators, push).Options(algo="explicit")

# ------------------
# Initial conditions
# ------------------

cold = dict(n=(1.0, None), vth_para=(VTH, None), vth_perp=(VTH, None), B0=1.0)
model.kinetic_ions.var.add_background(maxwellians.GyroMaxwellian2D(**cold))
model.kinetic_electrons.var.add_background(maxwellians.GyroMaxwellian2D(**cold))
model.em_fields.b_field.add_perturbation(
    perturbations.ModesSin(ls=(1,), ns=(1,), given_in_basis="2", comp=1, amps=(1e-2,))
)

if __name__ == "__main__":
    # post-processing and plots: pproc_inertial_alfven_wave.py
    sim.run()
