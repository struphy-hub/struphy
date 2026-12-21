"""omega_H mode of a cold ion-electron plasma with the DriftKineticAmpereTwoSpecies model, with the
regularized quasi-neutrality operator (`--alpha-par`, default 16)."""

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
parser.add_argument("--sim-folder", default=None, help="Name of the output folder (default: sim_alpha<alpha_par>).")
parser.add_argument(
    "--alpha-par",
    type=float,
    default=4.0,
    help="Parallel polarization alpha_par of the coupling (0: standard model, a constraint for E_par).",
)
parser.add_argument(
    "--algo",
    choices=("implicit", "explicit"),
    default="implicit",
    help="Coupling step: Crank-Nicolson (any alpha_par) or Stoermer-Verlet (alpha_par > 0).",
)
parser.add_argument("--dt", type=float, default=0.02, help="Time step.")
parser.add_argument("--tend", type=float, default=6.0, help="End time.")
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

name = "omega_H mode of an ion-electron plasma in electrostatic drift kinetics"

description = f"""
omega_H mode in a cold plasma of drift-kinetic ions and electrons with the DriftKineticAmpereTwoSpecies
model, in a periodic slab with the uniform field B0 = e_z. Here alpha_par = {args.alpha_par:g}.

Physics. The electrons are accelerated along B0 by the parallel electric field E = -grad phi; the potential is
evolved by Ampère's law tested with gradients (the time derivative of the quasi-neutrality equation, which holds at
t = 0), with the polarization P n0 / |B0|^2 (P = 1 + m_e / m_i), regularized by alpha_par:
    div(P n0/|B0|^2 (d_t E_perp + alpha_par d_t E_par b0) + J_i + J_e) = 0   (quasi-neutral limit, lam = 0).
For k = (kx, 0, kz) and cold species,
    omega^2 = kz^2 (1 + M) / (epsilon_i^2 P (kx^2 + alpha_par kz^2)),   M = m_i / m_e,
the omega_H mode omega_LH kz / kx for alpha_par = 0, which is unbounded as kx -> 0: the electrostatic form of the
parallel constraint of the quasi-neutral limit. The regularization bounds it by
omega_max = sqrt((1 + M) / (epsilon_i^2 P alpha_par)), which sets the stability limit of explicit time stepping.

Setup. epsilon_i = 0.5, mass ratio M = 25 (epsilon_e = -0.02), box 1 x 1 x 4 with 8 x 1 x 8 cells and cubic
splines in x and z, kx = 2 pi, kz = pi / 2; cold guiding centers (vth = 1e-6, full-f weights, 50 markers per cell
and species, loaded with the same seed so that the charge noise cancels), ion density perturbation
1e-2 cos(kx x + kz z). Coupling step {args.algo} (Crank-Nicolson or Stoermer-Verlet in weak gradient form),
Lie-Trotter splitting, dt = {args.dt:g} up to t = {args.tend:g}.

Expected result. omega = 2.236 (alpha_par = 4, -0.7 % with both coupling steps), 1.768 (alpha_par = 16) and 2.5
(alpha_par = 0, the omega_H mode itself, -0.6 %): the implicit coupling is stable for any dt, also for
alpha_par = 0, where the quasi-neutrality formulation with explicit pushers (DriftKineticElectrostaticTwoSpecies,
time_stepping="frozen") is unstable.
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

from struphy.models import DriftKineticAmpereTwoSpecies

EPSILON = 0.5
MASS_RATIO = 25.0
LX, LZ = 1.0, 4.0
VTH = 1e-6

model = DriftKineticAmpereTwoSpecies(
    base_units=BaseUnits(kBT=1.0),
    epsilon=EPSILON,
    mass_number=1.0,
    kappa=1.0,
    mass_number_e=1.0 / MASS_RATIO,
    epsilon_e=-EPSILON / MASS_RATIO,
    kappa_e=MASS_RATIO**0.5,
)

model.em_fields.phi.save_data = True
model.em_fields.e_field.save_data = False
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

for species in (model.kinetic_ions, model.kinetic_electrons):
    # the same seed for both species: identical marker positions, the charge noise cancels
    species.set_markers(
        loading_params=LoadingParameters(
            ppc=5 if args.test_run else 50,
            moments=(0.0, 0.0, VTH, VTH),
            B0=1.0,
            seed=1234,
        ),
        weights_params=WeightsParameters(control_variate=False),
        saving_params=SavingParameters(n_markers=0),
    )

# ------------------
# Propagator options
# ------------------

model.propagators.coupling.options = model.propagators.coupling.Options(
    lam=0.0, alpha_par=args.alpha_par, algo=args.algo, matrix_free=True
)
# the E x B drift with e_field; the parallel force only in the coupling step (no field in push_parallel)
for push in ("push_bxe", "push_bxe_e"):
    getattr(model.propagators, push).options = getattr(model.propagators, push).Options(algo="explicit")

# ------------------
# Initial conditions
# ------------------

cold = dict(vth_para=(VTH, None), vth_perp=(VTH, None), B0=1.0)
model.kinetic_ions.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
model.kinetic_ions.var.add_initial_condition(
    maxwellians.GyroMaxwellian2D(n=(1.0, perturbations.ModesCos(ls=(1,), ns=(1,), amps=(1e-2,))), **cold)
)
model.kinetic_electrons.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
model.kinetic_electrons.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))

if __name__ == "__main__":
    # post-processing and plots: pproc_omega_h_mode.py
    sim.run()
