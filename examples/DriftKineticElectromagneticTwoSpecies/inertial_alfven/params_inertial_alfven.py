"""Inertial Alfvén wave of a cold ion-electron plasma with the DriftKineticElectromagneticTwoSpecies model
(potentials phi and A_par, mixed variables with pullback, explicit RK4). `--kappa` sets beta, `--alpha-par` the
regularization of the quasi-neutrality operator."""

import argparse
from pathlib import Path

# Command line options
# no -h here when imported by a pproc script, which has its own help
parser = argparse.ArgumentParser(add_help=__name__ == "__main__")
parser.add_argument(
    "--out-folder",
    default=str(Path(__file__).resolve().parent),
    help="Folder in which the output folder is created (default: beside this file).",
)
parser.add_argument("--sim-folder", default=None, help="Name of the output folder (default: sim_kappa<kappa>).")
parser.add_argument(
    "--kappa",
    type=float,
    default=6.0,
    help="Normalized ion plasma frequency kappa_i; epsilon_i^2 kappa_i^2 = beta_i / 2 (small kappa: omega_H mode).",
)
parser.add_argument(
    "--alpha-par",
    type=float,
    default=1.0,
    help="Parallel polarization alpha_par of the quasi-neutrality operator (0: standard, singular for k_perp = 0).",
)
parser.add_argument(
    "--time-stepping",
    choices=("rk4", "split"),
    default="rk4",
    help="Time discretization: explicit RK4 for all unknowns, or first-order operator splitting (needs alpha_par > 0).",
)
parser.add_argument("--dt", type=float, default=0.05, help="Time step.")
parser.add_argument("--tend", type=float, default=30.0, help="End time.")
parser.add_argument(
    "--test-run",
    action="store_true",
    help="Few markers and three saved time steps, for the tests (test_examples.py).",
)
args, _ = parser.parse_known_args()
if args.sim_folder is None:
    args.sim_folder = f"sim_kappa{args.kappa:g}"
if args.test_run:
    args.tend = 2 * args.dt

name = "Inertial Alfvén wave of an ion-electron plasma in electromagnetic drift kinetics (phi, A_par)"

description = f"""
Inertial Alfvén wave in a cold plasma of drift-kinetic ions and electrons with the
DriftKineticElectromagneticTwoSpecies model, in a periodic slab with the uniform field B0 = e_z. Here
kappa_i = {args.kappa:g}, alpha_par = {args.alpha_par:g}.

Physics. The electrons carry the parallel current of the wave. The potentials solve the quasi-neutrality equation
    -div(P n0/|B0|^2 (grad_perp phi + alpha_par grad_par phi)) = (n_i - n_e) / epsilon_i,   P = 1 + m_e / m_i,
and the parallel Ampère law -div grad_perp A_par = epsilon_i kappa_i^2 (j_i - j_e). For k = (kx, 0, kz) and cold
species,
    omega^2 = S kz^2 / (epsilon_i^2 P (kx^2 + alpha_par kz^2) (1 + kappa_i^2 S / kx^2)),   S = 1 + m_i / m_e,
the shear Alfvén wave kz v_A / sqrt(P) for kappa_i^2 S >> kx^2 (v_A = 1 / (epsilon_i kappa_i) in units of the ion
thermal speed), with the inertial correction 1 / (1 + kx^2 d_e^2), d_e^2 = 1 / (kappa_i^2 S), and the electrostatic
omega_H mode for kappa_i -> 0.

Setup. epsilon_i = 0.5, mass ratio 25 (epsilon_e = -0.02), box 1 x 1 x 4 with 8 x 1 x 8 cells and cubic splines in
x and z, kx = 2 pi, kz = pi / 2; cold guiding centers (vth = 1e-6, full-f weights, 50 markers per cell and species,
loaded with the same seed so that the charge noise cancels), ion density perturbation 1e-2 cos(kx x + kz z).
Explicit RK4 (one propagator), dt = {args.dt:g} up to t = {args.tend:g}.

Expected result. omega = 0.488 for kappa_i = 6 and 2.417 for kappa_i = 0.1 (alpha_par = 1), see the verification
test test_verif_DriftKineticElectromagneticTwoSpecies.py; en_phi ~ cos^2(omega t), and the total energy is conserved
up to the RK4 error and the noise.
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

from struphy.models import DriftKineticElectromagneticTwoSpecies

EPSILON = 0.5
MASS_RATIO = 25.0
LX, LZ = 1.0, 4.0
VTH = 1e-6

model = DriftKineticElectromagneticTwoSpecies(
    base_units=BaseUnits(kBT=1.0),
    epsilon=EPSILON,
    kappa=args.kappa,
    mass_number=1.0,
    mass_number_e=1.0 / MASS_RATIO,
    epsilon_e=-EPSILON / MASS_RATIO,
    time_stepping=args.time_stepping,
)

model.em_fields.phi.save_data = True
model.em_fields.a_par.save_data = True
model.kinetic_ions.var.save_data = False
model.kinetic_electrons.var.save_data = False

# --------------------------
# Instance of the simulation
# --------------------------

env = EnvironmentOptions(out_folders=args.out_folder, sim_folder=args.sim_folder)
time_opts = Time(dt=args.dt, Tend=args.tend)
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

props = model.propagators
if args.time_stepping == "rk4":
    props.pullback.options = props.pullback.Options(alpha_par=args.alpha_par)
else:
    props.gc_poisson.options = props.gc_poisson.Options(which_geometry=None, alpha_par=args.alpha_par)
    for push in (props.push_bxe, props.push_bxe_e, props.push_parallel, props.push_parallel_e):
        push.options = push.Options(algo="explicit")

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
    sim.run()
