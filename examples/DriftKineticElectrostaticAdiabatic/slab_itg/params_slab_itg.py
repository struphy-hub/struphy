"""Slab ion-temperature-gradient (ITG) instability with drift-kinetic ions and adiabatic electrons
(DriftKineticElectrostaticAdiabatic), from the linear phase into saturation, compared with the global linear
eigenvalue problem of the model."""

# -----------------------------
# Description of the simulation
# -----------------------------

name = "Slab ITG (DriftKineticElectrostaticAdiabatic)"
description = """
Ion-temperature-gradient (ITG) instability in a slab with drift-kinetic (guiding-center, 5D) ions and adiabatic
electrons (DriftKineticElectrostaticAdiabatic): a small eigenmode seed grows exponentially at the rate of the linear
eigenvalue problem and saturates.

Physics. Drift-kinetic ions in a uniform magnetic field B0 = e_z with density and temperature profiles n(x), T(x)
(T_e = T_i) between two walls. The guiding-center Maxwellian n(x) M_T(x) is an exact equilibrium. A perturbation
phi(x) exp(i (k_y y + k_z z - omega t)) moves the ions across the gradients by its E x B drift and accelerates them
along B0; with eta = L_n/L_T above a threshold, the temperature gradient feeds the mode (slab ITG). Without
magnetic drifts and FLR, the linearized drift-kinetic equation is local in x and quasi-neutrality becomes an ODE
in x, solved by struphy.models.tests.verification.dk_slab_itg_utils.SlabITGEigen (global eigenvalue problem,
exact for the linearized model).

Setup. Walls at x = 0 and Lx = 20 rho_i (phi = 0, markers removed), periodic in y and z with one wavelength of the
mode each, k_y rho_i = 0.3, k_par rho_i = 3.5e-3 (near the maximum growth), epsilon = 1 (lengths in rho_i, times
in 1/Omega_ci). Profiles ln n = g(x), ln T = eta g(x) with g = -(w/L_n) tanh((x - Lx/2)/w), rho_i/L_n = 0.05,
eta = 3.14, w = Lx/4. Grid 16 x 4 x 8 cubic elements (4 elements per wavelength in y, enough for B0 = e_z; periodic
directions need at least degree + 1 elements; a B0 tilted against the grid needs more, since
k_par = k_y sin(th) + k_z cos(th) is then a near cancellation), 100
markers per cell (Sobol), control variate, time step dt = 2, time stepping "frozen" (explicit pushers; --time-stepping
split or rk4 for the energy-conserving schemes).

Seed. The initial density perturbation is the eigenfunction of the reference with a relative amplitude of 1e-5.
The weak-gradient ITG saturates at e phi/T of order gamma/(k_x k_y rho_i^2), about 1e-2 here: a seed of 1e-2 starts
the mode at saturation and no linear growth is seen. Growth-rate runs must start with a small seed.

Expected result. Reference omega = -2.00e-3 + 1.21e-3 i Omega_ci (ion diamagnetic direction). After a transient
(t < 1000; it beats with a weakly damped drift wave of the electron direction) the projection of phi on the
eigenfunction grows over about e^5 near the reference (measured on 4 ranks, fit 2000-5000: omega_r -2 %,
gamma +12 %), saturates near t = 7500 and stays saturated until Tend = 12000. Runtime about 50 min on 4 cores. (With 3 elements in y, i.e. as many as the spline degree, the projections in the
periodic y direction were wrong: |B0| was projected as 1.2, the parallel motion of the guiding centers was 5/6 too
slow and the frequency about 30 % too low; such grids are now rejected.)

References:
- B. Coppi, M. N. Rosenbluth and R. Z. Sagdeev, "Instabilities due to temperature gradients in complex magnetic
  field configurations", Phys. Fluids 10, 582 (1967).
- W. Horton, "Drift waves and transport", Rev. Mod. Phys. 71, 735 (1999).
"""

import argparse
from pathlib import Path

# Command line options
# `--out-folder` and `--sim-folder` set the output folder; `--num-elements` the grid.
# `--test-run` selects a small grid, few markers and a short run (three saved time steps) for the tests
# (test_examples.py). Unknown flags are ignored so that a driver can forward other parameters as well.
# no -h here when imported by the pproc script, which has its own help
parser = argparse.ArgumentParser(add_help=__name__ == "__main__")
parser.add_argument(
    "--out-folder",
    default=str(Path(__file__).resolve().parent),
    help="Folder in which the output folder is created (default: beside this file).",
)
parser.add_argument("--sim-folder", default="sim_1", help="Name of the output folder.")
parser.add_argument("--num-elements", type=int, nargs=3, default=[16, 4, 8], help="Number of elements per direction.")
parser.add_argument("--ppc", type=int, default=100, help="Markers per cell.")
parser.add_argument(
    "--time-stepping", default="frozen", choices=("frozen", "split", "rk4"), help="Time stepping of the model."
)
parser.add_argument("--tend", type=float, default=12000.0, help="End time (1/Omega_ci).")
parser.add_argument("--save-step", type=int, default=5, help="Save phi every save_step time steps (videos: 1 or 2).")
parser.add_argument(
    "--test-run",
    action="store_true",
    help="Small resolution (num_elements = [8, 4, 4]), few markers and three saved time steps, for the tests "
    "(test_examples.py).",
)
args, _ = parser.parse_known_args()
if args.test_run:
    args.num_elements = [8, 4, 4]
    args.ppc = 5

import logging

from struphy import set_logging_level

set_logging_level(logging.INFO)

import numpy as np  # the reference and the callables below are NumPy (CPU)

from struphy import (
    BaseUnits,
    BoundaryParameters,
    DerhamOptions,
    EnvironmentOptions,
    LoadingParameters,
    SavingParameters,
    Simulation,
    SortingParameters,
    Time,
    WeightsParameters,
    domains,
    equils,
    grids,
    maxwellians,
)
from struphy.initial.base import GenericPerturbation
from struphy.models import DriftKineticElectrostaticAdiabatic
from struphy.models.tests.verification.dk_slab_itg_utils import SlabITGEigen, SlabProfiles

# ---------------------
# Physical parameters (also used by the pproc)
# ---------------------

epsilon = 1.0  # lengths in rho_i, times in 1/Omega_ci
Lx = 20.0
profiles = SlabProfiles(Lx=Lx, Ln=20.0, eta=3.14, kind="tanh")
ky, kz = 0.3, 3.5e-3
Ly, Lz = 2 * np.pi / ky, 2 * np.pi / kz
amp = 1e-5  # small: the linear phase must be visible

# the reference: global linear eigenvalue problem of the model (eigenvalue and eigenfunction, the seed)
reference = SlabITGEigen(profiles, ky, kz)
omega_ref = reference.root(-2.0e-3 + 1.2e-3j)

# ---------------------
# Instance of the model
# ---------------------

base_units = BaseUnits(kBT=1.0)
model = DriftKineticElectrostaticAdiabatic(base_units=base_units, epsilon=epsilon, time_stepping=args.time_stepping)

model.em_fields.phi.save_data = True
model.kinetic_ions.var.save_data = False

# --------------------------
# Instance of the simulation
# --------------------------

# phi saved every 5th step by default, i.e. every 10 / Omega_ci (the growth time is 800 / Omega_ci)
env = EnvironmentOptions(
    out_folders=args.out_folder, sim_folder=args.sim_folder, restart=False, save_step=args.save_step
)

dt = 2.0
# --test-run: the initial, a middle and a final saved time step
time_opts = Time(dt=dt, Tend=10 * dt if args.test_run else args.tend, split_algo="LieTrotter")

# Geometry
domain = domains.Cuboid(l1=0.0, r1=Lx, l2=0.0, r2=Ly, l3=0.0, r3=Lz)

# Fluid equilibrium: uniform B0 = e_z; the density n(x) and the pressure n T(x) give the polarization n/|B0|^2 and
# the adiabatic electron term n/T_e of quasi-neutrality (called with physical coordinates)
equil = equils.HomogenSlab(B0x=0.0, B0y=0.0, B0z=1.0)
equil.n_xyz = lambda x, y, z: profiles.n(x)
equil.p_xyz = lambda x, y, z: profiles.n(x) * profiles.T(x)

# Grid
grid = grids.TensorProductGrid(num_elements=tuple(args.num_elements))

# Derham options: phi = 0 at the walls in x
derham_opts = DerhamOptions(degree=(3, 3, 3), bcs=(("dirichlet", "dirichlet"), None, None))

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

# quasi-random (Sobol) loading: noise far below the small seed; the markers are sampled with 1.1 x the maximum
# thermal speed (a sampling speed below v_th(x)/sqrt(2) gives an infinite weight variance); |B0| = 1 for mu
vth_max = float(np.sqrt(np.max(profiles.T(np.linspace(0.0, Lx, 401)))))
loading_params = LoadingParameters(
    ppc=args.ppc, loading="sobol_standard", B0=1.0, moments=(0.0, 0.0, 1.1 * vth_max, 1.1 * vth_max)
)
weights_params = WeightsParameters(control_variate=True)
boundary_params = BoundaryParameters(bc=("remove", "periodic", "periodic"))
sorting_params = SortingParameters(do_sort=True, boxes_per_dim=tuple(max(n // 2, 1) for n in args.num_elements))
saving_params = SavingParameters()

model.kinetic_ions.set_markers(
    loading_params=loading_params,
    weights_params=weights_params,
    boundary_params=boundary_params,
    sorting_params=sorting_params,
    saving_params=saving_params,
    bufsize=1.0,
)

# ------------------
# Propagator options
# ------------------

props = model.propagators
for push in [n for n in vars(props) if n.startswith("push_")]:
    getattr(props, push).options = getattr(props, push).Options(algo="explicit", evaluate_e_field=True)
if args.time_stepping == "frozen":
    # no flux-surface average: the electrons respond to all modes
    props.gc_poisson.options = props.gc_poisson.Options(which_geometry=None)

# ------------------
# Initial conditions
# ------------------


def _etas(etas):
    """Logical coordinates from either (e1, e2, e3) or a single (3, ...) array."""
    if len(etas) == 1:
        return etas[0][0], etas[0][1], etas[0][2]
    return etas


# the callables of the Maxwellian receive the logical coordinates: x = Lx eta1, k_y y + k_z z = 2 pi (eta2 + eta3)
def n_init(*etas):
    e1, _, _ = _etas(etas)
    return profiles.n(Lx * e1)


def vth(*etas):
    e1, _, _ = _etas(etas)
    return np.sqrt(profiles.T(Lx * e1))


def pert_func(*etas):
    """Eigenmode seed: amp (n/T)(x) Re[phi_eig(x) exp(i (k_y y + k_z z))]."""
    e1, e2, e3 = _etas(etas)
    x = Lx * e1
    shape = reference.eigenfunction(x)
    return amp * profiles.n(x) / profiles.T(x) * np.real(shape * np.exp(2j * np.pi * (e2 + e3)))


background = maxwellians.GyroMaxwellian2D(n=(n_init, None), vth_para=(vth, None), vth_perp=(vth, None), B0=1.0)
model.kinetic_ions.var.add_background(background)
init = maxwellians.GyroMaxwellian2D(
    n=(n_init, GenericPerturbation(pert_func)), vth_para=(vth, None), vth_perp=(vth, None), B0=1.0
)
model.kinetic_ions.var.add_initial_condition(init)

if __name__ == "__main__":
    sim.run()
