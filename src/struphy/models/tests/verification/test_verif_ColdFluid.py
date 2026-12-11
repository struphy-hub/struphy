"""Verification of ColdFluid, the parent model of the variational fluid family: a smooth 1D free flow (inviscid
Burgers equation for the velocity, before the trajectories cross) against the exact solution, conservation of mass and
energy, and the convergence in the time step."""

import logging
import os

import numpy as np
import pytest
from maybempi import MPI

from struphy import (
    DerhamOptions,
    EnvironmentOptions,
    FieldsBackground,
    Simulation,
    Time,
    domains,
    grids,
    perturbations,
    set_logging_level,
)
from struphy.linear_algebra.solver import NonlinearSolverParameters
from struphy.models import ColdFluid

set_logging_level()
logger = logging.getLogger("struphy")

# initial velocity u0(x) = A sin(2 pi x) on the periodic unit interval: trajectories cross at t = 1 / (2 pi A)
AMP = 0.1
TEND = 0.5


def _exact(x: np.ndarray, t: float):
    """The exact velocity and density at time t (constant initial density 1): u(x, t) = u0(x0) along the trajectory
    x = x0 + u0(x0) t, and rho(x, t) = 1 / (1 + t u0'(x0)), with x0 from a fixed-point iteration (a contraction for
    t < 1 / (2 pi A))."""
    x0 = x.copy()
    for _ in range(200):
        x0 = x - AMP * np.sin(2 * np.pi * x0) * t
    u = AMP * np.sin(2 * np.pi * x0)
    rho = 1.0 / (1.0 + t * AMP * 2 * np.pi * np.cos(2 * np.pi * x0))
    return u, rho


def _run(out_folders: str, sim_folder: str, dt: float, num_elements: int = 32):
    """The free flow on the periodic unit interval (degree 3)."""
    model = ColdFluid()
    # the options of the default parameter file: Newton iteration of the momentum advection
    props = model.propagators
    props.variat_mom.options = props.variat_mom.Options(nonlin_solver=NonlinearSolverParameters(type="Newton"))
    model.fluid.density.add_background(FieldsBackground(values=(1.0,)))
    model.fluid.velocity.add_perturbation(perturbations.ModesSin(ls=(1,), amps=(AMP,), comp=0))

    sim = Simulation(
        model=model,
        env=EnvironmentOptions(out_folders=out_folders, sim_folder=sim_folder),
        time_opts=Time(dt=dt, Tend=TEND),
        domain=domains.Cuboid(),
        grid=grids.TensorProductGrid(num_elements=(num_elements, 1, 1)),
        derham_opts=DerhamOptions(degree=(3, 1, 1)),
    )
    run = sim.run().with_time_units("normalized")

    eta = (np.arange(64) + 0.5) / 64
    u = run.evaluate("fluid/velocity", t=-1, eta1=eta, eta2=[0.5], eta3=[0.5], representation="v", component=0)
    rho = run.evaluate("fluid/density", t=-1, eta1=eta, eta2=[0.5], eta3=[0.5], representation="0")
    u, rho = u.to_numpy().squeeze(), rho.to_numpy().squeeze()
    u_exact, rho_exact = _exact(eta, float(run.time[-1]))
    error_u = np.sqrt(np.mean((u - u_exact) ** 2)) / AMP
    error_rho = np.sqrt(np.mean((rho - rho_exact) ** 2)) / np.sqrt(np.mean((rho_exact - 1.0) ** 2))
    return run, error_u, error_rho


@pytest.mark.verif_pr
def test_burgers_flow(mpi_out_folder: str):
    """The velocity and the density agree with the exact solution before the trajectories cross (the error is
    dominated by the time step: 1.7e-3 for u, 1.7e-2 for rho at dt = 0.01); mass is conserved to round-off and energy
    to the tolerance of the nonlinear solvers (1e-8)."""
    run, error_u, error_rho = _run(mpi_out_folder, "burgers", dt=0.01)
    mass = run.evaluate("scalars", variables="dens_tot")["dens_tot"].to_numpy()
    energy = run.evaluate("scalars", variables="en_tot")["en_tot"].to_numpy()
    mass_error = np.max(np.abs(mass - mass[0])) / mass[0]
    energy_error = np.max(np.abs(energy - energy[0])) / energy[0]
    logger.info(f"{error_u = :.2e}, {error_rho = :.2e}, {mass_error = :.2e}, {energy_error = :.2e}")
    assert error_u < 2.5e-3
    assert error_rho < 2.5e-2
    assert mass_error < 1e-12
    assert energy_error < 1e-6


def test_time_convergence(mpi_out_folder: str):
    """The error against the exact solution decreases with first order in the time step (the density and momentum
    steps are sequenced with Lie-Trotter splitting, and their transport weights are taken at the beginning of the
    step); the spatial error is negligible on this grid."""
    errors = []
    for n_steps in (25, 50, 100):
        _, error_u, _ = _run(mpi_out_folder, f"steps_{n_steps}", dt=TEND / n_steps)
        errors.append(error_u)
    rates = [np.log2(e0 / e1) for e0, e1 in zip(errors[:-1], errors[1:])]
    logger.info(f"{errors = }, {rates = }")
    assert all(0.85 < rate < 1.3 for rate in rates)


if __name__ == "__main__":
    out = os.path.join(os.getcwd(), "struphy_verification_tests")
    test_burgers_flow(out)
    test_time_convergence(out)
