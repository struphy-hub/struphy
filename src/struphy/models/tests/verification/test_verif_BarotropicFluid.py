"""Verification of BarotropicFluid: a standing sound wave (sound speed sqrt(rho0) of the pressure p = rho^2/2) against
the linear solution, with conservation of mass and energy."""

import logging
import os

import numpy as np
import pytest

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
from struphy.linear_algebra.solver import NonlinearSolverParameters, SolverParameters
from struphy.models import BarotropicFluid

set_logging_level()
logger = logging.getLogger("struphy")

RHO0 = 1.0
AMP = 1e-3


@pytest.mark.verif_pr
def test_standing_sound_wave(mpi_out_folder: str):
    """rho = rho0 + A cos(2 pi x), u = 0 at t = 0 on the periodic unit interval: the density perturbation is
    A cos(2 pi x) cos(omega t) with omega = 2 pi sqrt(rho0) (one period at t = 1); the energy oscillates between the
    kinetic and the internal energy, the total energy and the mass are conserved."""
    model = BarotropicFluid()
    tol = SolverParameters(tol=1e-13)
    nonlin = NonlinearSolverParameters(type="Newton", tol=1e-13, maxiter=50)
    props = model.propagators
    props.variat_dens.options = props.variat_dens.Options(solver_params=tol, nonlin_solver=nonlin)
    props.variat_mom.options = props.variat_mom.Options(solver_params=tol, nonlin_solver=nonlin)
    model.fluid.density.add_background(FieldsBackground(values=(RHO0,)))
    model.fluid.density.add_perturbation(perturbations.ModesCos(ls=(1,), amps=(AMP,)))

    period = 1.0 / np.sqrt(RHO0)
    sim = Simulation(
        model=model,
        env=EnvironmentOptions(out_folders=mpi_out_folder, sim_folder="sound_wave"),
        time_opts=Time(dt=period / 50, Tend=period),
        domain=domains.Cuboid(),
        grid=grids.TensorProductGrid(num_elements=(32, 1, 1)),
        derham_opts=DerhamOptions(degree=(3, 1, 1)),
    )
    run = sim.run().with_time_units("normalized")

    eta = (np.arange(64) + 0.5) / 64
    times = np.asarray(run.time)
    rho = run.evaluate("fluid/density", eta1=eta, eta2=[0.5], eta3=[0.5], representation="0").to_numpy().squeeze()
    omega = 2 * np.pi * np.sqrt(RHO0)
    exact = RHO0 + AMP * np.cos(2 * np.pi * eta)[None, :] * np.cos(omega * times)[:, None]
    error = np.max(np.sqrt(np.mean((rho - exact) ** 2, axis=1))) / AMP

    scalars = run.evaluate("scalars", variables=["en_U", "en_tot", "dens_tot"])
    en_U, en_tot, mass = (scalars[name].to_numpy() for name in ("en_U", "en_tot", "dens_tot"))
    # wave energy: the kinetic energy at a quarter period, int rho0 u^2 / 2 with |u| = A sqrt(rho0) / rho0 (A / 2)
    wave_energy = RHO0 * (AMP / np.sqrt(RHO0)) ** 2 / 4
    energy_error = np.max(np.abs(en_tot - en_tot[0])) / wave_energy
    mass_error = np.max(np.abs(mass - mass[0])) / mass[0]
    logger.info(f"{error = :.2e}, {energy_error = :.2e}, {mass_error = :.2e}, {np.max(en_U) / wave_energy = :.3f}")
    assert error < 0.02
    assert abs(np.max(en_U) / wave_energy - 1.0) < 0.05
    assert energy_error < 1e-4
    assert mass_error < 1e-12


if __name__ == "__main__":
    test_standing_sound_wave(os.path.join(os.getcwd(), "struphy_verification_tests"))
