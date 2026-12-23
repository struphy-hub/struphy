"""Tests of :class:`~struphy.propagators.drift_kinetic_pullback_rk4.DriftKineticPullbackRK4` in a cold ion-electron
slab (mass ratio 25), through the model :class:`~struphy.models.DriftKineticElectromagneticTwoSpecies`.

Run on several processes with::

    mpirun -n 4 python -m pytest -p no:xdist --with-mpi src/struphy/propagators/tests/test_drift_kinetic_pullback_rk4.py
"""

import logging

import numpy as np
import pytest

from struphy import set_logging_level

set_logging_level(logging.WARNING)

EPSILON = 0.5
MASS_RATIO = 25.0
LX, LZ = 1.0, 4.0
VTH = 1e-6  # cold


def _model(kappa=6.0, alpha_par=1.0, b0=(0.0, 1.0), amp=1e-2):
    """Allocated model in a cold slab with the field B0 = (b0[0], 0, b0[1]) and an ion density perturbation."""
    from struphy import (
        DerhamOptions,
        LoadingParameters,
        Simulation,
        domains,
        equils,
        grids,
        maxwellians,
        models,
        perturbations,
    )
    from struphy.linear_algebra.solver import SolverParameters

    model = models.DriftKineticElectromagneticTwoSpecies(
        epsilon=EPSILON,
        kappa=kappa,
        mass_number=1.0,
        mass_number_e=1.0 / MASS_RATIO,
        epsilon_e=-EPSILON / MASS_RATIO,
        time_stepping="rk4",
    )
    cold = dict(vth_para=(VTH, None), vth_perp=(VTH, None), B0=1.0)
    for species in (model.kinetic_ions, model.kinetic_electrons):
        # the same seed: identical marker positions, the charge noise cancels
        species.set_markers(loading_params=LoadingParameters(ppc=20, seed=1234, moments=(0.0, 0.0, VTH, VTH), B0=1.0))
        species.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
    model.kinetic_ions.var.add_initial_condition(
        maxwellians.GyroMaxwellian2D(n=(1.0, perturbations.ModesCos(ls=(1,), ns=(1,), amps=(amp,))), **cold)
    )
    model.kinetic_electrons.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
    prop = model.propagators.pullback
    sp = SolverParameters(tol=1e-12, maxiter=3000)
    prop.options = prop.Options(
        alpha_par=alpha_par, poisson_solver_params=sp, ampere_solver_params=sp, mass_solver_params=sp
    )
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0x=b0[0], B0z=b0[1]),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()
    return model


@pytest.mark.mpi_skip
def test_invalid_options():
    from struphy.ode.utils import ButcherTableau
    from struphy.propagators.drift_kinetic_pullback_rk4 import DriftKineticPullbackRK4

    with pytest.raises(AssertionError):
        DriftKineticPullbackRK4.Options(alpha_par=-1.0)
    # the stage kernels need a on the first sub-diagonal
    with pytest.raises(NotImplementedError):
        DriftKineticPullbackRK4.Options(butcher=ButcherTableau("3/8 rule"))
    assert DriftKineticPullbackRK4.Options().butcher.algo == "rk4"


def test_parallel_gradient_projection():
    r"""The L2 projection of :math:`\mathbf b_0 \cdot \nabla \phi` (:math:`-\partial_t A^s_\parallel`) for a tilted
    :math:`\mathbf B_0` and a smooth potential."""
    from struphy.feec.mass import L2Projector

    bx, bz = 0.3, 1.0
    model = _model(b0=(bx, bz))
    prop = model.propagators.pullback
    kx, kz = 2 * np.pi / LX, 2 * np.pi / LZ

    # functions of the logical coordinates (Cuboid: x = LX eta1, z = LZ eta3)
    def phi(e1, e2, e3):
        x, z = LX * e1, LZ * e3
        return np.sin(kx * x) * np.cos(kz * z)

    def b_grad_phi(e1, e2, e3):
        x, z = LX * e1, LZ * e3
        norm = np.sqrt(bx**2 + bz**2)
        return (bx * kx * np.cos(kx * x) * np.cos(kz * z) - bz * kz * np.sin(kx * x) * np.sin(kz * z)) / norm

    proj = L2Projector("H1", prop.mass_ops)
    phi_h = proj.solve(proj.get_dofs(phi))
    out = prop._grad_par.dot(phi_h, out=phi_h.space.zeros())
    expected = proj.solve(proj.get_dofs(b_grad_phi))
    diff = out - expected
    err = np.sqrt(diff.inner(prop.mass_ops.M0.dot(diff)) / expected.inner(prop.mass_ops.M0.dot(expected)))
    assert err < 1e-3, err


def test_pullback_and_energy():
    """After each step the pullback leaves A^h much smaller than A^s (the rest of the next solve), and the total
    energy (field energies plus the parallel kinetic energies, which are physical after the pullback) is conserved
    by the explicit RK4 step up to the time discretization and noise."""
    model = _model(kappa=6.0, alpha_par=1.0)
    prop = model.propagators.pullback

    def total_energy():
        energy = model._compute_en_phi() + model._compute_en_A()
        for species, factor in ((model.kinetic_ions, 1.0), (model.kinetic_electrons, 1.0 / MASS_RATIO)):
            particles = species.var.particles
            valid = particles.valid_mks
            markers = particles.markers[:, valid]
            local = factor * 0.5 * np.sum(markers[particles.index["weights"]] * markers[3] ** 2)
            comm = particles.mpi_comm
            if comm is not None and comm.Get_size() > 1:
                local = comm.allreduce(local)
            energy += local
        return energy

    energy_0 = total_energy()
    for _ in range(10):
        prop(0.1)

    a_s = prop.variables.a_par.spline.vector
    norm_s = np.sqrt(a_s.inner(prop.mass_ops.M0.dot(a_s)))
    assert norm_s > 0.0
    prop.solve_potentials()
    a_h = prop.a_h
    norm_h = np.sqrt(a_h.inner(prop.mass_ops.M0.dot(a_h)))
    assert norm_h < 1e-2 * norm_s, (norm_h, norm_s)

    assert abs(total_energy() / energy_0 - 1.0) < 1e-2


@pytest.mark.parametrize("electrons, walls", [("kinetic", False), ("adiabatic", True)])
def test_energy_electrostatic(electrons, walls):
    """Electrostatic version (no a_par, models with time_stepping="rk4"): the total energy, parallel kinetic energy
    plus (1/2) phi^T Q phi, is conserved by the explicit RK4 steps up to the time discretization and noise (kinetic
    electrons with alpha_par = 1, below the explicit stability limit; adiabatic electrons with Dirichlet walls)."""
    from struphy.propagators.tests.test_drift_kinetic_parallel_implicit import _es_kinetic_energy, _es_model

    model = _es_model(electrons, "rk4", walls=walls, alpha_par=1.0 if electrons == "kinetic" else 0.0)
    prop = model.propagators.rk4

    def total_energy():
        # the field energy of the model (with the polarization factor P = 1 + m_e/m_i of the scaled solve)
        return _es_kinetic_energy(model, weights="weights") + model._compute_en_phi()

    # the energy error of RK4 at t = 1 converges like dt^4 (kinetic electrons: 9e-3, 3e-4, 1e-5 for dt = 0.1, 0.05, 0.025)
    energy_0 = total_energy()
    for _ in range(20):
        prop(0.05)
    assert abs(total_energy() / energy_0 - 1.0) < 2e-3
