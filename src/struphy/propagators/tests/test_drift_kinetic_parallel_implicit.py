"""Tests of :class:`~struphy.propagators.drift_kinetic_parallel_implicit.DriftKineticParallelImplicit` in a cold
ion-electron slab (mass ratio 25), through the model :class:`~struphy.models.DriftKineticElectromagneticTwoSpecies`
with ``time_stepping="split"``.

Run on several processes with::

    mpirun -n 4 python -m pytest -p no:xdist --with-mpi src/struphy/propagators/tests/test_drift_kinetic_parallel_implicit.py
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


def _model(kappa=6.0, alpha_par=0.0, bx=0.3, n_picard=3, precond="schur", amp=1e-2):
    """Allocated model in a cold slab with B0 = (bx, 0, sqrt(1 - bx^2)) and an ion density perturbation."""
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
        time_stepping="split",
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
    prop = model.propagators.parallel
    sp = SolverParameters(tol=1e-12, maxiter=3000)
    prop.options = prop.Options(
        alpha_par=alpha_par,
        solver_params=SolverParameters(tol=1e-12, maxiter=2000),
        n_picard=n_picard,
        precond=precond,
        poisson_solver_params=sp,
        mass_solver_params=sp,
    )
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0x=bx, B0z=np.sqrt(1.0 - bx**2)),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()
    return model


def _energy(model):
    """Kinetic energy (full-f weights) plus the field energies of the propagator (collective)."""
    prop = model.propagators.parallel
    energy = sum(prop.energy_fields())
    for species, factor in ((model.kinetic_ions, 1.0), (model.kinetic_electrons, 1.0 / MASS_RATIO)):
        particles = species.var.particles
        markers = particles.markers[:, particles.valid_mks]
        local = factor * 0.5 * np.sum(markers[particles.index["w0"]] * markers[3] ** 2)
        comm = particles.mpi_comm
        if comm is not None and comm.Get_size() > 1:
            local = comm.allreduce(local)
        energy += local
    return energy


@pytest.mark.mpi_skip
def test_invalid_options():
    from struphy.propagators.drift_kinetic_parallel_implicit import DriftKineticParallelImplicit

    with pytest.raises(AssertionError):
        DriftKineticParallelImplicit.Options(alpha_par=-1.0)
    with pytest.raises(AssertionError):
        DriftKineticParallelImplicit.Options(n_picard=0)
    with pytest.raises(AssertionError):
        DriftKineticParallelImplicit.Options(precond="jacobi")
    with pytest.raises(AssertionError):
        DriftKineticParallelImplicit.Options(precond_inner_tol=0.0)


@pytest.mark.parametrize("n_picard, precond", [(1, "schur"), (3, "schur"), (1, "block")])
def test_energy_conservation(n_picard, precond):
    """One large step (dt = 0.4, beyond the explicit stability limit for alpha_par = 0) conserves the energy to the
    solver tolerance, for any number of Picard iterations; these reduce the error of the quasi-neutrality at the new
    positions."""
    model = _model(n_picard=n_picard, precond=precond)
    prop = model.propagators.parallel
    phi = model.em_fields.phi.spline.vector
    energy_0 = _energy(model)
    prop(0.4)
    assert prop.last_info["success"]
    energy_1 = _energy(model)
    assert abs(energy_1 / energy_0 - 1.0) < 1e-8, (energy_0, energy_1)
    # quasi-neutrality at the new positions
    phi_1 = phi.copy()
    prop.poisson(1.0)
    diff = phi_1 - phi
    rel = np.sqrt(diff.inner(diff) / phi.inner(phi))
    assert rel < (1e-2 if n_picard == 1 else 1e-4), rel


def test_omega():
    """The inertial Alfven wave (alpha_par = 0, tilted B0) at dt = 0.2: the frequency of en_phi matches the dispersion
    relation (with the mid-point phase error) to 2 %."""
    from struphy.models.tests.verification.test_verif_DriftKineticMaxwell import _fit

    kappa, bx, dt, n_steps = 6.0, 0.3, 0.2, 60
    kx, kz = 2 * np.pi / LX, 2 * np.pi / LZ
    k_par = bx * kx + np.sqrt(1 - bx**2) * kz
    k_perp2 = kx**2 + kz**2 - k_par**2
    s, pol = 1 + MASS_RATIO, 1 + 1 / MASS_RATIO
    omega = (s * k_par**2 / (EPSILON**2 * pol * k_perp2 * (1 + kappa**2 * s / k_perp2))) ** 0.5

    model = _model(kappa=kappa, bx=bx)
    props = model.propagators
    en_phi = [props.parallel.energy_fields()[0]]
    for _ in range(n_steps):
        for name in ("push_bxe", "push_bxe_e", "parallel"):
            getattr(props, name)(dt)
        en_phi.append(props.parallel.energy_fields()[0])
    t = dt * np.arange(n_steps + 1)
    en_phi = np.array(en_phi)
    omega_fit = _fit(t, en_phi / en_phi[0], (2 * omega,))[0] / 2
    assert abs(omega_fit / omega - 1.0) < 0.02, (omega_fit, omega)
