"""Tests of the electrostatic version of :class:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling`
(Ampère's law in weak gradient form, no magnetic perturbation), through the models
:class:`~struphy.models.DriftKineticAmpereTwoSpecies` and :class:`~struphy.models.DriftKineticAmpereAdiabatic`.

Run on several processes with::

    mpirun -n 4 python -m pytest -p no:xdist --with-mpi src/struphy/propagators/tests/test_drift_kinetic_ampere_coupling.py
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
TILT = 0.3


def _model(electrons="kinetic", walls=False, amp=1e-2, **options):
    """Allocated model (DriftKineticAmpereTwoSpecies, mass ratio 25, or DriftKineticAmpereAdiabatic) in a cold slab
    with an ion density perturbation and the given coupling options; ``walls``: Dirichlet conditions in x, markers
    removed there, b0 tilted in the y-z plane (else periodic, tilted in the x-z plane)."""
    from struphy import (
        BoundaryParameters,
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

    if electrons == "kinetic":
        model = models.DriftKineticAmpereTwoSpecies(
            epsilon=EPSILON,
            kappa=1.0,
            mass_number=1.0,
            mass_number_e=1.0 / MASS_RATIO,
            epsilon_e=-EPSILON / MASS_RATIO,
            kappa_e=MASS_RATIO**0.5,
        )
        kinetic = (model.kinetic_ions, model.kinetic_electrons)
    else:
        model = models.DriftKineticAmpereAdiabatic(epsilon=EPSILON, kappa=1.0)
        kinetic = (model.kinetic_ions,)
    b0 = (0.0, TILT, np.sqrt(1 - TILT**2)) if walls else (TILT, 0.0, np.sqrt(1 - TILT**2))
    bc = ("remove", "periodic", "periodic") if walls else ("periodic",) * 3
    cold = dict(vth_para=(VTH, None), vth_perp=(VTH, None), B0=1.0)
    for species in kinetic:
        # the same seed: identical marker positions, the charge noise cancels
        species.set_markers(
            loading_params=LoadingParameters(ppc=20, seed=1234, moments=(0.0, 0.0, VTH, VTH), B0=1.0),
            boundary_params=BoundaryParameters(bc=bc),
        )
        species.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
        species.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
    mode = perturbations.ModesSin(ls=(1,), ns=(1,), amps=(amp,))
    model.kinetic_ions.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(1.0, mode), **cold))
    props = model.propagators
    opts = dict(lam=0.0, solver_params=SolverParameters(tol=1e-13, maxiter=3000), matrix_free=True)
    opts.update(options)
    props.coupling.options = props.coupling.Options(**opts)
    for name in vars(props):
        if name.startswith("push_bxe"):
            getattr(props, name).options = getattr(props, name).Options(algo="explicit")
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0x=b0[0], B0y=b0[1], B0z=b0[2]),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(
            degree=(3, 1, 3), bcs=(("dirichlet", "dirichlet"), None, None) if walls else (None, None, None)
        ),
    ).allocate()
    return model


def _e_minus_grad_phi(model) -> float:
    """Relative difference of e and -G phi (collective)."""
    from struphy.propagators.base import Propagator

    e = model.em_fields.e_field.spline.vector
    phi = model.em_fields.phi.spline.vector
    diff = Propagator.derham.grad.dot(phi)
    diff += e
    return float(np.sqrt(diff.inner(diff) / e.inner(e)))


@pytest.mark.parametrize(
    "electrons, walls, alpha_par",
    [("kinetic", False, 0.0), ("kinetic", False, 1.0), ("adiabatic", False, 0.0), ("adiabatic", True, 0.0)],
)
def test_energy_conservation(electrons, walls, alpha_par):
    """One large Crank-Nicolson step (dt = 0.4, beyond the explicit limit) conserves the energy of the coupling
    (polarization, adiabatic and parallel kinetic energy) to the solver tolerance, and keeps e = -G phi."""
    model = _model(electrons, walls=walls, alpha_par=alpha_par)
    prop = model.propagators.coupling
    prop.prepare_time_step(0.4)
    energy_0 = prop.energy()
    assert _e_minus_grad_phi(model) < 1e-12
    for _ in range(2):
        prop(0.4)
    energy_1 = prop.energy()
    assert abs(energy_1 / energy_0 - 1.0) < 1e-9, (energy_0, energy_1)
    assert _e_minus_grad_phi(model) < 1e-12


def test_explicit():
    """Störmer-Verlet in weak gradient form (alpha_par = 1): the energy error is O(dt^2), it falls by about 4 when
    dt is halved (kinetic electrons, mass ratio 25: regularization mode omega ~ 10)."""
    errors = []
    for dt, n in ((0.04, 25), (0.02, 50)):
        model = _model("kinetic", alpha_par=1.0, algo="explicit")
        prop = model.propagators.coupling
        prop.prepare_time_step(dt)
        energy_0 = prop.energy()
        err = 0.0
        for _ in range(n):
            prop(dt)
            err = max(err, abs(prop.energy() / energy_0 - 1.0))
        errors.append(err)
        assert _e_minus_grad_phi(model) < 1e-12
    assert errors[0] < 2e-2, errors
    assert 2.5 < errors[0] / errors[1] < 6.0, errors


def test_initial_potential_is_quasi_neutral():
    """The initial potential of DriftKineticAmpereAdiabatic is that of DriftKineticElectrostaticAdiabatic (the same
    quasi-neutrality solve with the adiabatic term, no average)."""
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

    model_a = _model("adiabatic")
    model_q = models.DriftKineticElectrostaticAdiabatic(epsilon=EPSILON, time_stepping="split")
    cold = dict(vth_para=(VTH, None), vth_perp=(VTH, None), B0=1.0)
    model_q.kinetic_ions.set_markers(
        loading_params=LoadingParameters(ppc=20, seed=1234, moments=(0.0, 0.0, VTH, VTH), B0=1.0)
    )
    model_q.kinetic_ions.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
    mode = perturbations.ModesSin(ls=(1,), ns=(1,), amps=(1e-2,))
    model_q.kinetic_ions.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(1.0, mode), **cold))
    Simulation(
        model=model_q,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0x=TILT, B0z=np.sqrt(1 - TILT**2)),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()
    # the coefficients (two simulations: different vector spaces, the same decomposition)
    phi_a = model_a.em_fields.phi.spline.vector.toarray()
    phi_q = model_q.em_fields.phi.spline.vector.toarray()
    assert np.linalg.norm(phi_a - phi_q) < 1e-6 * np.linalg.norm(phi_q)
