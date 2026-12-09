"""Tests of :class:`~struphy.propagators.ideal_ohm_apar.IdealOhmApar` in a cold ion-electron slab (mass ratio 25),
through the model :class:`~struphy.models.DriftKineticElectromagneticTwoSpecies` with ``time_stepping="split"``.

Run on several processes with::

    mpirun -n 4 python -m pytest -p no:xdist --with-mpi src/struphy/propagators/tests/test_ideal_ohm_apar.py
"""

import logging

import numpy as np

from struphy import set_logging_level

set_logging_level(logging.WARNING)

EPSILON = 0.5
MASS_RATIO = 25.0
LX, LZ = 1.0, 4.0
VTH = 1e-6  # cold


def split_model(kappa=6.0, alpha_par=1.0, b0=(0.0, 1.0), amp=1e-2):
    """Allocated model (``time_stepping="split"``) in a cold slab with the field B0 = (b0[0], 0, b0[1]) and an ion
    density perturbation."""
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
    props = model.propagators
    sp = SolverParameters(tol=1e-12, maxiter=3000)
    props.gc_poisson.options = props.gc_poisson.Options(which_geometry=None, alpha_par=alpha_par, solver_params=sp)
    for name in ("push_bxe", "push_bxe_e", "push_parallel", "push_parallel_e"):
        getattr(props, name).options = getattr(props, name).Options(algo="explicit")
    props.ohm.options = props.ohm.Options(solver_params=sp)
    props.ampere.options = props.ampere.Options(solver_params=sp, mass_solver_params=sp)
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0x=b0[0], B0z=b0[1]),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()
    return model


def test_ohm_step_and_residual_kick():
    r"""One step of the ideal Ohm's law for a tilted :math:`\mathbf B_0` (unit magnitude): :math:`\mathbf a^s`
    changes by :math:`-\Delta t\, \Pi^0(\mathbf b_0 \cdot \nabla \phi)`, and each marker is kicked by
    :math:`-\frac{\Delta t}{\varepsilon_s} [\mathbf b_0 \cdot \nabla \phi - \Pi^0(\mathbf b_0 \cdot \nabla \phi)]`
    (evaluated independently with spline functions)."""
    bx = 0.3
    model = split_model(b0=(bx, np.sqrt(1.0 - bx**2)))
    props = model.propagators
    props.gc_poisson(0.1)
    ohm = props.ohm
    derham = ohm.derham
    dt = 0.05

    phi = model.em_fields.phi.spline.vector
    a_s = model.em_fields.a_par.spline.vector
    a_0 = a_s.copy()
    p_par = ohm._grad_par.dot(phi, out=phi.space.zeros())
    f_par = derham.create_spline_function("p_par", "H1", coeffs=p_par)
    f_grad = derham.create_spline_function("grad_phi", "Hcurl", coeffs=derham.grad.dot(phi))

    before = {}
    for species in (model.kinetic_ions, model.kinetic_electrons):
        particles = species.var.particles
        markers = particles.markers[:, particles.valid_mks]
        before[species] = (markers[:3].copy(), markers[3].copy())

    ohm(dt)

    diff = a_s - a_0
    diff.mul_iadd(dt, p_par)
    norm = np.sqrt(p_par.inner(ohm.mass_ops.M0.dot(p_par)))
    assert np.sqrt(diff.inner(ohm.mass_ops.M0.dot(diff))) < 1e-10 * dt * norm

    for species in (model.kinetic_ions, model.kinetic_electrons):
        particles = species.var.particles
        eps = species.equation_params.epsilon
        etas, u_0 = before[species]
        u_1 = particles.markers[3, particles.valid_mks]
        # Cuboid: covariant components (LX d/dx, ., LZ d/dz), b0 = (bx, 0, bz)
        grad = f_grad(np.ascontiguousarray(etas), local=True)
        b_grad_phi = bx * grad[0] / LX + np.sqrt(1.0 - bx**2) * grad[2] / LZ
        expected = -dt / eps * (b_grad_phi - f_par(np.ascontiguousarray(etas), local=True))
        assert np.max(np.abs(expected)) > 0.0
        assert np.allclose(u_1 - u_0, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected)))


def test_no_residual_kick():
    """With ``residual_kick=False`` the markers are not touched."""
    model = split_model()
    props = model.propagators
    props.gc_poisson(0.1)
    props.ohm.options = props.ohm.Options(solver_params=props.ohm.options.solver_params, residual_kick=False)
    props.ohm.allocate()
    particles = model.kinetic_electrons.var.particles
    u_0 = particles.markers[3, particles.valid_mks].copy()
    props.ohm(0.05)
    assert np.array_equal(particles.markers[3, particles.valid_mks], u_0)
