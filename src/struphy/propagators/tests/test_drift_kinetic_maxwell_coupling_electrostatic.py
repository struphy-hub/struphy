"""Tests of the electrostatic version of :class:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling`
(Ampère's law in weak gradient form, no magnetic perturbation), through the models
:class:`~struphy.models.DriftKineticAmpereTwoSpecies` and :class:`~struphy.models.DriftKineticAmpereAdiabatic`.

Run on several processes with::

    mpirun -n 4 python -m pytest -p no:xdist --with-mpi src/struphy/propagators/tests/test_drift_kinetic_maxwell_coupling_electrostatic.py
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


def _model(electrons="kinetic", walls=False, amp=1e-2, control_variate=False, **options):
    """Allocated model (DriftKineticAmpereTwoSpecies, mass ratio 25, or DriftKineticAmpereAdiabatic) in a cold slab
    with an ion density perturbation and the given coupling options; ``walls``: Dirichlet conditions in x, markers
    removed there, b0 tilted in the y-z plane (else periodic, tilted in the x-z plane)."""
    from struphy import (
        BoundaryParameters,
        DerhamOptions,
        LoadingParameters,
        Simulation,
        WeightsParameters,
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
            weights_params=WeightsParameters(control_variate=control_variate),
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


# ---------------------------------------------------------------------------------------------------------------------
# control variate of the E x B current (exb_weights="control_variate")
# ---------------------------------------------------------------------------------------------------------------------


def _gradient_model(ppc, exb_weights="control_variate", seed=1234):
    """DriftKineticAmpereAdiabatic, warm ions with the control variate and the periodic density
    n(x) = 1 + 0.5 sin(2 pi x / Lx) (also in the fluid equilibrium), b0 tilted in the x-z plane, allocated."""
    from struphy import (
        DerhamOptions,
        LoadingParameters,
        Simulation,
        WeightsParameters,
        domains,
        equils,
        grids,
        maxwellians,
        models,
    )
    from struphy.linear_algebra.solver import SolverParameters

    model = models.DriftKineticAmpereAdiabatic(epsilon=EPSILON, kappa=1.0)

    def dens(*etas):
        e1 = etas[0][0] if len(etas) == 1 else etas[0]
        return 1.0 + 0.5 * np.sin(2 * np.pi * e1)

    warm = dict(vth_para=(1.0, None), vth_perp=(1.0, None), B0=1.0)
    model.kinetic_ions.set_markers(
        loading_params=LoadingParameters(ppc=ppc, seed=seed, B0=1.0),
        weights_params=WeightsParameters(control_variate=True),
    )
    model.kinetic_ions.var.add_background(maxwellians.GyroMaxwellian2D(n=(dens, None), **warm))
    model.kinetic_ions.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(dens, None), **warm))
    props = model.propagators
    props.coupling.options = props.coupling.Options(
        lam=0.0, matrix_free=True, exb_weights=exb_weights, solver_params=SolverParameters(tol=1e-13, maxiter=3000)
    )
    equil = equils.HomogenSlab(B0x=TILT, B0z=np.sqrt(1 - TILT**2))
    equil.n_xyz = lambda x, y, z: 1.0 + 0.5 * np.sin(2 * np.pi * x / LX)
    equil.p_xyz = lambda x, y, z: 1.0 + 0.5 * np.sin(2 * np.pi * x / LX)
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equil,
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()
    return model


def test_exb_background_matrix():
    """The background matrix S0 of the E x B current (from the analytical f0, n(x) / |B0|) is the expectation of the
    marker sum sum_p (f0 / (N s0)) S_p: their difference (the Monte-Carlo noise of the background) falls like
    1/sqrt(N), by about 2 for 4 times more markers."""
    rng = np.random.default_rng(0)
    errors = []
    for ppc in (25, 100):
        model = _gradient_model(ppc)
        c = model.propagators.coupling
        e = model.em_fields.e_field.spline.vector.space.zeros()
        for blk in e.blocks:
            blk._data[...] = rng.standard_normal(blk._data.shape)
        e.update_ghost_regions()
        S0e = c._S0s[0].dot(e)
        # delta w fillings, then the full-f fillings (kernel flag 0) in the same marker operator
        c._accumulate()
        dSe = c._Ss[0].dot(e) - S0e
        post = c._args_accum_posts[0]
        c._args_accum_posts[0] = post[:-1] + (0,)
        c._accumulate()
        fullSe = c._Ss[0].dot(e) - S0e
        c._args_accum_posts[0] = post
        background_mc = fullSe - dSe
        diff = background_mc - S0e
        errors.append(float(np.sqrt(diff.inner(diff) / S0e.inner(S0e))))
    assert errors[0] < 0.5, errors
    assert 1.4 < errors[0] / errors[1] < 2.8, errors


@pytest.mark.mpi_skip
def test_exb_moment_with_curvature(monkeypatch):
    """The moment m = n <1/B*_par> over the Maxwellian in v_par (Gauss-Hermite) against a direct quadrature, for a
    constant curvature term (curl b0) . b0 = 0.3, and n / |B0| without it."""
    from types import SimpleNamespace

    from scipy.integrate import quad

    from struphy.kinetic_background import maxwellians
    from struphy.propagators.drift_kinetic_maxwell_coupling import DriftKineticMaxwellCoupling

    f0 = maxwellians.GyroMaxwellian2D(n=(2.0, None), u_para=(0.3, None), vth_para=(0.7, None), B0=1.0)
    for curv in (0.0, 0.3):
        eq = SimpleNamespace(
            absB0=lambda *e: 1.5 * np.ones_like(e[0]),
            curl_unit_b_dot_b0=lambda *e, c=curv: c * np.ones_like(e[0]),
        )
        prop = DriftKineticMaxwellCoupling.__new__(DriftKineticMaxwellCoupling)
        monkeypatch.setattr(DriftKineticMaxwellCoupling, "mass_ops", SimpleNamespace(eq_mhd=eq), raising=False)
        var = SimpleNamespace(
            particles=SimpleNamespace(f0=f0), species=SimpleNamespace(equation_params=SimpleNamespace(epsilon=0.5))
        )
        m = prop._background_exb_moment(var)
        pts = np.full((2, 3), 0.4)
        value = m(pts, pts, pts)
        gauss = lambda v: np.exp(-((v - 0.3) ** 2) / (2 * 0.7**2)) / np.sqrt(2 * np.pi * 0.7**2)
        exact = 2.0 * quad(lambda v: gauss(v) / (1.5 + 0.5 * curv * v), -10, 10)[0]
        assert np.allclose(value, exact, rtol=1e-10), (curv, value, exact)


def test_exb_control_variate_antisymmetric():
    """With the control-variate E x B current, S = S0 + sum_p delta w_p S_p stays antisymmetric
    (f^T S e = -e^T S f), so the E x B current does no work and the coupling step conserves the energy as with
    full-f weights (with the control variate up to the noise of the background current, as before)."""
    rng = np.random.default_rng(1)
    model = _gradient_model(25)
    c = model.propagators.coupling
    c._accumulate()

    def rand():
        v = model.em_fields.e_field.spline.vector.space.zeros()
        for blk in v.blocks:
            blk._data[...] = rng.standard_normal(blk._data.shape)
        v.update_ghost_regions()
        return v

    e, f = rand(), rand()
    S = c._Ss[0]
    fse, esf = f.inner(S.dot(e)), e.inner(S.dot(f))
    assert abs(fse + esf) < 1e-12 * abs(fse), (fse, esf)
    assert abs(fse) > 0.0
