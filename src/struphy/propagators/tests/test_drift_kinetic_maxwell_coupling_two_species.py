"""Tests of DriftKineticMaxwellCoupling with two species (model DriftKineticMaxwellTwoSpecies)."""

import logging

import cunumpy as xp
import pytest

from struphy import set_logging_level

set_logging_level(logging.WARNING)


def _loading(model_species, n, vth, seed, control_variate=False):
    """Markers, background and initial condition (a parallel flow perturbation) of one guiding-center species."""
    from struphy import LoadingParameters, WeightsParameters, maxwellians, perturbations

    model_species.set_markers(
        loading_params=LoadingParameters(ppc=20, seed=seed),
        weights_params=WeightsParameters(control_variate=control_variate),
    )
    model_species.var.add_background(
        maxwellians.GyroMaxwellian2D(n=(n, None), vth_para=(vth, None), vth_perp=(vth, None), B0=1.0)
    )
    model_species.var.add_initial_condition(
        maxwellians.GyroMaxwellian2D(
            n=(n, None),
            u_para=(0.0, perturbations.ModesCos(ls=(1,), ns=(1,), amps=(0.1 * vth,))),
            vth_para=(vth, None),
            vth_perp=(vth, None),
            B0=1.0,
        )
    )


def _allocate(model, **options):
    """Options of the coupling, B perturbation, slab with tilted homogeneous B0; allocate the simulation."""
    from struphy import DerhamOptions, Simulation, domains, equils, grids, perturbations
    from struphy.linear_algebra.solver import SolverParameters

    model.em_fields.b_field.add_perturbation(
        perturbations.ModesSin(ls=(1,), ns=(1,), given_in_basis="2", comp=1, amps=(1e-1,))
    )
    prop = model.propagators.coupling
    prop.options = prop.Options(solver_params=SolverParameters(tol=1e-13, maxiter=3000), **options)
    sim = Simulation(
        model=model,
        equil=equils.HomogenSlab(B0x=0.3, B0z=1.0),
        domain=domains.Cuboid(r1=4.0, r2=2.0, r3=4.0),
        grid=grids.TensorProductGrid(num_elements=(6, 2, 6)),
        derham_opts=DerhamOptions(degree=(2, 1, 2)),
    )
    sim.allocate()
    return model


# mass ratio of the test electrons (moderate, for small coefficients); their thermal speed in units of the ion one
MASS_RATIO = 25.0


def _two_species_model(control_variate=False, **options):
    """Allocated DriftKineticMaxwellTwoSpecies with ions and electrons (mass ratio 25, equal temperatures) and the
    given coupling options."""
    from struphy import models

    # equation parameters as in test_drift_kinetic_maxwell_coupling.py (ions), electrons of the mass ratio:
    # epsilon_e = -epsilon / M, kappa_e = sqrt(M) kappa (moderate stiffness: regularization mode omega ~ 10)
    model = models.DriftKineticMaxwellTwoSpecies(
        epsilon=0.5,
        lam=2.0,
        kappa=2.0,
        mass_number=1.0,
        mass_number_e=1.0 / MASS_RATIO,
        epsilon_e=-0.5 / MASS_RATIO,
        lam_e=-2.0 * MASS_RATIO,
        kappa_e=2.0 * MASS_RATIO**0.5,
    )
    _loading(model.kinetic_ions, 1.0, 1.0, seed=1234, control_variate=control_variate)
    _loading(model.kinetic_electrons, 1.0, MASS_RATIO**0.5, seed=4321, control_variate=control_variate)
    return _allocate(model, **options)


def _norm(x):
    return x.inner(x) ** 0.5


@pytest.mark.parametrize("matrix_free", [False, True])
def test_copy_of_ions_equals_one_species(matrix_free):
    """A second species identical to the ions (same charge, mass and markers) gives the same fields as one species
    with twice the density (the coefficients chi and n_ref are set equal; the currents, particle matrices and
    energies are summed over the species)."""
    from struphy import models

    options = {"lam": 1.0, "chi": 0.5, "n_ref": 1.0, "matrix_free": matrix_free}
    params = {"epsilon": 0.5, "lam": 2.0, "kappa": 2.0}

    def run(model):
        # one model at a time: the propagators share derham and mass_ops (class attributes) of the last allocation
        model = _allocate(model, **options)
        prop = model.propagators.coupling
        energy_0 = prop.energy()
        for _ in range(3):
            prop(0.2)
            assert prop._solver._info["success"]
        fields = [getattr(model.em_fields, name).spline.vector.toarray() for name in ("e_field", "b_field")]
        return fields, energy_0, prop.energy(), len(prop._species_vars), prop.derham.comm

    one = models.DriftKineticMaxwell(**params)
    _loading(one.kinetic_ions, 2.0, 1.0, seed=1234)
    fields_1, energy_0_1, energy_1, n_1, comm = run(one)

    two = models.DriftKineticMaxwellTwoSpecies(
        **params, charge_number_e=1, mass_number_e=1.0, epsilon_e=0.5, lam_e=2.0, kappa_e=2.0
    )
    _loading(two.kinetic_ions, 1.0, 1.0, seed=1234)
    _loading(two.kinetic_electrons, 1.0, 1.0, seed=1234)
    fields_2, energy_0_2, energy_2, n_2, _ = run(two)

    assert (n_1, n_2) == (1, 2)
    assert abs(energy_0_1 - energy_0_2) < 1e-12 * energy_0_1
    assert abs(energy_1 - energy_2) < 1e-10 * energy_1
    for x1, x2 in zip(fields_1, fields_2):
        sq = xp.array([float(xp.sum((x1 - x2) ** 2)), float(xp.sum(x1**2))])
        if comm is not None and comm.Get_size() > 1:
            from maybempi import MPI

            comm.Allreduce(MPI.IN_PLACE, sq, op=MPI.SUM)
        assert sq[0] ** 0.5 < 1e-9 * sq[1] ** 0.5


@pytest.mark.parametrize("matrix_free", [False, True])
@pytest.mark.parametrize("lam, alpha_par", [(1.0, 0.0), (0.0, 0.0), (0.0, 1.0)])
def test_energy_conservation(lam, alpha_par, matrix_free):
    """The coupling step with ions and electrons conserves its energy exactly (up to the solver tolerance), with
    displacement current, in the quasi-neutral limit (without the initial projection) and regularized."""
    model = _two_species_model(lam=lam, alpha_par=alpha_par, matrix_free=matrix_free, initial_projection=False)
    prop = model.propagators.coupling
    b = model.em_fields.b_field.spline.vector
    energy_0 = prop.energy()
    energy_b_0 = 0.5 * b.inner(prop._M2.dot(b))
    for _ in range(3):
        prop(0.5)
        assert prop._solver._info["success"]
    exchanged = abs(0.5 * b.inner(prop._M2.dot(b)) - energy_b_0)
    assert exchanged > 0.01 * energy_b_0
    assert abs(prop.energy() - energy_0) < 1e-10 * max(exchanged, 1e-3 * energy_b_0)


def test_discrete_amperes_law():
    """Ampère's law of a Crank-Nicolson step (without the E x B current): the curl of the mid-point B field equals
    the sum of the mid-point currents c2_s j_s of both species plus M_E (e^1 - e^0)/dt."""
    dt = 0.5
    model = _two_species_model(lam=0.0, alpha_par=1.0, exb_current=False, solver="pcg")
    prop = model.propagators.coupling
    assert prop._c2s[0] > 0.0 > prop._c2s[1]
    e0 = model.em_fields.e_field.spline.vector.copy()
    b0 = model.em_fields.b_field.spline.vector.copy()
    prop._accumulate()
    j0 = [accum.vectors[0].copy() for accum in prop._accums]
    prop(dt)
    e1 = model.em_fields.e_field.spline.vector.copy()
    b1 = model.em_fields.b_field.spline.vector.copy()
    prop._accumulate()
    current = model.em_fields.e_field.spline.vector.space.zeros()
    for c2, j_start, accum in zip(prop._c2s, j0, prop._accums):
        current += (j_start + accum.vectors[0]) * (0.5 * c2)
    curl_b = prop._curl.T.dot(prop._M2.dot((b0 + b1) * 0.5)) * prop._c1
    residual = curl_b - current - prop._ME.dot(e1 - e0) * (1 / dt)
    assert _norm(residual) < 1e-8 * (_norm(curl_b) + _norm(current))


def test_explicit():
    """algo="explicit" with two species: the energy error is O(dt^2)."""
    energy_errors = []
    for dt in (0.02, 0.01):
        model = _two_species_model(lam=0.0, alpha_par=1.0, algo="explicit", matrix_free=True)
        prop = model.propagators.coupling
        energy_0 = prop.energy()
        for _ in range(int(round(0.1 / dt))):
            prop(dt)
            assert prop._solver._info["success"]
        energy_errors.append(abs(prop.energy() / energy_0 - 1.0))
    assert 3.0 < energy_errors[0] / energy_errors[1] < 5.0, energy_errors


def test_c2_c3_options_rejected():
    """With two species the coefficients c2 and c3 are those of each species: the options must be None."""
    with pytest.raises(AssertionError):
        _two_species_model(lam=1.0, c2=1.0)


def test_coefficients():
    """The electrons have c2 < 0 < c3 * c2, c2/c3 proportional to their mass, and chi is the sum of both species."""
    model = _two_species_model(lam=1.0)
    prop = model.propagators.coupling
    c2_i, c2_e = prop._c2s
    c3_i, c3_e = prop._c3s
    assert c2_e < 0.0 and c3_e < 0.0
    assert c2_i * c3_i > 0.0 and c2_e * c3_e > 0.0
    # c2/c3 = (epsilon kappa)^2 ~ m n: ratio = mass ratio (equal unit density)
    assert xp.isclose((c2_i / c3_i) / (c2_e / c3_e), MASS_RATIO, rtol=1e-10)
    chi = sum(
        (var.species.equation_params.epsilon * var.species.equation_params.kappa) ** 2 for var in prop._species_vars
    )
    assert xp.isclose(prop._chi, chi, rtol=1e-14)
