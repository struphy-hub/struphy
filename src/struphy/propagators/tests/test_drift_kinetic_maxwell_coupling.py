import logging

import cunumpy as xp
import pytest

from struphy import set_logging_level

set_logging_level(logging.WARNING)


def _model(control_variate=False, domain=None, polar=False, **options):
    """Allocated DriftKineticMaxwell model (slab with a tilted homogeneous B0, full-f guiding centers with epsilon=0.5,
    lam=2, kappa=2, a parallel flow and a B perturbation) with the given options of its coupling propagator. With
    ``polar=True`` in a cylinder with polar splines (enough elements in eta_1 for the polar rings on the pole rank,
    also on 4 MPI ranks)."""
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
        perturbations,
    )
    from struphy.linear_algebra.solver import SolverParameters

    model = models.DriftKineticMaxwell(epsilon=0.5, lam=2.0, kappa=2.0)
    model.kinetic_ions.set_markers(
        loading_params=LoadingParameters(ppc=20, seed=1234),
        weights_params=WeightsParameters(control_variate=control_variate),
    )
    model.kinetic_ions.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), B0=1.0))
    model.kinetic_ions.var.add_initial_condition(
        maxwellians.GyroMaxwellian2D(
            n=(1.0, None), u_para=(0.0, perturbations.ModesCos(ls=(1,), ns=(1,), amps=(1e-1,))), B0=1.0
        )
    )
    model.em_fields.b_field.add_perturbation(
        perturbations.ModesSin(ls=(1,), ns=(1,), given_in_basis="2", comp=1, amps=(1e-1,))
    )

    prop = model.propagators.coupling
    prop.options = prop.Options(solver_params=SolverParameters(tol=1e-13, maxiter=3000), **options)

    if polar:
        geometry = {
            "domain": domains.IGAPolarCylinder(num_elements=(12, 6), degree=(2, 2), a=1.0, Lz=4.0),
            "grid": grids.TensorProductGrid(num_elements=(12, 6, 2)),
            "derham_opts": DerhamOptions(degree=(2, 2, 1), bcs=(("free", "dirichlet"), None, None), polar_splines=True),
        }
    else:
        geometry = {
            "domain": domains.Cuboid(r1=4.0, r2=2.0, r3=4.0) if domain is None else domain,
            "grid": grids.TensorProductGrid(num_elements=(6, 2, 6)),
            "derham_opts": DerhamOptions(degree=(2, 1, 2)),
        }
    sim = Simulation(model=model, equil=equils.HomogenSlab(B0x=0.3, B0z=1.0), **geometry)
    sim.allocate()
    assert sim.derham.polar_splines == polar
    return model


def _state(model):
    e = model.em_fields.e_field.spline.vector.copy()
    b = model.em_fields.b_field.spline.vector.copy()
    v = model.kinetic_ions.var.particles.markers[3, model.kinetic_ions.var.particles.valid_mks].copy()
    return e, b, v


def _norm(x):
    return x.inner(x) ** 0.5


def _random_v1(derham, seed):
    """A random V1 coefficient vector (different on each rank, which does not matter for the tests)."""
    rng = xp.random.default_rng(seed)
    x = derham.V1.zeros()
    for block in x.blocks:
        block._data[:] = rng.standard_normal(block._data.shape)
    x.update_ghost_regions()
    return x


@pytest.mark.parametrize("matrix_free", [False, True])
@pytest.mark.parametrize("exb_current", [True, False])
@pytest.mark.parametrize("lam", [1.0, 0.0])
def test_energy_conservation(lam, exb_current, matrix_free):
    """The coupling step conserves its energy H exactly (up to the solver tolerance), also for a large time step and
    in the quasi-neutral limit lam=0 (without the initial projection, which changes H once)."""
    solver = {} if exb_current else {"solver": "pcg"}
    model = _model(lam=lam, exb_current=exb_current, matrix_free=matrix_free, initial_projection=False, **solver)
    prop = model.propagators.coupling
    b = model.em_fields.b_field.spline.vector
    energy_0 = prop.energy()
    energy_b_0 = 0.5 * b.inner(prop._M2.dot(b))
    for _ in range(3):
        prop(0.5)
        assert prop._solver._info["success"]
    # H is dominated by the thermal energy: compare its change with the energy exchanged with the B field
    exchanged = abs(0.5 * b.inner(prop._M2.dot(b)) - energy_b_0)
    assert exchanged > 0.1 * energy_b_0
    assert abs(prop.energy() - energy_0) < 1e-10 * exchanged


def test_energy_conservation_mapped():
    """Also in a non-trivial mapping (metric in the parallel response and in the E x B current)."""
    from struphy import domains

    model = _model(domain=domains.Colella(Lx=4.0, Ly=2.0, alpha=0.05, Lz=4.0), initial_projection=False)
    prop = model.propagators.coupling
    energy_0 = prop.energy()
    for _ in range(3):
        prop(0.5)
        assert prop._solver._info["success"]
    assert abs(prop.energy() - energy_0) < 1e-11 * energy_0


@pytest.mark.parametrize("lam", [1.0, 0.0])
@pytest.mark.parametrize("precond", ["StiffnessPreconditioner", "MassMatrixPreconditioner"])
def test_polar_energy_conservation(lam, precond):
    """With polar splines: the coupling step conserves its energy (with the E x B current; the mass matrix
    preconditioner falls back to the polar one), and the matrix-free particle matrices give the same step as the
    assembled ones."""
    from struphy.feec.preconditioner import PolarMassMatrixPreconditioner

    states = []
    for matrix_free in (False, True):
        model = _model(lam=lam, precond=precond, matrix_free=matrix_free, initial_projection=False, polar=True)
        prop = model.propagators.coupling
        if precond == "MassMatrixPreconditioner":
            assert isinstance(prop._mass_pc, PolarMassMatrixPreconditioner)
        b = model.em_fields.b_field.spline.vector
        energy_0 = prop.energy()
        energy_b_0 = 0.5 * b.inner(prop._M2.dot(b))
        # the largest energy exchanged with the B field
        exchanged = 0.0
        for _ in range(2):
            prop(0.5)
            assert prop._solver._info["success"]
            exchanged = max(exchanged, abs(0.5 * b.inner(prop._M2.dot(b)) - energy_b_0))
            assert abs(prop.energy() - energy_0) < 1e-9 * max(exchanged, 1e-3 * energy_b_0)
        assert exchanged > 0.1 * energy_b_0
        e, b, v = _state(model)
        states.append((e.toarray(), b.toarray(), v))
    for x0, x1 in zip(*states):
        assert xp.max(xp.abs(x1 - x0)) < 1e-8 * xp.max(xp.abs(x0))


@pytest.mark.parametrize("lam", [1.0, 0.0])
def test_matrix_free_agrees(lam):
    """The matrix-free particle matrices give the same step as the assembled ones (with the E x B current)."""
    states = []
    for matrix_free in (False, True):
        model = _model(lam=lam, matrix_free=matrix_free, initial_projection=False)
        model.propagators.coupling(0.5)
        # the two simulations have different Derham objects: compare the arrays
        e, b, v = _state(model)
        states.append((e.toarray(), b.toarray(), v))
    for x0, x1 in zip(*states):
        assert xp.max(xp.abs(x1 - x0)) < 1e-9 * xp.max(xp.abs(x0))


def test_particle_matrices():
    """The parallel response A_par is symmetric positive semi-definite, the E x B operator S antisymmetric."""
    model = _model(matrix_free=True, initial_projection=False)
    prop = model.propagators.coupling
    prop._accumulate()
    x = _random_v1(prop.derham, 1)
    y = _random_v1(prop.derham, 2)
    A, S = prop._A_par, prop._S
    scale = x.inner(A.dot(x)) + y.inner(A.dot(y))
    assert x.inner(A.dot(x)) >= 0.0
    assert abs(x.inner(A.dot(y)) - y.inner(A.dot(x))) < 1e-12 * scale
    scale_s = abs(x.inner(S.dot(y)))
    assert scale_s > 0.0
    assert abs(x.inner(S.dot(x))) < 1e-12 * scale_s
    assert abs(x.inner(S.dot(y)) + y.inner(S.dot(x))) < 1e-12 * scale_s


@pytest.mark.parametrize("matrix_free", [False, True])
@pytest.mark.parametrize("lam", [1.0, 0.0])
def test_discrete_equations(lam, matrix_free):
    """Without the E x B current, the new state satisfies the Crank-Nicolson equations: Ampère's law
    M_E (e^{n+1} - e^n) / dt = c1 C^T M2 b_mid - c2 j(V_mid) (j linear in v_par at fixed positions and fixed
    a_p = B*/B*_par, which depends on v_par only through the curvature, zero here) and Faraday's law."""
    dt = 0.5
    model = _model(lam=lam, matrix_free=matrix_free, exb_current=False, solver="pcg", initial_projection=False)
    prop = model.propagators.coupling
    e0, b0, _ = _state(model)
    prop._accumulate()
    j0 = prop._accum.vectors[0].copy()
    prop(dt)
    e1, b1, _ = _state(model)
    prop._accumulate()
    j_mid = (j0 + prop._accum.vectors[0]) * 0.5
    b_mid = (b0 + b1) * 0.5
    e_mid = (e0 + e1) * 0.5

    curl_b = prop._curl.T.dot(prop._M2.dot(b_mid)) * prop._c1
    current = j_mid * prop._c2
    residual = curl_b - current - prop._ME.dot(e1 - e0) * (1 / dt)
    assert _norm(residual) < 1e-8 * (_norm(curl_b) + _norm(current))

    faraday = (b1 - b0) * (1 / dt) + prop._curl.dot(e_mid)
    assert _norm(faraday) < 1e-10 * _norm(b1 - b0) / dt


def test_initial_projection():
    """For lam=0, without the initial projection the magnetic energy oscillates with period 2 (the constraint
    residual changes sign in every step); the projection removes this."""

    def en_b_series(projection):
        model = _model(lam=0.0, initial_projection=projection)
        prop = model.propagators.coupling
        b = model.em_fields.b_field.spline.vector
        series = []
        for _ in range(6):
            prop(0.5)
            series.append(0.5 * b.inner(prop._M2.dot(b)))
        return xp.array(series)

    def zigzag(series):
        # second differences relative to the mean: large for a period-2 oscillation
        return float(xp.max(xp.abs(series[2:] - 2 * series[1:-1] + series[:-2])) / xp.mean(series))

    assert zigzag(en_b_series(False)) > 3 * zigzag(en_b_series(True))


def test_dt_change():
    """The Schur solver and its preconditioner are rebuilt only when dt changes; the energy stays conserved."""
    model = _model(n_ref=1.0)
    prop = model.propagators.coupling
    energy_0 = prop.energy()
    prop(0.5)
    solver = prop._solver
    prop(0.5)
    assert prop._solver is solver
    prop(1.0)
    assert prop._solver is not solver
    assert prop._schur_dt == 1.0
    assert abs(prop.energy() - energy_0) < 1e-11 * energy_0


@pytest.mark.mpi_skip
def test_invalid_options():
    from struphy.propagators.drift_kinetic_maxwell_coupling import DriftKineticMaxwellCoupling

    Options = DriftKineticMaxwellCoupling.Options
    with pytest.raises(AssertionError):
        Options(lam=-1.0)
    with pytest.raises(AssertionError):
        Options(chi=-1.0)
    with pytest.raises(AssertionError):
        # no displacement and no polarization current: the perpendicular field is undetermined
        Options(lam=0.0, chi=0.0)
    with pytest.raises(AssertionError):
        Options(alpha_par=-1.0)
    with pytest.raises(AssertionError):
        Options(algo="leapfrog")
    with pytest.raises(AssertionError):
        # explicit needs a regular M_E
        Options(algo="explicit", lam=0.0, exb_current=False)
    with pytest.raises(AssertionError):
        # explicit with the E x B current needs A_par and S separately (matrix-free)
        Options(algo="explicit", alpha_par=1.0)
    Options(algo="explicit", lam=0.0, alpha_par=1.0, exb_current=False)
    Options(algo="explicit", lam=0.0, alpha_par=1.0, matrix_free=True)
    with pytest.raises(AssertionError):
        Options(c1=0.0)
    with pytest.raises(AssertionError):
        Options(c2=1.0, c3=-1.0)
    with pytest.raises(AssertionError):
        # the E x B current makes the system non-symmetric
        Options(solver="pcg")
    Options(solver="pcg", exb_current=False)


@pytest.mark.parametrize("matrix_free", [False, True])
def test_control_variate_full_f_matrices(matrix_free):
    """With the control variate, the particle matrices use the full-f weights w0: they equal those of the full-f
    model with the same markers, so the quasi-neutral limit lam=0, alpha_par=0 is allowed. The current uses the
    delta-f weights."""
    x_arr, results = None, []
    for control_variate in (False, True):
        # one model at a time (the propagators share class attributes of the allocated simulation)
        model = _model(lam=0.0, control_variate=control_variate, matrix_free=matrix_free)
        prop = model.propagators.coupling
        particles = model.kinetic_ions.var.particles
        expected = "w0" if control_variate else "weights"
        assert prop._matrix_weight_idxs == [particles.index[expected]]
        prop._accumulate()
        x = _random_v1(prop.derham, seed=3)
        A = prop._A_par if matrix_free else prop._A_lam
        results.append((A.dot(x).toarray(), prop._accum.vectors[0].toarray()))
    (a_ff, j_ff), (a_cv, j_cv) = results
    assert xp.allclose(a_cv, a_ff, rtol=1e-12, atol=1e-12 * xp.max(xp.abs(a_ff)))
    # the current with delta-f weights differs from the full-f current (the background is subtracted)
    assert not xp.allclose(j_cv, j_ff)


@pytest.mark.parametrize("alpha_par", [1.0, 2.0])
def test_alpha_par_mass(alpha_par):
    """With the parallel polarization, M_E = chi (M1gyro + alpha_par M1para_MHDeq) (lam=0); for alpha_par=1 the single
    matrix M1_MHDeq is used."""
    model = _model(lam=0.0, alpha_par=alpha_par)
    prop = model.propagators.coupling
    mass_ops = prop.mass_ops
    x = _random_v1(prop.derham, seed=7)
    expected = (mass_ops.M1gyro.dot(x) + mass_ops.M1para_MHDeq.dot(x) * alpha_par) * prop._chi
    assert _norm(prop._ME.dot(x) - expected) < 1e-12 * _norm(expected)
    if alpha_par == 1.0:
        assert prop._ME.dot(x).inner(x) > 0.0


@pytest.mark.parametrize("exb_current", [True, False])
def test_alpha_par_quasi_neutral(exb_current):
    """lam=0 with alpha_par=1: M_E is regular, so there is no constraint. The step conserves its energy and satisfies
    the Crank-Nicolson equations without the initial projection, which is skipped. (The initial state, a parallel
    flow with E = 0, excites the parallel oscillation of the regularization, omega^2 = c2 c3 n / (chi alpha_par).)"""
    dt = 0.5
    solver = {} if exb_current else {"solver": "pcg"}
    model = _model(lam=0.0, alpha_par=1.0, exb_current=exb_current, **solver)
    prop = model.propagators.coupling
    assert prop._regular and not prop._projected
    b = model.em_fields.b_field.spline.vector
    energy_0 = prop.energy()
    energy_b_0 = 0.5 * b.inner(prop._M2.dot(b))
    e0, b0, _ = _state(model)
    prop._accumulate()
    j0 = prop._accum.vectors[0].copy()
    series = []
    for n in range(6):
        prop(dt)
        series.append(0.5 * b.inner(prop._M2.dot(b)))
        if n == 0 and not exb_current:
            # Ampère's law of the first step (as in test_discrete_equations)
            e1, b1, _ = _state(model)
            prop._accumulate()
            j_mid = (j0 + prop._accum.vectors[0]) * 0.5
            curl_b = prop._curl.T.dot(prop._M2.dot((b0 + b1) * 0.5)) * prop._c1
            current = j_mid * prop._c2
            residual = curl_b - current - prop._ME.dot(e1 - e0) * (1 / dt)
            assert _norm(residual) < 1e-8 * (_norm(curl_b) + _norm(current))
    series = xp.array(series)
    exchanged = float(xp.max(xp.abs(series - energy_b_0)))
    assert exchanged > 0.01 * energy_b_0
    assert abs(prop.energy() - energy_0) < 1e-10 * max(exchanged, 1e-3 * energy_b_0)


def _run_coupling(algo, dt, t_end, **options):
    """Coupling steps only (positions fixed) for lam=0, alpha_par=1 up to t_end. Returns the local arrays of e, b and
    v_par, the relative energy change and the communicator."""
    model = _model(lam=0.0, alpha_par=1.0, algo=algo, **options)
    prop = model.propagators.coupling
    energy_0 = prop.energy()
    for _ in range(int(round(t_end / dt))):
        prop(dt)
    e, b, v = _state(model)
    return (e.toarray(), b.toarray(), v), abs(prop.energy() / energy_0 - 1.0), prop.derham.comm


def _rel_diff(state, ref, comm):
    """Sum over e, b, v_par of the relative differences (norms summed over all MPI ranks; a collective operation)."""
    sq = xp.array([float(xp.sum((x - y) ** 2)) for x, y in zip(state, ref)] + [float(xp.sum(y**2)) for y in ref])
    if comm is not None and comm.Get_size() > 1:
        from maybempi import MPI

        comm.Allreduce(MPI.IN_PLACE, sq, op=MPI.SUM)
    n = len(ref)
    return float(sum(xp.sqrt(sq[i] / sq[n + i]) for i in range(n)))


@pytest.mark.parametrize("exb_current", [False, True])
def test_explicit(exb_current):
    """algo="explicit" (Stormer-Verlet) for lam=0, alpha_par=1: the energy error is O(dt^2) (symplectic, not exact),
    the solution converges to a fine implicit reference, and it is as accurate as the implicit scheme at the same dt
    (both freeze a_p and S at the beginning of each step, which limits the observed order to about 1.6)."""
    options = {"matrix_free": True} if exb_current else {"exb_current": False, "solver": "pcg"}
    t_end = 0.4
    ref, _, comm = _run_coupling("implicit", t_end / 64, t_end, **options)
    errors, energy_errors = [], []
    for dt in (0.1, 0.05):
        state, energy_error, _ = _run_coupling("explicit", dt, t_end, **options)
        errors.append(_rel_diff(state, ref, comm))
        energy_errors.append(energy_error)
    # convergence (order > 1.3) and energy error O(dt^2)
    assert errors[0] / errors[1] > 2.5, errors
    assert 3.0 < energy_errors[0] / energy_errors[1] < 5.0, energy_errors
    assert energy_errors[1] < 1e-4
    # as accurate as the implicit scheme at the same dt
    state_imp, _, _ = _run_coupling("implicit", 0.05, t_end, **options)
    assert errors[1] < 1.5 * _rel_diff(state_imp, ref, comm), errors


@pytest.mark.parametrize("exb_current", [False, True])
def test_explicit_polar(exb_current):
    """algo="explicit" with polar splines (polar mass-matrix preconditioner, E1^T for the pusher field): the kick
    solves converge in a few iterations, and the energy error of a few steps is small (O(dt^2))."""
    options = {"matrix_free": True} if exb_current else {"exb_current": False}
    model = _model(lam=0.0, alpha_par=1.0, algo="explicit", polar=True, **options)
    prop = model.propagators.coupling
    energy_0 = prop.energy()
    for _ in range(4):
        prop(0.05)
        assert prop._solver._info["success"]
        assert prop._solver._info["niter"] < 20
    assert abs(prop.energy() / energy_0 - 1.0) < 1e-4


def _cold_model(push_para_e_field=False):
    """DriftKineticMaxwell with cold guiding centers (mu ~ 0), uniform B0 and no B perturbation (no mirror force), and
    a large electric field with a parallel component. Optionally pushes with the electric field also in push_parallel
    (forbidden in the model)."""
    from struphy import DerhamOptions, LoadingParameters, Simulation, domains, equils, grids, maxwellians, models
    from struphy.propagators.push_guiding_center_parallel import PushGuidingCenterParallel

    vth = 1e-6
    model = models.DriftKineticMaxwell(epsilon=0.5, lam=2.0, kappa=2.0)
    model.kinetic_ions.set_markers(
        loading_params=LoadingParameters(ppc=5, seed=1, moments=(0.0, 0.0, 1.0, vth), B0=1.0)
    )
    model.kinetic_ions.var.add_background(
        maxwellians.GyroMaxwellian2D(n=(1.0, None), vth_para=(1.0, None), vth_perp=(vth, None), B0=1.0)
    )
    if push_para_e_field:
        model.propagators.push_parallel = PushGuidingCenterParallel(
            b_tilde=model.em_fields.b_field, e_field=model.em_fields.e_field
        )
        model.propagators.push_parallel.variables.ions = model.kinetic_ions.var
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=2.0, r2=2.0, r3=2.0),
        equil=equils.HomogenSlab(B0x=0.3, B0z=1.0),
        grid=grids.TensorProductGrid(num_elements=(4, 4, 4)),
        derham_opts=DerhamOptions(degree=(2, 2, 2)),
    ).allocate()
    e = model.em_fields.e_field.spline.vector
    for blk in e.blocks:
        blk._data[:] = 1.0
    e.update_ghost_regions()
    return model


def _all_vpar(particles):
    """Sorted parallel velocities of all valid markers on all processes (markers may change their process during a
    push, so they are compared as a set)."""
    from maybempi import MPI

    local = particles.markers[3, particles.valid_mks].copy()
    comm = MPI.COMM_WORLD
    if comm.Get_size() > 1:
        local = xp.concatenate(comm.allgather(local))
    return xp.sort(local)


@pytest.mark.parametrize("evaluate_e_field", [False, True])
@pytest.mark.parametrize("algo", ["discrete_gradient_1st_order", "explicit"])
def test_parallel_force_applied_once(algo, evaluate_e_field):
    """The parallel electric force b* . E / epsilon is applied only by the coupling step: push_parallel of the model
    leaves v_par unchanged when E != 0 (cold markers, no mirror force), for every algorithm. An electric field passed
    to push_parallel in the model is rejected."""
    model = _cold_model()
    prop = model.propagators.push_parallel
    prop.options = prop.Options(algo=algo, evaluate_e_field=evaluate_e_field)
    # re-allocate with the new options: drop the kernels registered by the first allocation
    prop._init_kernels = ()
    prop._eval_kernels = ()
    prop.allocate()
    particles = model.kinetic_ions.var.particles
    v_0 = _all_vpar(particles)
    prop(0.1)
    assert xp.max(xp.abs(_all_vpar(particles) - v_0)) == 0.0

    # the same push with the electric field changes v_par (by about dt / epsilon * b* . E)
    model.propagators.push_parallel.e_field = model.em_fields.e_field
    prop.options = prop.Options(algo="explicit")
    # re-allocate with the new options: drop the kernels registered by the first allocation
    prop._init_kernels = ()
    prop._eval_kernels = ()
    prop.allocate()
    prop(0.1)
    assert xp.max(xp.abs(_all_vpar(particles) - v_0)) > 1e-2


def test_parallel_force_in_push_para_rejected():
    with pytest.raises(AssertionError):
        _cold_model(push_para_e_field=True)


def _schur_iterations(model, dt, seed=7):
    """Krylov iterations of the Schur solve of the coupling for the time step dt and a random right-hand side."""
    prop = model.propagators.coupling
    prop.prepare_time_step(dt)
    rhs = prop._M1.dot(_random_v1(prop.derham, seed))
    prop._solver.dot(rhs)
    assert prop._solver._info["success"]
    return prop._solver._info["niter"]


@pytest.mark.parametrize("mapped", [False, True])
def test_parallel_correction(mapped):
    """Quasi-neutral limit lam=0, alpha_par=0 at a small time step: in the slab, the parallel correction keeps the
    Krylov iterations of the Schur solve small (the stiffness preconditioner alone needs many more). In a curved mapping
    its Kronecker approximation is less accurate, but it still reduces the iterations."""
    from struphy import domains

    domain = domains.Colella(Lx=4.0, Ly=2.0, alpha=0.05, Lz=4.0) if mapped else None
    iters = {}
    for precond in ("StiffnessPreconditioner", "ParallelCorrection"):
        model = _model(
            domain=domain,
            lam=0.0,
            exb_current=False,
            solver="pcg",
            precond=precond,
            initial_projection=False,
        )
        prop = model.propagators.coupling
        # relative tolerance 1e-10 (the default of _model, 1e-13, is near round-off)
        prop._solver_kwargs.update(tol=1e-10, maxiter=5000)
        prop._schur_dt = None
        iters[precond] = _schur_iterations(model, 1e-3)
    if mapped:
        assert iters["ParallelCorrection"] < iters["StiffnessPreconditioner"], iters
    else:
        assert iters["ParallelCorrection"] <= 40, iters
        assert iters["StiffnessPreconditioner"] >= 4 * iters["ParallelCorrection"], iters


def test_parallel_correction_energy():
    """With the parallel correction (and the E x B current, pbicgstab) the coupling step still conserves H."""
    model = _model(lam=0.0, precond="ParallelCorrection", initial_projection=False)
    prop = model.propagators.coupling
    energy_0 = prop.energy()
    for _ in range(3):
        prop(0.01)
        assert prop._solver._info["success"]
    assert abs(prop.energy() - energy_0) < 1e-11 * energy_0


def test_parallel_correction_polar_rejected():
    with pytest.raises(NotImplementedError, match="polar"):
        _model(lam=0.0, polar=True, precond="ParallelCorrection")


def _torus_model(**options):
    """DriftKineticMaxwell coupling in a hollow torus (R0/a = 4) with the ad hoc tokamak equilibrium, full-f markers
    refilled at the radial boundaries, Dirichlet conditions in eta_1."""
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
    )
    from struphy.linear_algebra.solver import SolverParameters

    model = models.DriftKineticMaxwell(epsilon=0.5, lam=2.0, kappa=2.0)
    model.kinetic_ions.set_markers(
        loading_params=LoadingParameters(ppc=10, seed=1234),
        boundary_params=BoundaryParameters(bc=("refill", "periodic", "periodic")),
        bufsize=2.0,
    )
    model.kinetic_ions.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None)))
    prop = model.propagators.coupling
    prop.options = prop.Options(solver_params=SolverParameters(tol=1e-10, maxiter=5000), **options)
    sim = Simulation(
        model=model,
        domain=domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, sfl=False, tor_period=1),
        equil=equils.AdhocTorus(a=1.0, R0=4.0, B0=1.0),
        grid=grids.TensorProductGrid(num_elements=(6, 12, 4)),
        derham_opts=DerhamOptions(degree=(2, 2, 2), bcs=(("dirichlet", "dirichlet"), None, None)),
    )
    sim.allocate()
    return model


def test_parallel_correction_inner_torus():
    """Tokamak geometry (varying b0, curved mapping): the parallel correction with inner iterations (flexible CG)
    needs far fewer Krylov iterations than the stiffness preconditioner alone and than the one-shot correction."""
    iters = {}
    for name, options in {
        "stiffness": dict(solver="pcg", precond="StiffnessPreconditioner"),
        "one-shot": dict(solver="pcg", precond="ParallelCorrection"),
        "inner": dict(solver="fcg", precond="ParallelCorrection", parallel_inner_iters=10, parallel_inner_tol=0.1),
    }.items():
        model = _torus_model(lam=0.0, exb_current=False, initial_projection=False, **options)
        iters[name] = _schur_iterations(model, 1e-2)
    assert iters["inner"] * 2 <= iters["stiffness"], iters
    assert iters["inner"] * 1.5 <= iters["one-shot"], iters


def test_parallel_correction_inner_energy():
    """With inner iterations (and the E x B current, flexible GMRES) the coupling step still conserves H."""
    model = _model(
        lam=0.0, solver="fgmres", precond="ParallelCorrection", parallel_inner_iters=20, initial_projection=False
    )
    prop = model.propagators.coupling
    energy_0 = prop.energy()
    for _ in range(3):
        prop(0.01)
        assert prop._solver._info["success"]
    assert abs(prop.energy() - energy_0) < 1e-11 * energy_0


@pytest.mark.mpi_skip
def test_parallel_inner_options():
    from struphy.propagators.drift_kinetic_maxwell_coupling import DriftKineticMaxwellCoupling

    Options = DriftKineticMaxwellCoupling.Options
    with pytest.raises(AssertionError, match="fcg"):
        Options(precond="ParallelCorrection", parallel_inner_iters=10, exb_current=False, solver="pcg")
    with pytest.raises(AssertionError, match="ParallelCorrection"):
        Options(parallel_inner_iters=10, solver="fgmres")
    with pytest.raises(AssertionError, match="symmetric"):
        Options(solver="fcg")
    Options(precond="ParallelCorrection", parallel_inner_iters=10, solver="fgmres")
