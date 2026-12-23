import os

import cunumpy as xp
import pytest
from maybempi import MPI

from struphy import EnvironmentOptions, Simulation, Time, equils, perturbations
from struphy.io.options import DerhamOptions
from struphy.linear_algebra.solver import SolverParameters
from struphy.models import LinearMHD
from struphy.propagators.background_current import BackgroundCurrent
from struphy.propagators.background_pressure_gradient import BackgroundPressureGradient
from struphy.propagators.base import Propagator
from struphy.propagators.magnetosonic import Magnetosonic
from struphy.propagators.sound_wave_linear import SoundWaveLinear
from struphy.topology import grids

TOL = 1e-13


def allocate_model(tmp_path, name, equil, b_space="Hdiv", bcs=None, noise=True):
    """A LinearMHD model with a velocity and pressure perturbation (noise, or smooth modes), allocated in the unit cube,
    with tight solver tolerances."""
    model = LinearMHD(b_space=b_space)
    if noise:
        for comp in range(3):
            model.mhd.velocity.add_perturbation(
                perturbations.Noise(direction="e1e2e3", amp=1e-2, seed=1234 + comp, comp=comp, given_in_basis="2")
            )
        model.mhd.pressure.add_perturbation(
            perturbations.Noise(direction="e1e2e3", amp=1e-2, seed=4321, comp=None, given_in_basis="3")
        )
    else:
        model.mhd.velocity.add_perturbation(
            perturbations.ModesCos(ls=(1,), ms=(1,), given_in_basis="2", comp=0, amps=(1e-2,))
        )
        model.mhd.velocity.add_perturbation(
            perturbations.ModesCos(ls=(1,), ns=(1,), given_in_basis="2", comp=2, amps=(1e-2,))
        )
        model.mhd.pressure.add_perturbation(perturbations.ModesCos(ms=(1,), ns=(1,), given_in_basis="3", amps=(1e-2,)))

    props = model.propagators
    props.sound.options = SoundWaveLinear.Options(solver_params=SolverParameters(tol=TOL))
    props.bg_current.options = BackgroundCurrent.Options(solver_params=SolverParameters(tol=TOL))
    props.shear_alf.options = props.shear_alf.Options(solver_params=SolverParameters(tol=TOL))

    sim = Simulation(
        model=model,
        env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), name)),
        time_opts=Time(dt=0.1, Tend=0.1),
        equil=equil,
        grid=grids.TensorProductGrid(num_elements=(8, 6, 4)),
        derham_opts=DerhamOptions(degree=(2, 2, 1)) if bcs is None else DerhamOptions(degree=(2, 2, 1), bcs=bcs),
    )
    sim.allocate()
    return model


def magnetosonic(model):
    """The (unsplit) magnetosonic step of the variables of an allocated LinearMHD model, which no longer contains it,
    with tight solver tolerances."""
    mag_sonic = Magnetosonic(b_field=model.em_fields.b_field)
    mag_sonic.variables.n = model.mhd.density
    mag_sonic.variables.u = model.mhd.velocity
    mag_sonic.variables.p = model.mhd.pressure
    mag_sonic.options = Magnetosonic.Options(solver_params=SolverParameters(tol=TOL))
    mag_sonic.allocate()
    return mag_sonic


def sound_energy(model):
    """Energy 1/2 u^T M2n u + 1/(2 gamma) p^T M3p_inv p conserved by the sound wave step."""
    mass_ops = Propagator.mass_ops
    u = model.mhd.velocity.spline.vector
    p = model.mhd.pressure.spline.vector
    return u.inner(mass_ops.M2n.dot(u)) / 2 + p.inner(mass_ops.M3p_inv.dot(p)) / (2 * 5 / 3)


@pytest.mark.mpi_skip
def test_options():
    options = SoundWaveLinear.Options()
    assert options.solver_params is not None and options.solver_params_M3.tol == 1e-14
    assert options.precond == "StiffnessPreconditioner"
    SoundWaveLinear.Options(precond="StiffnessPreconditioner")
    with pytest.raises(AssertionError):
        SoundWaveLinear.Options(solver="pbicgstab_wrong")
    with pytest.raises(AssertionError):
        SoundWaveLinear.Options(precond="NoSuchPreconditioner")
    with pytest.raises(AssertionError):
        SoundWaveLinear().variables.u = LinearMHD().mhd.pressure
    model = LinearMHD()
    assert list(vars(model.propagators)) == ["shear_alf", "bg_current", "bg_pressure", "sound"]
    assert model.propagators.bg_pressure.u_field is model.mhd.velocity
    assert model.propagators.bg_current.b_field is model.em_fields.b_field


@pytest.mark.parametrize("bcs", [None, (("free", "free"), None, None), (("dirichlet", "dirichlet"), None, None)])
def test_energy_conservation(tmp_path, bcs):
    """The sound wave step conserves its energy (to the solver tolerance) in an inhomogeneous equilibrium (p0 and rho0
    depend on x), while the kinetic and thermal energies change by much more."""
    equil = equils.ShearedSlab(beta=1.0, n1=2.0, n2=1.0, na=0.5)
    model = allocate_model(tmp_path, "energy", equil, bcs=bcs)
    sound = model.propagators.sound

    mass_ops = Propagator.mass_ops
    u = model.mhd.velocity.spline.vector
    energies = [sound_energy(model)]
    kinetic = [u.inner(mass_ops.M2n.dot(u)) / 2]
    for _ in range(10):
        sound(0.2)
        energies.append(sound_energy(model))
        kinetic.append(u.inner(mass_ops.M2n.dot(u)) / 2)
    energies = xp.array(energies)
    kinetic = xp.array(kinetic)

    rel_change = xp.max(xp.abs(energies - energies[0])) / energies[0]
    exchange = xp.max(xp.abs(kinetic - kinetic[0])) / energies[0]
    print(f"{bcs = }: relative energy change {rel_change:.2e}, relative energy exchange {exchange:.2e}")
    assert exchange > 1e-2
    assert rel_change < 1e-10


def test_agrees_with_magnetosonic(tmp_path):
    """In a homogeneous slab (grad p0 = 0, J0 = 0) the sound wave step and the magnetosonic step solve the same
    discrete system (M3p_inv = M3 / p0 and the basis projections of p0 are exact), so they agree to the solver
    tolerances, and the background steps do nothing."""
    equil = equils.HomogenSlab(B0x=0.3, B0z=1.0, beta=2.0, n0=0.7)
    dt = 0.3

    model = allocate_model(tmp_path, "split", equil, noise=False)
    # a non-zero magnetic field perturbation, on which J0 = 0 exerts no force
    b = model.mhd.velocity.spline.vector.copy(out=model.em_fields.b_field.spline.vector)
    b.update_ghost_regions()
    u0 = model.mhd.velocity.spline.vector.toarray().copy()
    p0 = model.mhd.pressure.spline.vector.toarray().copy()
    model.propagators.bg_current(dt)
    model.propagators.bg_pressure(dt)
    assert xp.max(xp.abs(model.mhd.velocity.spline.vector.toarray() - u0)) < 1e-12 * xp.max(xp.abs(u0))
    assert xp.max(xp.abs(model.mhd.pressure.spline.vector.toarray() - p0)) < 1e-12 * xp.max(xp.abs(p0))
    model.propagators.sound(dt)
    split = [var.spline.vector.toarray().copy() for var in (model.mhd.density, model.mhd.velocity, model.mhd.pressure)]

    model = allocate_model(tmp_path, "combined", equil, noise=False)
    magnetosonic(model)(dt)
    combined = [var.spline.vector.toarray() for var in (model.mhd.density, model.mhd.velocity, model.mhd.pressure)]

    for name, a, b in zip(("n", "u", "p"), split, combined):
        diff = xp.max(xp.abs(a - b)) / xp.max(xp.abs(b))
        print(f"{name}: relative difference {diff:.2e}")
        assert xp.max(xp.abs(b)) > 0.0
        assert diff < 1e-9


def _changes(model, props, dt):
    """Changes of u and p (as arrays) by the given propagators applied in sequence, and the change by each one."""
    u = model.mhd.velocity.spline.vector
    p = model.mhd.pressure.spline.vector
    u0, p0 = u.toarray().copy(), p.toarray().copy()
    single = []
    for prop in props:
        u_before, p_before = u.toarray().copy(), p.toarray().copy()
        prop(dt)
        single.append((u.toarray() - u_before, p.toarray() - p_before))
    return u.toarray() - u0, p.toarray() - p0, single


def _set_b_from_u(model):
    """Magnetic field perturbation (2-form) equal to the velocity perturbation."""
    b = model.mhd.velocity.spline.vector.copy(out=model.em_fields.b_field.spline.vector)
    b.update_ghost_regions()


class _Scaled:
    """A propagator called with a fraction of the time step."""

    def __init__(self, prop, fraction):
        self.prop = prop
        self.fraction = fraction

    def __call__(self, dt):
        self.prop(self.fraction * dt)


def _group(model):
    """The symmetric (Strang) block of the compressional steps of LinearMHD: bg_current(dt/2) bg_pressure(dt/2)
    sound(dt) bg_pressure(dt/2) bg_current(dt/2)."""
    props = model.propagators
    half = (_Scaled(props.bg_current, 0.5), _Scaled(props.bg_pressure, 0.5))
    return half + (props.sound,) + half[::-1]


def test_split_agrees_with_magnetosonic_inhomogeneous(tmp_path):
    """In a sheared slab (grad p0 != 0, J0 != 0, rho0 non-uniform), one small step of the symmetric block of the split
    propagators (background current, background pressure gradient, sound wave) changes u and p like the magnetosonic
    step, up to the difference of the spatial discretizations (weak vs. projected pressure equation) and O(dt^3). The
    background steps contribute much more than this difference, so a wrong sign or operator in them fails the test."""
    equil = equils.ShearedSlab(beta=1.0, n1=2.0, n2=1.0, na=0.5, R0=1.0)
    bcs = (("free", "free"), None, None)
    dt = 1e-3

    model = allocate_model(tmp_path, "split_inhom", equil, bcs=bcs, noise=False)
    _set_b_from_u(model)
    du_s, dp_s, single = _changes(model, _group(model), dt)
    du_current = single[0][0] + single[4][0]
    dp_gradient = single[1][1] + single[3][1]

    model = allocate_model(tmp_path, "combined_inhom", equil, bcs=bcs, noise=False)
    _set_b_from_u(model)
    du_c, dp_c, _ = _changes(model, (magnetosonic(model),), dt)

    def rel(a, b):
        return xp.max(xp.abs(a)) / xp.max(xp.abs(b))

    diff_u, diff_p = rel(du_s - du_c, du_c), rel(dp_s - dp_c, dp_c)
    contrib_u, contrib_p = rel(du_current, du_c), rel(dp_gradient, dp_c)
    print(f"{diff_u = :.2e}, {diff_p = :.2e}, {contrib_u = :.2e}, {contrib_p = :.2e}")
    assert diff_u < 0.05 and diff_p < 0.05
    assert contrib_u > 4 * diff_u and contrib_p > 4 * diff_p


def test_group_second_order_inhomogeneous(tmp_path):
    """Self-convergence in dt of the symmetric block of the compressional steps of LinearMHD (strang_groups) in a
    sheared slab (grad p0 != 0, J0 != 0, the steps do not commute): second order in time. (The first order of the
    Lie-Trotter sequence of the three steps shows at larger time steps, e.g. in the frequency of the TAE of the
    LinearMHD example lowmode_tae at dt = 1.)"""
    equil = equils.ShearedSlab(beta=1.0, n1=2.0, n2=1.0, na=0.5, R0=1.0)
    model = allocate_model(tmp_path, "order", equil, bcs=(("free", "free"), None, None), noise=False)
    _set_b_from_u(model)
    assert [name for name, _ in model.propagator_calls(1.0)][1:] == [
        "bg_current",
        "bg_pressure",
        "sound",
        "bg_pressure",
        "bg_current",
    ]
    u, p = model.mhd.velocity.spline.vector, model.mhd.pressure.spline.vector
    u0, p0 = u.copy(), p.copy()
    T = 0.01

    def final(steps):
        u0.copy(out=u)
        p0.copy(out=p)
        u.update_ghost_regions()
        p.update_ghost_regions()
        for _ in range(steps):
            for prop in _group(model):
                prop(T / steps)
        return xp.concatenate((u.toarray(), p.toarray()))

    finals = [final(steps) for steps in (2, 4, 8, 16)]
    comm = MPI.COMM_WORLD
    diffs = [float(xp.max(xp.abs(a - b))) for a, b in zip(finals[:-1], finals[1:])]
    if comm.Get_size() > 1:
        diffs = [comm.allreduce(d, op=MPI.MAX) for d in diffs]
    rates = [float(xp.log2(d0 / d1)) for d0, d1 in zip(diffs[:-1], diffs[1:])]
    print(f"{diffs = }, {rates = }")
    assert all(abs(rate - 2) < 0.15 for rate in rates)


@pytest.mark.parametrize("b_space", ["Hdiv", "Hcurl"])
def test_split_model_energy_homogeneous(tmp_path, b_space):
    """LinearMHD conserves the total perturbed energy in a homogeneous slab (the background steps
    vanish, the shear-Alfven and sound wave steps are energy conserving; with b_space="Hcurl" the default unprojected
    shear-Alfven step damps, so only the energy change of the other steps is checked there)."""
    equil = equils.HomogenSlab(B0x=0.3, B0z=1.0, beta=2.0, n0=0.7)
    model = allocate_model(tmp_path, f"split_{b_space}", equil, b_space=b_space)
    model.em_fields.b_field.spline.vector *= 0.0
    mass_ops = Propagator.mass_ops
    M_b = mass_ops.M1 if b_space == "Hcurl" else mass_ops.M2

    def total_energy():
        b = model.em_fields.b_field.spline.vector
        return sound_energy(model) + b.inner(M_b.dot(b)) / 2

    e0 = total_energy()
    changes = []
    for _ in range(5):
        for name, prop in vars(model.propagators).items():
            e_before = total_energy()
            prop(0.2)
            if b_space == "Hdiv" or name != "shear_alf":
                changes.append(abs(total_energy() - e_before) / e0)
    print(f"{b_space = }: max relative energy change per step {max(changes):.2e}")
    assert max(changes) < 1e-10


def sound_step(
    out_folder, name, precond, monkeypatch, dts, polar=False, beta=1.0, num_elements=(4, 6, 4), kernel_correction="auto"
):
    """Sound wave steps of sizes ``dts`` with the preconditioner ``precond`` (smooth initial perturbation): the
    propagator, the energies before and after, the final velocity and the PCG iterations of every step. On a slab with
    an inhomogeneous equilibrium, or with ``polar`` on a polar cylinder (screw pinch with plasma beta ``beta``, grid
    ``num_elements``); ``kernel_correction`` is the option of the Kronecker preconditioner."""
    from struphy import domains
    from struphy.linear_algebra.schur_solver import SchurSolver

    model = LinearMHD()
    model.mhd.velocity.add_perturbation(
        perturbations.ModesCos(ls=(1,), ms=(1,), given_in_basis="2", comp=0, amps=(1e-2,))
    )
    model.mhd.velocity.add_perturbation(
        perturbations.ModesSin(ls=(2,), ms=(1,), ns=(1,), given_in_basis="2", comp=2, amps=(1e-2,))
    )
    # precond "cg": the solver cg (no preconditioner) with the default precond option
    model.propagators.sound.options = (
        SoundWaveLinear.Options(solver="cg", solver_params=SolverParameters(tol=1e-12, maxiter=1000))
        if precond == "cg"
        else SoundWaveLinear.Options(
            precond=precond,
            kernel_correction=kernel_correction,
            solver_params=SolverParameters(tol=1e-12, maxiter=1000),
        )
    )
    if polar:
        geometry = {
            "domain": domains.IGAPolarCylinder(num_elements=num_elements[:2], degree=(2, 2), a=1.0, Lz=4.0),
            "equil": equils.ScrewPinch(a=1.0, R0=4.0 / (2 * xp.pi), B0=1.0, beta=beta),
            "grid": grids.TensorProductGrid(num_elements=num_elements),
            "derham_opts": DerhamOptions(degree=(2, 2, 2), bcs=(("free", "dirichlet"), None, None), polar_splines=True),
        }
    else:
        geometry = {
            "equil": equils.ShearedSlab(beta=beta, n1=2.0, n2=1.0, na=0.5),
            "grid": grids.TensorProductGrid(num_elements=(8, 6, 4)),
            "derham_opts": DerhamOptions(degree=(2, 2, 1), bcs=(("dirichlet", "dirichlet"), None, None)),
        }
    sim = Simulation(
        model=model,
        env=EnvironmentOptions(path_out=os.path.join(out_folder, f"{name}_{precond}_{kernel_correction}")),
        time_opts=Time(dt=dts[0], Tend=dts[0]),
        **geometry,
    )
    sim.allocate()
    sound = model.propagators.sound

    niter = []
    call = SchurSolver.__call__

    def recording_call(self, *args, **kwargs):
        out = call(self, *args, **kwargs)
        niter.append(out[1]["niter"])
        return out

    monkeypatch.setattr(SchurSolver, "__call__", recording_call)
    energy_0 = sound_energy(model)
    for dt in dts:
        sound(dt)
    monkeypatch.undo()
    return sound, energy_0, sound_energy(model), model.mhd.velocity.spline.vector.toarray(), niter


def test_stiffness_preconditioner(mpi_out_folder, monkeypatch):
    """The Kronecker preconditioner of the Schur complement M2n + gamma dt^2/4 D^T M3p D (with the kernel correction,
    at beta = 1) gives the step of the mass matrix preconditioner with fewer iterations, conserves the energy and is
    rebuilt when the time step changes; solver="cg" (without preconditioner) gives the same step."""
    from struphy.feec.preconditioner import StiffnessPreconditioner

    dts = (0.5, 0.25)
    results = {}
    for precond in ("MassMatrixPreconditioner", "StiffnessPreconditioner", "cg"):
        sound, e_0, e_1, u, niter = sound_step(mpi_out_folder, "tp", precond, monkeypatch, dts, kernel_correction=True)
        if precond == "cg":
            assert sound._precond is None
        assert abs(e_1 - e_0) < 1e-9 * e_0
        results[precond] = (u, niter)
        if precond == "StiffnessPreconditioner":
            assert isinstance(sound._schur_solver.precond, StiffnessPreconditioner)
            assert sound._schur_pc.dt == dts[-1]

    u_mass, n_mass = results["MassMatrixPreconditioner"]
    u_stiff, n_stiff = results["StiffnessPreconditioner"]
    print(f"iterations: mass {n_mass}, stiffness {n_stiff}")
    assert xp.linalg.norm(u_stiff - u_mass) < 1e-8 * xp.linalg.norm(u_mass)
    assert sum(n_stiff) < sum(n_mass)
    assert xp.linalg.norm(results["cg"][0] - u_mass) < 1e-8 * xp.linalg.norm(u_mass)


def test_kernel_correction_auto(mpi_out_folder, monkeypatch):
    """kernel_correction="auto" (default): for a new time step, the first solve is without and the second with the
    kernel correction; the faster one (with it, at beta = 1) is kept for the further steps with that time step, and the
    trial restarts when the time step changes. The steps agree with those of the mass matrix preconditioner."""
    dts = (0.5, 0.5, 0.5, 0.25, 0.25, 0.25)
    sound, e_0, e_1, u, niter = sound_step(mpi_out_folder, "auto", "StiffnessPreconditioner", monkeypatch, dts)
    *_, u_mass, _ = sound_step(mpi_out_folder, "auto", "MassMatrixPreconditioner", monkeypatch, dts)
    print(f"iterations with kernel_correction='auto': {niter}")
    assert abs(e_1 - e_0) < 1e-9 * e_0
    assert xp.linalg.norm(u - u_mass) < 1e-8 * xp.linalg.norm(u_mass)
    for first in (0, 3):
        without, with_, kept = niter[first : first + 3]
        assert with_ < without and kept <= with_ + 1
    assert sound._schur_pc.kernel_correction_active is True and sound._schur_pc.trial is None
    with pytest.raises(AssertionError):
        SoundWaveLinear.Options(kernel_correction="yes")


def test_stiffness_preconditioner_polar(mpi_out_folder, monkeypatch):
    """With polar splines, the default is the 2D x 1D Kronecker preconditioner of the Schur complement: the step of the
    polar mass matrix preconditioner with fewer iterations (17 instead of 42 on 8 x 12 x 4 elements), energy
    conserving."""
    from struphy.feec.preconditioner import PolarKroneckerBlockPreconditioner

    results = {}
    for precond in ("PolarMassMatrixPreconditioner", "StiffnessPreconditioner"):
        sound, e_0, e_1, u, niter = sound_step(
            mpi_out_folder, "polar", precond, monkeypatch, (0.5,), polar=True, num_elements=(8, 12, 4)
        )
        assert abs(e_1 - e_0) < 1e-9 * e_0
        results[precond] = (u, niter)
    assert isinstance(sound._schur_solver.precond, PolarKroneckerBlockPreconditioner)

    u_mass, n_mass = results["PolarMassMatrixPreconditioner"]
    u_stiff, n_stiff = results["StiffnessPreconditioner"]
    print(f"iterations: polar mass {n_mass}, polar Kronecker {n_stiff}")
    assert xp.linalg.norm(u_stiff - u_mass) < 1e-8 * xp.linalg.norm(u_mass)
    assert sum(n_stiff) < sum(n_mass)
