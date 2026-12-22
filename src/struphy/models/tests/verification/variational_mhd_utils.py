"""Helpers for the verification tests of the variational (linear, perturbative and full-f) MHD models with the
equilibria of a sheared and a homogeneous slab: allocation of the ideal models, initial perturbations, energy and
coefficient diagnostics, and the frequency of a standing wave."""

import functools
import os

import cunumpy as xp
from maybempi import MPI

from struphy import (
    DerhamOptions,
    EnvironmentOptions,
    FieldsBackground,
    Simulation,
    Time,
    domains,
    equils,
    grids,
    perturbations,
)
from struphy.linear_algebra.solver import NonlinearSolverParameters, SolverParameters
from struphy.models import ColdFluid
from struphy.propagators.base import Propagator

GAMMA = 5.0 / 3.0

# default solver tolerances (the nonlinear iterations stop at a residual of 1e-8); with much smaller tolerances the
# Jacobian solves break down once the iteration has converged
SOLVER = SolverParameters()
NONLIN = NonlinearSolverParameters()


def linear(model_class, **kwargs):
    """The linear version of a perturbative model class (a constructor with ``linear=True`` and ``kwargs``)."""
    constructor = functools.partial(model_class, linear=True, **kwargs)
    suffix = "".join(f"_{key}" for key, value in kwargs.items() if value)
    constructor.__name__ = f"{model_class.__name__}_linear{suffix}"
    return constructor


def linear_cn(model_class):
    """The linear version of a perturbative model class with one linear solve per substep (``crank_nicolson=True``)."""
    constructor = functools.partial(model_class, linear=True, crank_nicolson=True)
    constructor.__name__ = f"{model_class.__name__}_linear_cn"
    return constructor


def _fluid(model):
    """The fluid species: ``fluid`` in the variational fluid family (MHDWithQ), ``mhd`` in the variational linear MHD
    models."""
    return model.fluid if hasattr(model, "fluid") else model.mhd


def _variant(model):
    """The variant `model` of the variational density and pb/qb propagators of this model."""
    return model.propagators.variat_dens.model


def sheared_slab(num_elements=16):
    """Non-uniform equilibrium, periodic in x: B = B0 (e_z + a / (q(x) R0) e_y) with q(x) = q0 + q1 sin(2 pi x / a)
    and the pressure in force balance."""
    equil = equils.ShearedSlab(a=1.0, R0=3.0, B0=1.0, q0=1.05, q1=0.5, beta=1.0, q_kind=1)
    domain = domains.Cuboid(r1=1.0, r2=2 * xp.pi, r3=2 * xp.pi * 3.0)
    return equil, domain, (num_elements, 1, 1), (3, 1, 1)


def homogeneous_slab(B0=(0.0, 1.0, 1.0), Lz=10.0, num_elements=16):
    """Homogeneous equilibrium (beta = 1, n0 = 0.7), waves along z."""
    equil = equils.HomogenSlab(B0x=B0[0], B0y=B0[1], B0z=B0[2], beta=1.0, n0=0.7)
    domain = domains.Cuboid(r3=Lz)
    return equil, domain, (1, 1, num_elements), (1, 1, 3)


def allocate_ideal(
    tmp_path,
    name,
    model_class,
    setup,
    dt,
    perturb=None,
    implicit_weights=None,
    schur_precond="MassMatrixPreconditioner",
    weights=None,
):
    """Allocate an ideal model of `model_class` for the `setup` (equil, domain, num_elements, degree).

    `perturb(model)` adds the perturbations of the perturbative variables. The full-f model gets the equilibrium
    as background in addition. `implicit_weights` is passed to VariationalQBEvolve, VariationalAlfvenEvolve and
    VariationalSoundEvolve (None: their default), `schur_precond` to VariationalPBEvolve, VariationalAlfvenEvolve and
    VariationalLinearAlfvenEvolve,
    `weights` to VariationalLinearAlfvenEvolve and VariationalLinearSoundEvolve (None: their default; always
    "frozen" in the sound step of the q model). Models must be
    allocated and run one after the other, since they share the class attributes of Propagator (derham, ...)."""
    equil, domain, num_elements, degree = setup
    # the ideal models: the models of the variational fluid family (e.g. MHDWithQ, full-f) have no dissipation flags
    cls = getattr(model_class, "func", model_class)
    if isinstance(cls, type) and issubclass(cls, ColdFluid):
        model = model_class()
    else:
        model = model_class(with_viscosity=False, with_resistivity=False)
    variant = _variant(model)

    model.propagators.variat_dens.options = model.propagators.variat_dens.Options(
        solver_params=SOLVER, nonlin_solver=NONLIN
    )
    if hasattr(model.propagators, "variat_mom"):
        model.propagators.variat_mom.options = model.propagators.variat_mom.Options(
            solver_params=SOLVER, nonlin_solver=NONLIN
        )
    props = model.propagators
    if hasattr(props, "variat_lin_alfven"):
        cn_weights = {} if weights is None else {"weights": weights}
        props.variat_lin_alfven.options = props.variat_lin_alfven.Options(
            solver_params=SOLVER, schur_precond=schur_precond, **cn_weights
        )
        # the sound step of the q model has only the weights at t^n
        sound_weights = {"weights": "frozen"} if props.variat_lin_sound.model == "linear_q" else cn_weights
        props.variat_lin_sound.options = props.variat_lin_sound.Options(solver_params=SOLVER, **sound_weights)
    if hasattr(props, "variat_pb"):
        props.variat_pb.options = props.variat_pb.Options(
            solver_params=SOLVER, nonlin_solver=NONLIN, schur_precond=schur_precond
        )
    if hasattr(props, "variat_qb"):
        props.variat_qb.options = props.variat_qb.Options(
            solver_params=SOLVER, nonlin_solver=NONLIN, implicit_weights=implicit_weights
        )
    # the two substeps of split_sound=True (the Alfven step does not depend on the thermodynamic variable)
    if hasattr(props, "variat_alfven"):
        props.variat_alfven.options = props.variat_alfven.Options(
            solver_params=SOLVER,
            nonlin_solver=NONLIN,
            implicit_weights=implicit_weights,
            schur_precond=schur_precond,
        )
    if hasattr(props, "variat_sound"):
        props.variat_sound.options = props.variat_sound.Options(
            solver_params=SOLVER, nonlin_solver=NONLIN, implicit_weights=implicit_weights
        )

    if variant == "full_q":
        _fluid(model).density.add_background(FieldsBackground(type="FluidEquilibrium", variable="n3"))
        _fluid(model).sqrt_p.add_background(FieldsBackground(type="FluidEquilibrium", variable="q3"))
        model.em_fields.b_field.add_background(FieldsBackground(type="FluidEquilibrium", variable="b2"))

    if perturb is not None:
        perturb(model)

    # the same output folder on all ranks (pytest gives each rank its own tmp_path)
    comm = MPI.COMM_WORLD
    out_folder = comm.bcast(str(tmp_path) if comm.Get_rank() == 0 else None)

    sim = Simulation(
        model=model,
        env=EnvironmentOptions(path_out=os.path.join(out_folder, name)),
        time_opts=Time(dt=dt, Tend=dt),
        domain=domain,
        equil=equil,
        grid=grids.TensorProductGrid(num_elements=num_elements),
        derham_opts=DerhamOptions(degree=degree),
    )
    sim.allocate()
    return model


def state(model):
    """Local coefficient arrays of (rho, u, q or p, B), comparable between different simulations."""
    thermo = _fluid(model).sqrt_p if hasattr(_fluid(model), "sqrt_p") else _fluid(model).pressure
    return [
        var.spline.vector.toarray()
        for var in (_fluid(model).density, _fluid(model).velocity, thermo, model.em_fields.b_field)
    ]


def norm(arr):
    """Euclidean norm of a coefficient array distributed over the MPI ranks."""
    return float(xp.sqrt(MPI.COMM_WORLD.allreduce(float(xp.sum(arr**2)), op=MPI.SUM)))


def perturb_velocity(amp, direction="x", L=1.0):
    """Smooth perturbation of all (physical) velocity components, varying along x or z (length L of the domain)."""
    modes = "ls" if direction == "x" else "ns"
    lengths = {"Lx": L} if direction == "x" else {"Lz": L}

    def perturb(model):
        for comp, (mode, phase) in enumerate(((1, 0.0), (1, 1.0), (2, 2.0))):
            _fluid(model).velocity.add_perturbation(
                perturbations.ModesSin(
                    **{modes: (mode,)}, amps=(amp,), theta=(phase,), comp=comp, given_in_basis="physical", **lengths
                )
            )

    return perturb


def energy_history(model, dt, n_steps):
    """The total energy en_tot before and after each of n_steps time steps."""
    energies = []
    for _ in range(n_steps):
        model.update_scalar_quantities()
        energies.append(float(model.scalars.host_value("en_tot")[0]))
        model.integrate(dt)
    model.update_scalar_quantities()
    energies.append(float(model.scalars.host_value("en_tot")[0]))
    return energies


def standing_wave(tmp_path, model_class, setup, Lz, comp, amp, dt, n_steps):
    """Run a standing wave u_comp = amp sin(2 pi z / Lz) for n_steps steps (should cover more than a quarter period).

    Returns the final velocity coefficients and the frequency from the first zero of the projection of u(t) on u(0),
    which is cos(omega t) for a single wave."""
    model = allocate_ideal(
        tmp_path,
        f"{model_class.__name__}_{amp}",
        model_class,
        setup,
        dt,
        lambda m: _fluid(m).velocity.add_perturbation(
            perturbations.ModesSin(ns=(1,), amps=(amp,), comp=comp, Lz=Lz, given_in_basis="physical")
        ),
    )
    Mv = Propagator.mass_ops.Mv
    u0 = _fluid(model).velocity.spline.vector.copy()
    norm0 = Mv.dot_inner(u0, u0)
    proj = [1.0]
    for _ in range(n_steps):
        model.integrate(dt)
        proj.append(Mv.dot_inner(_fluid(model).velocity.spline.vector, u0) / norm0)
    proj = xp.array(proj)
    i = int(xp.argmax(proj < 0.0))
    assert i > 0, f"no zero crossing of the projection in {n_steps} steps: {proj}"
    t_zero = dt * (i - 1 + proj[i - 1] / (proj[i - 1] - proj[i]))
    return _fluid(model).velocity.spline.vector.toarray(), xp.pi / 2 / t_zero
