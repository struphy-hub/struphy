"""Linear variational MHD (``VariationalLinearMHD``, and the q model with ``crank_nicolson=True``), the forces of the second-order
terms being the adjoints of their transports, with midpoint (``weights="midpoint"``) or frozen weights: exact energy conservation (up to the solver
tolerance) of every substep and of the full step, and the stability of the sound waves of the p model, which grow with
the frozen weight."""

import logging

import numpy as np
import pytest

from struphy import set_logging_level

set_logging_level(logging.WARNING)

# tolerance of the linear solvers, and the accepted relative energy error after the steps
NUM_EL = (6, 4, 2)
SOLVER_TOL = 1e-13
ENERGY_TOL = 1e-10


def _setup(
    thermo: str,
    u_space: str,
    weights: str = None,
    homogeneous: bool = False,
    noise_b: bool = True,
    dirichlet: bool = False,
):
    """Ideal linear model on a Colella mapping (non-constant metric) with a sheared slab equilibrium (non-uniform B0,
    p0, n0), or on a cuboid with a homogeneous equilibrium, and a random initial perturbation. ``weights=None``: the
    defaults of the propagators (midpoint, frozen in the sound step of the q model)."""
    from struphy import DerhamOptions, FieldsBackground, Simulation, domains, equils, grids, perturbations
    from struphy.linear_algebra.solver import SolverParameters
    from struphy.models import VariationalLinearMHD, VariationalPerturbativeMHD_with_q

    ideal = {"with_viscosity": False, "with_resistivity": False}
    if thermo == "q":
        model = VariationalPerturbativeMHD_with_q(linear=True, crank_nicolson=True, u_space=u_space, **ideal)
    else:
        model = VariationalLinearMHD(u_space=u_space, **ideal)
    thermo_var = model.mhd.sqrt_p if thermo == "q" else model.mhd.pressure

    if homogeneous:
        domain = domains.Cuboid(l1=0.0, r1=1.0, l2=0.0, r2=1.0, l3=0.0, r3=1.0)
        equil = equils.HomogenSlab(B0x=0.0, B0y=0.0, B0z=1.0, beta=1.0, n0=1.0)
    else:
        domain = domains.Colella(alpha=0.1, Lx=1.0, Ly=1.0, Lz=1.0)
        equil = equils.ShearedSlab(a=1.0, R0=1.0, n1=0.4, n2=0.0, na=0.5, beta=0.6)
    sim = Simulation(
        model=model,
        domain=domain,
        equil=equil,
        grid=grids.TensorProductGrid(num_elements=NUM_EL),
        derham_opts=DerhamOptions(
            degree=(2, 2, 1), bcs=(("dirichlet", "dirichlet"), None, None) if dirichlet else (None, None, None)
        ),
    )

    lin = SolverParameters(tol=SOLVER_TOL, maxiter=3000)
    props = model.propagators
    props.variat_lin_alfven.options = props.variat_lin_alfven.Options(weights=weights or "midpoint", solver_params=lin)
    sound_weights = "frozen" if thermo == "q" else weights
    props.variat_lin_sound.options = props.variat_lin_sound.Options(weights=sound_weights, solver_params=lin)

    model.mhd.density.add_background(FieldsBackground())
    thermo_var.add_background(FieldsBackground())
    for comp in range(3):
        model.mhd.velocity.add_perturbation(
            perturbations.Noise(direction="e1e2e3", amp=1e-2, comp=comp, seed=10 + comp)
        )
        if noise_b:
            model.em_fields.b_field.add_perturbation(
                perturbations.Noise(direction="e1e2e3", amp=1e-2, comp=comp, seed=20 + comp)
            )
    thermo_var.add_perturbation(perturbations.Noise(direction="e1e2e3", amp=1e-2, comp=None, seed=30))

    sim.allocate()
    return model


def _energy(model):
    model.scalars.update()
    return float(np.squeeze(model.scalars.host_value("en_tot")))


@pytest.mark.parametrize("dirichlet", [False, True])
@pytest.mark.parametrize("weights", ["midpoint", "frozen"])
@pytest.mark.parametrize("u_space", ["H1vec", "Hdiv"])
@pytest.mark.parametrize("prop_name", ["variat_lin_alfven", "variat_lin_sound"])
def test_substep_energy(prop_name: str, u_space: str, weights: str, dirichlet: bool):
    """Each substep of the p model alone conserves the energy (the work of the force of the second-order term equals
    the change of its energy), periodic and with Dirichlet boundary conditions in eta1."""
    model = _setup("p", u_space, weights=weights, dirichlet=dirichlet)
    prop = getattr(model.propagators, prop_name)
    model.scalars.update()
    aux = "en_mag_2" if prop_name == "variat_lin_alfven" else "en_thermo"
    en0 = _energy(model)
    aux0 = float(np.squeeze(model.scalars.host_value(aux)))
    for _ in range(3):
        prop(0.05)
    en1 = _energy(model)
    aux1 = float(np.squeeze(model.scalars.host_value(aux)))
    # the auxiliary energy takes part in the exchange
    assert abs(aux1 - aux0) > 1e-6 * abs(en0)
    assert abs(en1 - en0) / abs(en0) < ENERGY_TOL, f"relative energy error {abs(en1 - en0) / abs(en0):.3e}"


@pytest.mark.parametrize("u_space", ["H1vec", "Hdiv"])
@pytest.mark.parametrize("thermo", ["q", "p"])
def test_midpoint_energy(thermo: str, u_space: str):
    """All propagators of the ideal linear model with midpoint weights conserve the energy."""
    model = _setup(thermo, u_space)
    en0 = _energy(model)
    u0 = model.mhd.velocity.spline.vector.copy()
    for _ in range(3):
        for prop in vars(model.propagators).values():
            prop(0.05)
    en1 = _energy(model)
    du = model.mhd.velocity.spline.vector - u0
    assert du.inner(du) > 0.0
    assert abs(en1 - en0) / abs(en0) < ENERGY_TOL, f"relative energy error {abs(en1 - en0) / abs(en0):.3e}"


def test_p_sound_stable():
    """Sound waves of the p model (u in Hdiv, homogeneous equilibrium, large time step): the velocity and pressure stay
    bounded with midpoint weights and grow with the frozen weight (in both cases the energy with the auxiliary
    variable is conserved)."""

    def amplitude(weights):
        model = _setup("p", "Hdiv", weights=weights, homogeneous=True, noise_b=False)
        sound = model.propagators.variat_lin_sound
        u, p = model.mhd.velocity.spline.vector, model.mhd.pressure.spline.vector
        norm0 = u.inner(u) + p.inner(p)
        for _ in range(40):
            sound(0.2)
        return (u.inner(u) + p.inner(p)) / norm0

    # |u|^2 + |p|^2 is not the conserved energy: it changes by a bounded factor with midpoint weights
    assert amplitude("midpoint") < 5.0
    assert amplitude("frozen") > 1e3


@pytest.mark.mpi_skip
@pytest.mark.parametrize("prop_name", ["VariationalLinearAlfvenEvolve", "VariationalLinearSoundEvolve"])
def test_midpoint_options(prop_name: str):
    """weights="midpoint" (the default, except in the sound step of the q model) chooses the non-symmetric solver and
    rejects the symmetric ones; the frozen weight the symmetric one."""
    from struphy import propagators

    cls = getattr(propagators, prop_name)
    Options = cls.Options
    with pytest.raises(AssertionError):
        Options(weights="midpoint", solver="pcg")
    with pytest.raises(AssertionError):
        Options(weights="implicit")
    if prop_name == "VariationalLinearAlfvenEvolve":
        assert Options().weights == "midpoint" and Options().solver == "rpbicgstab"
        assert Options(weights="frozen").solver == "pcg"
        return

    # the sound step: the defaults depend on the variant (resolved in allocate)
    def resolved(model: str, **options):
        prop = cls(model=model)
        prop.options = Options(**options)
        return prop._resolve_weights_solver()

    assert resolved("linear_q") == ("frozen", "pcg")
    with pytest.raises(AssertionError):
        resolved("linear_q", weights="midpoint")
    assert resolved("linear_p") == ("midpoint", "rpbicgstab")
    assert resolved("linear_p", weights="frozen") == ("frozen", "pcg")


@pytest.mark.parametrize("dirichlet", [False, True])
@pytest.mark.parametrize("u_space", ["H1vec", "Hdiv"])
def test_alfven_midpoint_one_solve(u_space: str, dirichlet: bool):
    """One linear solve of the Alfven step with midpoint weights satisfies the midpoint equations with the exact,
    matrix-free second-order force T[b^{n+1/2}]^T M2 b0 (the matrix of TransportAdjointMatrix makes the system
    linear and exact)."""
    from struphy.feec.variational_utilities import Hdiv0_transport_operator
    from struphy.propagators.base import Propagator

    model = _setup("p", u_space, weights="midpoint", dirichlet=dirichlet)
    prop = model.propagators.variat_lin_alfven
    mass_ops = Propagator.mass_ops
    dt = 0.1
    un = model.mhd.velocity.spline.vector.copy()
    bn = model.em_fields.b_field.spline.vector.copy()
    prop(dt)
    un1 = model.mhd.velocity.spline.vector
    bn1 = model.em_fields.b_field.spline.vector

    u12 = (un + un1) * 0.5
    b12 = (bn + bn1) * 0.5
    TwT = Hdiv0_transport_operator(Propagator.derham, u_space=u_space, phys_domain=Propagator.domain).T
    TwT.update_coeffs(b12)
    lf0 = mass_ops.M2.dot(Propagator.projected_equil.b2) * (-1.0)
    # momentum and induction residuals of the midpoint rule
    res_u = prop._Mrho.dot(un1 - un) + (prop._T0T.dot(mass_ops.M2.dot(b12) * (-1.0)) + TwT.dot(lf0)) * dt
    res_b = bn1 - bn + prop._T0.dot(u12) * dt
    u_form = Propagator.derham.space_to_form[u_space]
    res_u = Propagator.derham.boundary_ops[u_form].dot(res_u)
    scale_u = prop._Mrho.dot(un1 - un)
    rel_u = np.sqrt(res_u.inner(res_u) / scale_u.inner(scale_u))
    rel_b = np.sqrt(res_b.inner(res_b) / (bn1 - bn).inner(bn1 - bn))
    assert rel_u < 1e-9, rel_u
    assert rel_b < 1e-9, rel_b


if __name__ == "__main__":
    test_p_sound_stable()
