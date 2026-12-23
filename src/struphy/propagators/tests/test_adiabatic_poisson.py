import logging

import cunumpy as xp
import pytest
from maybempi import MPI

from struphy import domains, equils
from struphy.feec.mass import WeightedMassOperators
from struphy.feec.psydac_derham import Derham
from struphy.io.options import DerhamOptions
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable
from struphy.propagators.adiabatic_poisson_solve import AdiabaticPoissonSolve
from struphy.propagators.base import Propagator
from struphy.propagators.gyrokinetic_poisson_solve import GyrokineticPoissonSolve
from struphy.propagators.implicit_diffusion import ImplicitDiffusion
from struphy.propagators.poisson_solve import PoissonSolve
from struphy.topology.grids import TensorProductGrid

logger = logging.getLogger("struphy")

comm = MPI.COMM_WORLD

Lx, Ly, Lz = 2.0, 1.0, 3.0

# HomogenSlab with p = beta / 2 = 1 and n0 = 2, i.e. T0 = p / n0 = 0.5 and n0 / T0 = 4
N0 = 2.0
N0_OVER_T0 = 4.0


def _setup(num_elements, degree):
    """Periodic Cuboid with a HomogenSlab equilibrium; sets the class attributes of Propagator."""
    domain = domains.Cuboid(l1=0.0, r1=Lx, l2=0.0, r2=Ly, l3=0.0, r3=Lz)
    eq_mhd = equils.HomogenSlab(B0z=1.0, beta=2.0, n0=N0)
    eq_mhd.domain = domain

    grid = TensorProductGrid(num_elements=num_elements)
    derham = Derham(grid, DerhamOptions(degree=degree), comm=comm)

    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = WeightedMassOperators(derham, domain, eq_mhd=eq_mhd)

    phi = FEECVariable(space="H1")
    phi.allocate(derham=derham, domain=domain)
    return domain, phi


def _max_error(domain, phi, sol_xyz):
    e1 = xp.linspace(0.0, 1.0, 21)
    e3 = xp.linspace(0.0, 1.0, 21)
    num = domain.push(phi.spline, e1, 0.5, e3, kind="0")
    x, y, z = domain(e1, 0.5, e3)
    exact = sol_xyz(x, y, z)
    return xp.max(xp.abs(num - exact)) / xp.max(xp.abs(exact))


def _pulled(domain, fun_xyz):
    def fun(e1, e2, e3):
        return domain.pull(fun_xyz, e1, e2, e3, kind="0", squeeze_out=False)

    return fun


SOLVER_PARAMS = SolverParameters(tol=1.0e-13, maxiter=3000)


def test_implicit_diffusion_without_diffusion_term():
    """With diffusion_mat=None and stab_mat="M0ad_withT" the solve is the weighted L2 projection
    sigma_1 * n0/T0 * phi = rho."""
    domain, phi = _setup([16, 1, 1], [3, 1, 1])
    sigma_1 = 0.7

    def rho_xyz(x, y, z):
        return xp.sin(2 * xp.pi / Lx * x) + 0.5

    def sol_xyz(x, y, z):
        return rho_xyz(x, y, z) / (sigma_1 * N0_OVER_T0)

    solver = ImplicitDiffusion(rho=_pulled(domain, rho_xyz))
    solver.variables.phi = phi
    solver.options = solver.Options(
        sigma_1=sigma_1,
        sigma_3=1.0,
        stab_mat="M0ad_withT",
        diffusion_mat=None,
        precond="MassMatrixPreconditioner",  # an M0-based preconditioner is allowed without diffusion
        solver_params=SOLVER_PARAMS,
    )
    solver.allocate()
    assert not solver.operator_is_singular
    solver(1.0)

    err = _max_error(domain, phi, sol_xyz)
    logger.info(f"{err =}")
    assert err < 1e-4


@pytest.mark.parametrize("which_geometry", [None, "cylindrical"])
def test_adiabatic_poisson_with_vacuum_term(which_geometry):
    """Manufactured solution of (1/(Z eps^2)) n0/T0 (phi - <phi>) - (1/alpha^2) Delta phi = rho / eps,
    where <phi> is the average over eta3 (cylindrical) or zero."""
    domain, phi = _setup([16, 1, 16], [3, 1, 3])
    epsilon, alpha, Z = 0.5, 2.0, 2
    kx, kz = 2 * xp.pi / Lx, 2 * xp.pi / Lz

    def sol_xyz(x, y, z):
        return xp.sin(kx * x) * (1.0 + xp.cos(kz * z))

    def sol_avg_xyz(x, y, z):
        return xp.sin(kx * x) if which_geometry == "cylindrical" else 0.0 * x

    def rho_xyz(x, y, z):
        laplace = -(kx**2) * xp.sin(kx * x) * (1.0 + xp.cos(kz * z)) - kz**2 * xp.sin(kx * x) * xp.cos(kz * z)
        adiabatic = N0_OVER_T0 / (Z * epsilon**2) * (sol_xyz(x, y, z) - sol_avg_xyz(x, y, z))
        return epsilon * (adiabatic - laplace / alpha**2)

    solver = AdiabaticPoissonSolve(rho=_pulled(domain, rho_xyz), epsilon=epsilon, alpha=alpha, Z=Z)
    solver.variables.phi = phi
    solver.options = solver.Options(
        quasi_neutral=False,
        which_geometry=which_geometry,
        precond=None,
        solver_params=SOLVER_PARAMS,
    )
    solver.allocate()
    solver(1.0)

    err = _max_error(domain, phi, sol_xyz)
    logger.info(f"{which_geometry =}, {err =}")
    assert err < 1e-3


def test_adiabatic_poisson_quasi_neutral():
    """In the quasi-neutral limit phi = Z eps T0/n0 rho (default options)."""
    domain, phi = _setup([16, 1, 1], [3, 1, 1])
    epsilon, Z = 0.1, 1

    def rho_xyz(x, y, z):
        return xp.cos(2 * xp.pi / Lx * x)

    def sol_xyz(x, y, z):
        return Z * epsilon / N0_OVER_T0 * rho_xyz(x, y, z)

    solver = AdiabaticPoissonSolve(rho=_pulled(domain, rho_xyz), epsilon=epsilon, alpha=1e-3, Z=Z)
    solver.variables.phi = phi
    solver.allocate()
    solver(1.0)

    err = _max_error(domain, phi, sol_xyz)
    logger.info(f"{err =}")
    assert err < 1e-4


@pytest.mark.parametrize("which_geometry", [None, "cylindrical"])
@pytest.mark.parametrize("cls", [GyrokineticPoissonSolve, AdiabaticPoissonSolve])
def test_gyrokinetic_poisson_average(which_geometry, cls):
    """GyrokineticPoissonSolve, and AdiabaticPoissonSolve with the polarization term, with and without the
    flux-surface average, for a solution that does not depend on eta3:
    (1/(Z eps^2)) n0/T0 (phi - <phi>) - div_perp(n0/|B0|^2 grad_perp phi) = rho / eps, with <phi> = phi for
    the average over eta3 ("cylindrical") and <phi> = 0 without average (None)."""
    domain, phi = _setup([16, 16, 1], [3, 3, 1])
    epsilon, Z = 0.5, 1
    kx, ky = 2 * xp.pi / Lx, 2 * xp.pi / Ly
    # n0 / |B0|^2 of the HomogenSlab of _setup
    n0_over_B2 = N0

    def sol_xyz(x, y, z):
        return xp.sin(kx * x) * xp.cos(ky * y)

    def rho_xyz(x, y, z):
        adiabatic = N0_OVER_T0 / (Z * epsilon**2) * sol_xyz(x, y, z) if which_geometry is None else 0.0 * x
        return epsilon * (adiabatic + n0_over_B2 * (kx**2 + ky**2) * sol_xyz(x, y, z))

    solver = cls(rho=_pulled(domain, rho_xyz), epsilon=epsilon, Z=Z)
    solver.variables.phi = phi
    if cls is AdiabaticPoissonSolve:
        solver.options = solver.Options(polarization=True, which_geometry=which_geometry, solver_params=SOLVER_PARAMS)
    else:
        solver.options = solver.Options(which_geometry=which_geometry, solver_params=SOLVER_PARAMS)
    solver.allocate()
    solver(1.0)

    e1 = xp.linspace(0.0, 1.0, 21)
    e2 = xp.linspace(0.0, 1.0, 21)
    num = domain.push(phi.spline, e1, e2, 0.5, kind="0")
    x, y, z = domain(e1, e2, 0.5)
    exact = sol_xyz(x, y, z)
    err = xp.max(xp.abs(num - exact)) / xp.max(xp.abs(exact))
    logger.info(f"{which_geometry =}, {err =}")
    assert err < 1e-3


@pytest.mark.parametrize(
    "cls, precond",
    [(GyrokineticPoissonSolve, None), (GyrokineticPoissonSolve, "MultiGrid"), (AdiabaticPoissonSolve, None)],
)
def test_gyrokinetic_poisson_singular(cls, precond):
    """With the average over eta3 and periodic boundary conditions in all directions, the whole system
    (1/(Z eps^2)) n0/T0 (phi - <phi>) - div_perp(n0/|B0|^2 grad_perp phi) = rho / eps is singular (the constants
    are in its kernel). A uniform net charge in rho is removed and the mean of phi is fixed to zero, so the
    solution is that of the neutral rho; without the fix, phi was amplified roundoff (issue #856). The solution
    has a zonal part (independent of eta3) and a non-zonal part (with the adiabatic response)."""
    domain, phi = _setup([16, 16, 8], [3, 3, 2])
    epsilon, Z = 0.5, 1
    kx, ky, kz = 2 * xp.pi / Lx, 2 * xp.pi / Ly, 2 * xp.pi / Lz
    n0_over_B2 = N0
    net_charge = 0.3

    def zonal(x, y, z):
        return xp.sin(kx * x) * xp.cos(ky * y)

    def nonzonal(x, y, z):
        return 0.5 * xp.cos(kx * x) * xp.sin(kz * z)

    def sol_xyz(x, y, z):
        return zonal(x, y, z) + nonzonal(x, y, z)

    def rho_xyz(x, y, z):
        polarization = n0_over_B2 * ((kx**2 + ky**2) * zonal(x, y, z) + kx**2 * nonzonal(x, y, z))
        adiabatic = N0_OVER_T0 / (Z * epsilon**2) * nonzonal(x, y, z)
        return epsilon * (adiabatic + polarization) + net_charge

    solver = cls(rho=_pulled(domain, rho_xyz), epsilon=epsilon, Z=Z)
    solver.variables.phi = phi
    if cls is AdiabaticPoissonSolve:
        solver.options = solver.Options(polarization=True, which_geometry="cylindrical", solver_params=SOLVER_PARAMS)
    else:
        solver.options = solver.Options(which_geometry="cylindrical", precond=precond, solver_params=SOLVER_PARAMS)
    solver.allocate()
    assert solver.lhs_is_singular
    solver(1.0)
    if precond == "MultiGrid":
        # the kernel is passed to the multigrid preconditioner, which then needs few iterations
        assert solver._solver._info["niter"] < 30, solver._solver._info

    e1 = xp.linspace(0.0, 1.0, 21)
    e3 = xp.linspace(0.0, 1.0, 21)
    num = domain.push(phi.spline, e1, 0.3, e3, kind="0")
    x, y, z = domain(e1, 0.3, e3)
    exact = sol_xyz(x, y, z)
    err = xp.max(xp.abs(num - exact)) / xp.max(xp.abs(exact))
    logger.info(f"{cls.__name__}, {precond = }: {err =}")
    assert err < 1e-2

    # zero mean, and the quadratic form is phi^T lhs phi = phi^T rhs at the solution
    vec = phi.spline.vector
    mean = Propagator.mass_ops.M0.dot(solver._ones).inner(vec)
    assert abs(mean) < 1e-10
    assert xp.isclose(solver.quadratic_form(vec), vec.inner(solver._rhs), rtol=1e-8)

    # without the average the system is regular: the net charge is not removed
    if cls is GyrokineticPoissonSolve:
        solver.options = solver.Options(which_geometry=None, solver_params=SOLVER_PARAMS)
        solver.allocate()
        assert not solver.lhs_is_singular and solver._ones is None


def test_invalid_options():
    # no diffusion term: the stiffness-based preconditioners are not available
    with pytest.raises(AssertionError):
        ImplicitDiffusion.Options(diffusion_mat=None, precond="MultiGrid")
    with pytest.raises(AssertionError):
        ImplicitDiffusion.Options(diffusion_mat=None, precond="StiffnessPreconditioner")
    # no diffusion term: the averaged part of phi would be undetermined
    with pytest.raises(AssertionError):
        ImplicitDiffusion.Options(diffusion_mat=None, stab_average="eta3")
    # the zonal correction leaves <phi> undetermined without the vacuum term
    with pytest.raises(AssertionError):
        AdiabaticPoissonSolve.Options(quasi_neutral=True, which_geometry="cylindrical")
    with pytest.raises(AssertionError):
        AdiabaticPoissonSolve.Options(quasi_neutral=True, precond="StiffnessPreconditioner")
    # the polarization term replaces the vacuum term (one diffusion matrix)
    with pytest.raises(AssertionError):
        AdiabaticPoissonSolve.Options(quasi_neutral=False, polarization=True)
    # valid combinations
    ImplicitDiffusion.Options(stab_mat="M0ad_withT", diffusion_mat=None)
    AdiabaticPoissonSolve.Options(quasi_neutral=False, which_geometry="toroidal", precond="StiffnessPreconditioner")
    AdiabaticPoissonSolve.Options(polarization=True, which_geometry="cylindrical", precond="StiffnessPreconditioner")


@pytest.mark.parametrize("adiabatic_electrons", [True, False])
@pytest.mark.parametrize("precond", [None, "StiffnessPreconditioner"])
@pytest.mark.parametrize("alpha_par", [0.0, 1.0, 2.5])
def test_gyrokinetic_poisson_alpha_par(alpha_par, precond, adiabatic_electrons):
    """GyrokineticPoissonSolve with the parallel polarization alpha_par, for B0 = e_z and a solution varying along
    x and z (without average):
    (1/(Z eps^2)) n0/T0 phi - div(n0/|B0|^2 (grad_perp phi + alpha_par grad_par phi)) = rho / eps,
    i.e. the factor kx^2 + alpha_par kz^2 of the polarization term; without the adiabatic term for
    adiabatic_electrons=False (kinetic electrons: the operator is singular on the constants, the solution has zero
    mean)."""
    domain, phi = _setup([16, 1, 16], [3, 1, 3])
    epsilon, Z = 0.5, 1
    kx, kz = 2 * xp.pi / Lx, 2 * xp.pi / Lz
    n0_over_B2 = N0

    def sol_xyz(x, y, z):
        return xp.sin(kx * x) * xp.cos(kz * z)

    def rho_xyz(x, y, z):
        adiabatic = N0_OVER_T0 / (Z * epsilon**2) if adiabatic_electrons else 0.0
        return epsilon * (adiabatic + n0_over_B2 * (kx**2 + alpha_par * kz**2)) * sol_xyz(x, y, z)

    solver = GyrokineticPoissonSolve(
        rho=_pulled(domain, rho_xyz), epsilon=epsilon, Z=Z, adiabatic_electrons=adiabatic_electrons
    )
    solver.variables.phi = phi
    solver.options = solver.Options(
        which_geometry=None, alpha_par=alpha_par, precond=precond, solver_params=SOLVER_PARAMS
    )
    solver.allocate()
    solver(1.0)
    assert solver._solver._info["success"]
    err = _max_error(domain, phi, sol_xyz)
    logger.info(f"{alpha_par =}, {precond =}, {err =}")
    assert err < 1e-3


@pytest.mark.mpi_skip
def test_gyrokinetic_poisson_alpha_par_options():
    """alpha_par must be >= 0 and needs diffusion_mat="M1gyro"."""
    with pytest.raises(AssertionError):
        GyrokineticPoissonSolve.Options(alpha_par=-1.0)
    with pytest.raises(AssertionError):
        GyrokineticPoissonSolve.Options(alpha_par=1.0, diffusion_mat="M1")
    GyrokineticPoissonSolve.Options(alpha_par=1.0)


@pytest.mark.parametrize(
    "cls, ctor, opts, expected",
    [
        (PoissonSolve, {}, {}, "StiffnessPreconditioner"),
        (PoissonSolve, {}, {"stab_eps": 1.0, "stab_mat": "Id"}, "StiffnessPreconditioner"),
        (PoissonSolve, {}, {"solver": "cg"}, None),
        (GyrokineticPoissonSolve, {"epsilon": 0.5}, {}, "StiffnessPreconditioner"),
        (GyrokineticPoissonSolve, {"epsilon": 0.5}, {"which_geometry": None}, "StiffnessPreconditioner"),
        (GyrokineticPoissonSolve, {"epsilon": 0.5}, {"solver": "cg"}, None),
        (
            GyrokineticPoissonSolve,
            {"epsilon": 0.5, "adiabatic_electrons": False},
            {"which_geometry": None, "alpha_par": 1.0},
            "StiffnessPreconditioner",
        ),
        (AdiabaticPoissonSolve, {"epsilon": 0.5}, {}, None),
        (AdiabaticPoissonSolve, {"epsilon": 0.5, "alpha": 2.0}, {"quasi_neutral": False}, "StiffnessPreconditioner"),
        (AdiabaticPoissonSolve, {"epsilon": 0.5}, {"polarization": True}, "StiffnessPreconditioner"),
        (ImplicitDiffusion, {}, {}, None),
        (ImplicitDiffusion, {}, {"precond": "auto"}, "StiffnessPreconditioner"),
        (ImplicitDiffusion, {}, {"precond": "auto", "diffusion_mat": None}, None),
    ],
)
def test_precond_auto(cls, ctor, opts, expected):
    """The Poisson solves default to precond="auto": the stiffness preconditioner if the solver takes a
    preconditioner (pcg, pcg_sr) and there is a diffusion term, else none (ImplicitDiffusion keeps None as
    default). The solution is that without preconditioner, in fewer iterations with the stiffness preconditioner."""
    domain, phi = _setup([16, 1, 16], [3, 1, 3])
    kx, kz = 2 * xp.pi / Lx, 2 * xp.pi / Lz

    def rho_xyz(x, y, z):
        return xp.sin(kx * x) * (1.0 + xp.cos(kz * z)) + 0.5 * xp.cos(2 * kz * z)

    results = []
    for precond in ("default", None):
        solver = cls(rho=_pulled(domain, rho_xyz), **ctor)
        solver.variables.phi = phi
        kwargs = dict(opts, solver_params=SOLVER_PARAMS)
        if precond is None:
            kwargs["precond"] = None
        solver.options = solver.Options(**kwargs)
        if precond == "default" and "precond" not in opts:
            assert solver.options.precond == ("auto" if cls is not ImplicitDiffusion else None)
        solver.allocate()
        solver(1.0)
        assert solver._solver._info["success"]
        results.append((solver._precond, solver._solver._info["niter"], phi.spline.vector.copy()))

    (pc, niter, vec), (pc_none, niter_none, vec_none) = results
    assert pc == expected
    assert pc_none is None
    diff = vec - vec_none
    assert xp.sqrt(diff.inner(diff)) < 1e-9 * xp.sqrt(vec_none.inner(vec_none))
    logger.info(f"{cls.__name__}, {ctor =}, {opts =}: {pc =} {niter =} vs. {niter_none =} without preconditioner")
    if pc == "StiffnessPreconditioner":
        assert niter < niter_none
    else:
        assert niter == niter_none


@pytest.mark.mpi_skip
def test_precond_auto_options():
    """precond="auto" (default of the Poisson solves) is valid with any solver; an explicit preconditioner still
    needs pcg (and a diffusion term for the stiffness preconditioner)."""
    for cls in (PoissonSolve, GyrokineticPoissonSolve, AdiabaticPoissonSolve):
        assert cls.Options().precond == "auto"
        cls.Options(solver="cg")
        with pytest.raises(AssertionError):
            cls.Options(solver="cg", precond="StiffnessPreconditioner")
    assert ImplicitDiffusion.Options().precond is None
    ImplicitDiffusion.Options(diffusion_mat=None, precond="auto")
    AdiabaticPoissonSolve.Options(quasi_neutral=True, precond="auto")


if __name__ == "__main__":
    test_implicit_diffusion_without_diffusion_term()
    test_adiabatic_poisson_with_vacuum_term("cylindrical")
    test_adiabatic_poisson_quasi_neutral()
    test_invalid_options()
