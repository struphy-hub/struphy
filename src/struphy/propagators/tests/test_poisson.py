import logging

import cunumpy as xp
import matplotlib.pyplot as plt
import pytest
from maybempi import MPI

from struphy import (
    BinningPlot,
    BoundaryParameters,
    LoadingParameters,
    WeightsParameters,
    domains,
    perturbations,
)
from struphy.feec.mass import L2Projector, WeightedMassOperators
from struphy.feec.psydac_derham import Derham
from struphy.geometry.base import Domain
from struphy.io.options import DerhamOptions
from struphy.kinetic_background.maxwellians import Maxwellian3D
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable, PICVariable
from struphy.pic.accumulation.kernels.charge_density_0form import charge_density_0form
from struphy.pic.accumulation.particles_to_grid import ParticlesToGrid
from struphy.pic.particles import Particles6D
from struphy.propagators.base import Propagator
from struphy.propagators.poisson_solve import PoissonSolve
from struphy.topology.grids import TensorProductGrid

logger = logging.getLogger("struphy")

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
plt.rcParams.update({"font.size": 22})


@pytest.mark.parametrize("direction", [0, 1, 2])
@pytest.mark.parametrize("bc_type", ["periodic", "dirichlet", "neumann"])
@pytest.mark.parametrize(
    "mapping",
    [
        ["Cuboid", {"l1": 0.0, "r1": 4.0, "l2": 0.0, "r2": 2.0, "l3": 0.0, "r3": 3.0}],
        ["Orthogonal", {"Lx": 4.0, "Ly": 2.0, "alpha": 0.1, "Lz": 3.0}],
    ],
)
@pytest.mark.parametrize("projected_rhs", [False, True])
def test_poisson_1d(
    direction: int,
    bc_type: str,
    mapping: list[str, dict],
    projected_rhs: bool,
    show_plot: bool = False,
):
    """
    Test the convergence of Poisson solver in 1D by means of manufactured solutions.
    """

    # create domain object
    dom_type = mapping[0]
    dom_params = mapping[1]

    domain_class = getattr(domains, dom_type)
    domain: Domain = domain_class(**dom_params)

    if dom_type == "Cuboid":
        Lx = dom_params["r1"] - dom_params["l1"]
        Ly = dom_params["r2"] - dom_params["l2"]
        Lz = dom_params["r3"] - dom_params["l3"]
    else:
        Lx = dom_params["Lx"]
        Ly = dom_params["Ly"]
        Lz = dom_params["Lz"]

    Nels = [2**n for n in range(3, 9)]
    p_values = [1, 2]
    for pi in p_values:
        errors = []
        h_vec = []
        if show_plot:
            plt.figure(f"degree {pi =}, {direction + 1 =}, {bc_type =}, {mapping[0] =}", figsize=(24, 16))
            plt.figure(f"degree {pi =}, {direction + 1 =}, {bc_type =}, {mapping[0] =}", figsize=(24, 16))
            plt.figure(f"degree {pi =}, {direction + 1 =}, {bc_type =}, {mapping[0] =}", figsize=(24, 16))

        for n, Neli in enumerate(Nels):
            # boundary conditions (overwritten below)
            bcs = (None, None, None)

            # manufactured solution
            e1 = 0.0
            e2 = 0.0
            e3 = 0.0
            if direction == 0:
                num_elements = [Neli, 1, 1]
                degree = [pi, 1, 1]
                e1 = xp.linspace(0.0, 1.0, 50)

                if bc_type == "neumann":
                    bcs = (("free", "free"), None, None)

                    def sol1_xyz(x, y, z):
                        return xp.cos(xp.pi / Lx * x)

                    def rho1_xyz(x, y, z):
                        return xp.cos(xp.pi / Lx * x) * (xp.pi / Lx) ** 2
                else:
                    if bc_type == "dirichlet":
                        bcs = (("dirichlet", "dirichlet"), None, None)

                    def sol1_xyz(x, y, z):
                        return xp.sin(2 * xp.pi / Lx * x)

                    def rho1_xyz(x, y, z):
                        return xp.sin(2 * xp.pi / Lx * x) * (2 * xp.pi / Lx) ** 2

            elif direction == 1:
                num_elements = [1, Neli, 1]
                degree = [1, pi, 1]
                e2 = xp.linspace(0.0, 1.0, 50)

                if bc_type == "neumann":
                    bcs = (None, ("free", "free"), None)

                    def sol1_xyz(x, y, z):
                        return xp.cos(xp.pi / Ly * y)

                    def rho1_xyz(x, y, z):
                        return xp.cos(xp.pi / Ly * y) * (xp.pi / Ly) ** 2
                else:
                    if bc_type == "dirichlet":
                        bcs = (None, ("dirichlet", "dirichlet"), None)

                    def sol1_xyz(x, y, z):
                        return xp.sin(2 * xp.pi / Ly * y)

                    def rho1_xyz(x, y, z):
                        return xp.sin(2 * xp.pi / Ly * y) * (2 * xp.pi / Ly) ** 2

            elif direction == 2:
                num_elements = [1, 1, Neli]
                degree = [1, 1, pi]
                e3 = xp.linspace(0.0, 1.0, 50)

                if bc_type == "neumann":
                    bcs = (None, None, ("free", "free"))

                    def sol1_xyz(x, y, z):
                        return xp.cos(xp.pi / Lz * z)

                    def rho1_xyz(x, y, z):
                        return xp.cos(xp.pi / Lz * z) * (xp.pi / Lz) ** 2
                else:
                    if bc_type == "dirichlet":
                        bcs = (None, None, ("dirichlet", "dirichlet"))

                    def sol1_xyz(x, y, z):
                        return xp.sin(2 * xp.pi / Lz * z)

                    def rho1_xyz(x, y, z):
                        return xp.sin(2 * xp.pi / Lz * z) * (2 * xp.pi / Lz) ** 2
            else:
                logger.info("Direction should be either 0, 1 or 2")

            # create derham object
            grid = TensorProductGrid(num_elements=num_elements)
            derham_opts = DerhamOptions(degree=degree, bcs=bcs)
            derham = Derham(grid, derham_opts, comm=comm)

            # mass matrices
            mass_ops = WeightedMassOperators(derham, domain)

            Propagator.derham = derham
            Propagator.domain = domain
            Propagator.mass_ops = mass_ops

            # pullbacks of right-hand side
            def rho_pulled(e1, e2, e3):
                return domain.pull(rho1_xyz, e1, e2, e3, kind="0", squeeze_out=False)

            # define how to pass rho
            if projected_rhs:
                rho = FEECVariable(space="H1")
                rho.allocate(derham=derham, domain=domain)
                rho.spline.vector = derham.P0(rho_pulled)
            else:
                rho = rho_pulled

            # create Poisson solver
            solver_params = SolverParameters(
                tol=1.0e-13,
                maxiter=3000,
                info=True,
                recycle=False,
            )

            _phi = FEECVariable(space="H1")
            _phi.allocate(derham=derham, domain=domain)

            poisson_solver = PoissonSolve(rho=rho)
            poisson_solver.variables.phi = _phi

            poisson_solver.options = poisson_solver.Options(
                stab_eps=1e-12,
                # sigma_2=0.0,
                # sigma_3=1.0,
                solver="pcg",
                precond=None,
                solver_params=solver_params,
            )

            poisson_solver.allocate()

            # Solve Poisson (call propagator with dt=1.)
            dt = 1.0
            poisson_solver(dt)

            # push numerical solution and compare
            sol_val1 = domain.push(_phi.spline, e1, e2, e3, kind="0")
            x, y, z = domain(e1, e2, e3)
            analytic_value1 = sol1_xyz(x, y, z)

            if show_plot:
                plt.figure(f"degree {pi =}, {direction + 1 =}, {bc_type =}, {mapping[0] =}")
                plt.subplot(2, 3, n + 1)
                if direction == 0:
                    plt.plot(x[:, 0, 0], sol_val1[:, 0, 0], "ob", label="numerical")
                    plt.plot(x[:, 0, 0], analytic_value1[:, 0, 0], "r--", label="exact")
                    plt.xlabel("x")
                elif direction == 1:
                    plt.plot(y[0, :, 0], sol_val1[0, :, 0], "ob", label="numerical")
                    plt.plot(y[0, :, 0], analytic_value1[0, :, 0], "r--", label="exact")
                    plt.xlabel("y")
                elif direction == 2:
                    plt.plot(z[0, 0, :], sol_val1[0, 0, :], "ob", label="numerical")
                    plt.plot(z[0, 0, :], analytic_value1[0, 0, :], "r--", label="exact")
                    plt.xlabel("z")
                plt.title(f"{num_elements =}")
                plt.legend()

            error = xp.max(xp.abs(analytic_value1 - sol_val1))
            logger.info(f"{direction =}, {pi =}, {Neli =}, {error=}")

            errors.append(error)
            h = 1 / (Neli)
            h_vec.append(h)

        m, _ = xp.polyfit(xp.log(Nels), xp.log(errors), deg=1)
        logger.info(f"For {pi =}, solution converges in {direction=} with rate {-m =} ")
        assert -m > (pi + 1 - 0.07)

        # Plot convergence in 1D
        if show_plot:
            plt.figure(
                f"Convergence for degree {pi =}, {direction + 1 =}, {bc_type =}, {mapping[0] =}",
                figsize=(12, 8),
            )
            plt.plot(h_vec, errors, "o", label=f"degree={degree[direction]}")
            plt.plot(
                h_vec,
                [
                    h ** (degree[direction] + 1) / h_vec[direction] ** (degree[direction] + 1) * errors[direction]
                    for h in h_vec
                ],
                "k--",
                label="correct rate degree+1",
            )
            plt.yscale("log")
            plt.xscale("log")
            plt.xlabel("Grid Spacing h")
            plt.ylabel("Error")
            plt.title("Poisson solver")
            plt.legend()

    if show_plot and rank == 0:
        plt.show()


@pytest.mark.parametrize(
    "mapping",
    [
        ["Cuboid", {"l1": 0.0, "r1": 4.0, "l2": 0.0, "r2": 2.0, "l3": 0.0, "r3": 3.0}],
        # ["Orthogonal", {"Lx": 4.0, "Ly": 2.0, "alpha": 0.1, "Lz": 3.0}],
    ],
)
def test_poisson_accum_1d(mapping, do_plot=False):
    """Pass accumulators as rhs."""
    # create domain object
    dom_type = mapping[0]
    dom_params = mapping[1]

    domain_class = getattr(domains, dom_type)
    domain: Domain = domain_class(**dom_params)

    if dom_type == "Cuboid":
        Lx = dom_params["r1"] - dom_params["l1"]
    else:
        Lx = dom_params["Lx"]

    # create derham object
    num_elements = (16, 1, 1)
    degree = (2, 1, 1)

    grid = TensorProductGrid(num_elements=num_elements)
    derham_opts = DerhamOptions(degree=degree)
    derham = Derham(grid, derham_opts, comm=comm)

    # mass matrices
    mass_ops = WeightedMassOperators(derham, domain)

    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    # 6D particle object
    domain_array = derham.domain_array
    nprocs = derham.domain_decomposition.nprocs
    domain_decomp = (domain_array, nprocs)

    lp = LoadingParameters(ppc=4000, seed=765)
    wp = WeightsParameters(control_variate=True)
    bp = BoundaryParameters()

    backgr = Maxwellian3D(n=(1.0, None))
    l = 1
    amp = 1e-1
    pert = perturbations.ModesCos(ls=(l,), amps=(amp,))
    maxw = Maxwellian3D(n=(1.0, pert))

    pert_exact = lambda x, y, z: amp * xp.cos(l * 2 * xp.pi / Lx * x)
    phi_exact = lambda x, y, z: amp / (l * 2 * xp.pi / Lx) ** 2 * xp.cos(l * 2 * xp.pi / Lx * x)
    e_exact = lambda x, y, z: amp / (l * 2 * xp.pi / Lx) * xp.sin(l * 2 * xp.pi / Lx * x)

    particles = Particles6D(
        comm_world=comm,
        domain_decomp=domain_decomp,
        loading_params=lp,
        weights_params=wp,
        boundary_params=bp,
        domain=domain,
        background=backgr,
        initial_condition=maxw,
    )
    particles.draw_markers()
    particles.initialize_weights()

    # particle to grid coupling
    kernel = charge_density_0form
    # control_variate=True, so no PICVariable.species is needed to build the analytical background term
    pic_var = PICVariable(space="Particles6D")
    pic_var._particles = particles
    rho = ParticlesToGrid(pic_var, "H1", kernel)

    # create Poisson solver
    solver_params = SolverParameters(
        tol=1.0e-13,
        maxiter=3000,
        info=True,
        recycle=False,
    )

    _phi = FEECVariable(space="H1")
    _phi.allocate(derham=derham, domain=domain)

    poisson_solver = PoissonSolve(rho=rho)
    poisson_solver.variables.phi = _phi

    poisson_solver.options = poisson_solver.Options(
        stab_eps=1e-6,
        # sigma_2=0.0,
        # sigma_3=1.0,
        solver="pcg",
        precond=None,
        solver_params=solver_params,
    )

    poisson_solver.allocate()
    accum = poisson_solver.sources[0]

    # Solve Poisson (call propagator with dt=1.)
    dt = 1.0
    poisson_solver(dt)

    # push numerical solution and compare
    e1 = xp.linspace(0.0, 1.0, 50)
    e2 = 0.0
    e3 = 0.0

    num_values = domain.push(_phi.spline, e1, e2, e3, kind="0")
    x, y, z = domain(e1, e2, e3)
    pert_values = pert_exact(x, y, z)
    analytic_values = phi_exact(x, y, z)
    e_values = e_exact(x, y, z)

    _e = FEECVariable(space="Hcurl")
    _e.allocate(derham=derham, domain=domain)
    derham.grad.dot(-_phi.spline.vector, out=_e.spline.vector)
    num_values_e = domain.push(_e.spline, e1, e2, e3, kind="1")

    if do_plot:
        field = derham.create_spline_function("accum_field", "H1")
        field.vector = accum.vectors[0]
        accum_values = field(e1, e2, e3)

        plt.figure(figsize=(18, 12))
        plt.subplot(1, 3, 1)
        plt.plot(x[:, 0, 0], num_values[:, 0, 0], "ob", label="numerical")
        plt.plot(x[:, 0, 0], analytic_values[:, 0, 0], "r--", label="exact")
        plt.xlabel("x")
        plt.title("phi")
        plt.legend()
        plt.subplot(1, 3, 2)
        plt.plot(x[:, 0, 0], accum_values[:, 0, 0], "ob", label="numerical, without L2-proj")
        plt.plot(x[:, 0, 0], pert_values[:, 0, 0], "r--", label="exact")
        plt.xlabel("x")
        plt.title("rhs")
        plt.legend()
        plt.subplot(1, 3, 3)
        plt.plot(x[:, 0, 0], num_values_e[0][:, 0, 0], "ob", label="numerical")
        plt.plot(x[:, 0, 0], e_values[:, 0, 0], "r--", label="exact")
        plt.xlabel("x")
        plt.title("e_field")
        plt.legend()

        plt.show()

    error = xp.max(xp.abs(num_values_e[0][:, 0, 0] - e_values[:, 0, 0])) / xp.max(xp.abs(e_values[:, 0, 0]))
    logger.info(f"{error=}")

    assert error < 0.0086


def test_poisson_accum_full_f_background_1d():
    """Full-f accumulator: the neutralising background must enter the rhs as (n0, Lambda^0)_L2 (issue #427)."""
    from types import SimpleNamespace

    from feectools.linalg.stencil import StencilVector

    domain = domains.Cuboid(l1=0.0, r1=4.0, l2=0.0, r2=2.0, l3=0.0, r3=3.0)
    derham = Derham(TensorProductGrid(num_elements=(16, 1, 1)), DerhamOptions(degree=(2, 1, 1)), comm=comm)
    mass_ops = WeightedMassOperators(derham, domain)

    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    # neutral plasma: f = f0
    backgr = Maxwellian3D(n=(1.0, None))
    particles = Particles6D(
        comm_world=comm,
        domain_decomp=(derham.domain_array, derham.domain_decomposition.nprocs),
        loading_params=LoadingParameters(ppc=1000, seed=765),
        weights_params=WeightsParameters(control_variate=False),
        boundary_params=BoundaryParameters(),
        domain=domain,
        background=backgr,
        initial_condition=Maxwellian3D(n=(1.0, None)),
    )
    particles.draw_markers()
    particles.initialize_weights()

    pic_var = PICVariable(space="Particles6D")
    pic_var._particles = particles
    pic_var._species = SimpleNamespace(charge_number=1)
    rho = ParticlesToGrid(pic_var, "H1", charge_density_0form)

    _phi = FEECVariable(space="H1")
    _phi.allocate(derham=derham, domain=domain)

    poisson_solver = PoissonSolve(rho=rho)
    poisson_solver.variables.phi = _phi
    poisson_solver.options = poisson_solver.Options(
        stab_eps=1e-6,
        solver="pcg",
        precond=None,
        solver_params=SolverParameters(tol=1.0e-12, maxiter=3000),
    )
    poisson_solver.allocate()

    # background source equals the L2 dofs of -n0 (no additional mass matrix)
    bg = poisson_solver.sources[1]
    assert isinstance(bg, StencilVector)
    expected = L2Projector("H1", mass_ops).get_dofs(lambda e1, e2, e3: -backgr.n(e1, e2, e3), apply_bc=True)
    assert xp.allclose(bg.toarray(), expected.toarray())

    # neutral plasma gives (almost) zero potential
    poisson_solver(1.0)
    e1 = xp.linspace(0.0, 1.0, 50)
    num_values = domain.push(_phi.spline, e1, 0.0, 0.0, kind="0")
    logger.info(f"{xp.max(xp.abs(num_values))=}")
    assert xp.max(xp.abs(num_values)) < 0.1


@pytest.mark.parametrize("full_f", [False, True])
def test_poisson_rho_coeffs_1d(full_f):
    """rho_coeffs with one entry per rho, also when a full-f accumulator adds a background source (issue #506)."""
    from types import SimpleNamespace

    domain = domains.Cuboid(l1=0.0, r1=4.0, l2=0.0, r2=2.0, l3=0.0, r3=3.0)
    derham = Derham(TensorProductGrid(num_elements=(16, 1, 1)), DerhamOptions(degree=(2, 1, 1)), comm=comm)
    mass_ops = WeightedMassOperators(derham, domain)

    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    particles = Particles6D(
        comm_world=comm,
        domain_decomp=(derham.domain_array, derham.domain_decomposition.nprocs),
        loading_params=LoadingParameters(ppc=200, seed=765),
        weights_params=WeightsParameters(control_variate=not full_f),
        boundary_params=BoundaryParameters(),
        domain=domain,
        background=Maxwellian3D(n=(1.0, None)),
        initial_condition=Maxwellian3D(n=(2.0, None)),
    )
    particles.draw_markers()
    particles.initialize_weights()

    pic_var = PICVariable(space="Particles6D")
    pic_var._particles = particles
    pic_var._species = SimpleNamespace(charge_number=1)
    rho_pic = ParticlesToGrid(pic_var, "H1", charge_density_0form)

    def rho_ext(e1, e2, e3):
        return xp.sin(xp.pi * e1 / 2.0)

    def solve(rho, rho_coeffs):
        _phi = FEECVariable(space="H1")
        _phi.allocate(derham=derham, domain=domain)
        poisson_solver = PoissonSolve(rho=rho, rho_coeffs=rho_coeffs)
        poisson_solver.variables.phi = _phi
        poisson_solver.options = poisson_solver.Options(
            stab_eps=1e-6,
            solver="pcg",
            solver_params=SolverParameters(tol=1.0e-12, maxiter=3000),
        )
        poisson_solver.allocate()
        assert len(poisson_solver.coeffs) == len(poisson_solver.sources)
        poisson_solver(1.0)
        return _phi.spline.vector.toarray()

    phi_pic = solve(rho_pic, None)
    phi_ext = solve(rho_ext, None)
    expected = 3.0 * phi_pic - 2.0 * phi_ext
    scale = xp.max(xp.abs(expected))

    # single rho with a one-element list
    assert xp.allclose(solve(rho_pic, [3.0]), 3.0 * phi_pic, rtol=0.0, atol=1e-8 * scale)

    # one coefficient per entry of rho, in either order; the user's list is not modified
    coeffs = [3.0, -2.0]
    assert xp.allclose(solve([rho_pic, rho_ext], coeffs), expected, rtol=0.0, atol=1e-8 * scale)
    assert coeffs == [3.0, -2.0]
    assert xp.allclose(solve([rho_ext, rho_pic], (-2.0, 3.0)), expected, rtol=0.0, atol=1e-8 * scale)

    # one coefficient per collected source
    coeffs = [3.0, 3.0, -2.0] if full_f else [3.0, -2.0]
    assert xp.allclose(solve([rho_pic, rho_ext], coeffs), expected, rtol=0.0, atol=1e-8 * scale)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("num_elements", [[64, 64, 1]])
@pytest.mark.parametrize("degree", [[1, 1, 1], [2, 2, 1]])
@pytest.mark.parametrize("bc_type", ["periodic", "dirichlet", "neumann"])
@pytest.mark.parametrize(
    "mapping",
    [
        ["Cuboid", {"l1": 0.0, "r1": 4.0, "l2": 0.0, "r2": 2.0, "l3": 0.0, "r3": 1.0}],
        ["Colella", {"Lx": 4.0, "Ly": 2.0, "alpha": 0.1, "Lz": 1.0}],
    ],
)
@pytest.mark.parametrize("projected_rhs", [False, True])
def test_poisson_2d(num_elements, degree, bc_type, mapping, projected_rhs, show_plot=False):
    """
    Test the Poisson solver by means of manufactured solutions in 2D .
    """

    # create domain object
    dom_type = mapping[0]
    dom_params = mapping[1]

    domain_class = getattr(domains, dom_type)
    domain: Domain = domain_class(**dom_params)

    if dom_type == "Cuboid":
        Lx = dom_params["r1"] - dom_params["l1"]
        Ly = dom_params["r2"] - dom_params["l2"]
    else:
        Lx = dom_params["Lx"]
        Ly = dom_params["Ly"]

    # manufactured solution in 1D (overwritten for "neumann")
    def sol1_xyz(x, y, z):
        return xp.sin(2 * xp.pi / Lx * x)

    def rho1_xyz(x, y, z):
        return xp.sin(2 * xp.pi / Lx * x) * (2 * xp.pi / Lx) ** 2

    # boundary conditions
    if bc_type == "periodic":
        bcs = (None, None, None)

        # manufactured solution in 2D
        def sol2_xyz(x, y, z):
            return xp.sin(2 * xp.pi * x / Lx + 4 * xp.pi / Ly * y)

        def rho2_xyz(x, y, z):
            ddx = xp.sin(2 * xp.pi / Lx * x + 4 * xp.pi / Ly * y) * (2 * xp.pi / Lx) ** 2
            ddy = xp.sin(2 * xp.pi / Lx * x + 4 * xp.pi / Ly * y) * (4 * xp.pi / Ly) ** 2
            return ddx + ddy

    elif bc_type == "dirichlet":
        bcs = (("dirichlet", "dirichlet"), None, None)

        # manufactured solution in 2D
        def sol2_xyz(x, y, z):
            return xp.sin(xp.pi * x / Lx) * xp.sin(4 * xp.pi / Ly * y)

        def rho2_xyz(x, y, z):
            ddx = xp.sin(xp.pi * x / Lx) * xp.sin(4 * xp.pi / Ly * y) * (xp.pi / Lx) ** 2
            ddy = xp.sin(xp.pi * x / Lx) * xp.sin(4 * xp.pi / Ly * y) * (4 * xp.pi / Ly) ** 2
            return ddx + ddy

    elif bc_type == "neumann":
        bcs = (("free", "free"), None, None)

        # manufactured solution in 2D
        def sol2_xyz(x, y, z):
            return xp.cos(xp.pi * x / Lx) * xp.sin(4 * xp.pi / Ly * y)

        def rho2_xyz(x, y, z):
            ddx = xp.cos(xp.pi * x / Lx) * xp.sin(4 * xp.pi / Ly * y) * (xp.pi / Lx) ** 2
            ddy = xp.cos(xp.pi * x / Lx) * xp.sin(4 * xp.pi / Ly * y) * (4 * xp.pi / Ly) ** 2
            return ddx + ddy

        # manufactured solution in 1D
        def sol1_xyz(x, y, z):
            return xp.cos(xp.pi / Lx * x)

        def rho1_xyz(x, y, z):
            return xp.cos(xp.pi / Lx * x) * (xp.pi / Lx) ** 2

    # create derham object
    grid = TensorProductGrid(num_elements=num_elements)
    derham_opts = DerhamOptions(degree=degree, bcs=bcs)
    derham = Derham(grid, derham_opts, comm=comm)

    # create weighted mass operators
    mass_ops = WeightedMassOperators(derham, domain)

    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    # evaluation grid
    e1 = xp.linspace(0.0, 1.0, 50)
    e2 = xp.linspace(0.0, 1.0, 50)
    e3 = xp.linspace(0.0, 1.0, 1)

    # pullbacks of right-hand side
    def rho1_pulled(e1, e2, e3):
        return domain.pull(rho1_xyz, e1, e2, e3, kind="0", squeeze_out=False)

    def rho2_pulled(e1, e2, e3):
        return domain.pull(rho2_xyz, e1, e2, e3, kind="0", squeeze_out=False)

    # how to pass right-hand sides
    if projected_rhs:
        rho1 = FEECVariable(space="H1")
        rho1.allocate(derham=derham, domain=domain)
        rho1.spline.vector = derham.P0(rho1_pulled)

        rho2 = FEECVariable(space="H1")
        rho2.allocate(derham=derham, domain=domain)
        rho2.spline.vector = derham.P0(rho2_pulled)
    else:
        rho1 = rho1_pulled
        rho2 = rho2_pulled

    # Create Poisson solvers
    solver_params = SolverParameters(
        tol=1.0e-13,
        maxiter=3000,
        info=True,
        recycle=False,
    )

    _phi1 = FEECVariable(space="H1")
    _phi1.allocate(derham=derham, domain=domain)

    poisson_solver1 = PoissonSolve(rho=rho1)
    poisson_solver1.variables.phi = _phi1

    poisson_solver1.options = poisson_solver1.Options(
        stab_eps=1e-8,
        # sigma_2=0.0,
        # sigma_3=1.0,
        solver="pcg",
        precond=None,
        solver_params=solver_params,
    )

    poisson_solver1.allocate()

    # _phi1 = derham.create_spline_function("test1", "H1")
    # poisson_solver1 = PoissonFieldSolve(
    #     _phi1.vector, sigma_1=1e-8, sigma_2=0.0, sigma_3=1.0, rho=rho_vec1, solver=solver_params
    # )

    _phi2 = FEECVariable(space="H1")
    _phi2.allocate(derham=derham, domain=domain)

    poisson_solver2 = PoissonSolve(rho=rho2)
    poisson_solver2.variables.phi = _phi2

    stab_eps = 1e-8
    err_lim = 0.03
    if bc_type == "neumann" and dom_type == "Colella":
        stab_eps = 1e-4
        err_lim = 0.046

    poisson_solver2.options = poisson_solver2.Options(
        stab_eps=stab_eps,
        # sigma_2=0.0,
        # sigma_3=1.0,
        solver="pcg",
        precond=None,
        solver_params=solver_params,
    )

    poisson_solver2.allocate()

    # _phi2 = derham.create_spline_function("test2", "H1")
    # poisson_solver2 = Poisson(
    #     _phi2.vector, sigma_1=1e-8, sigma_2=0.0, sigma_3=1.0, rho=rho_vec2, solver=solver_params
    # )

    # Solve Poisson equation (call propagator with dt=1.)
    dt = 1.0
    poisson_solver1(dt)
    poisson_solver2(dt)

    # push numerical solutions
    sol_val1 = domain.push(_phi1.spline, e1, e2, e3, kind="0")
    sol_val2 = domain.push(_phi2.spline, e1, e2, e3, kind="0")

    x, y, z = domain(e1, e2, e3)
    analytic_value1 = sol1_xyz(x, y, z)
    analytic_value2 = sol2_xyz(x, y, z)

    # compute error
    error1 = xp.max(xp.abs(analytic_value1 - sol_val1))
    error2 = xp.max(xp.abs(analytic_value2 - sol_val2))

    logger.info(f"{degree =}, {bc_type =}, {mapping =}")
    logger.info(f"{error1 =}")
    logger.info(f"{error2 =}")
    logger.info("")

    if show_plot and rank == 0:
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 2, 1)
        plt.title("1D solution")
        plt.plot(x[:, 0, 0], sol_val1[:, 0, 0], "ob", label="numerical")
        plt.plot(x[:, 0, 0], analytic_value1[:, 0, 0], "r--", label="exact")
        plt.legend()
        plt.subplot(2, 2, 2)
        plt.title("2D numerical solution")
        plt.pcolor(x[:, :, 0], y[:, :, 0], sol_val2[:, :, 0], vmin=-1.0, vmax=1.0)
        plt.colorbar()
        ax = plt.gca()
        ax.set_aspect("equal", adjustable="box")
        plt.subplot(2, 2, 4)
        plt.title("2D true solution")
        plt.pcolor(x[:, :, 0], y[:, :, 0], analytic_value2[:, :, 0], vmin=-1.0, vmax=1.0)
        plt.colorbar()
        ax = plt.gca()
        ax.set_aspect("equal", adjustable="box")

        plt.show()

    if degree[0] == 1 and bc_type == "neumann" and mapping[0] == "Colella":
        pass
    else:
        assert error1 < 0.0053
        assert error2 < err_lim


@pytest.mark.parametrize("degree", [[2, 2, 1], [3, 3, 1]])
@pytest.mark.parametrize("bc_type", ["periodic", "dirichlet", "neumann"])
def test_poisson_2d_multigrid(degree, bc_type):
    """PoissonSolve with precond="MultiGrid" agrees with the unpreconditioned solve, in few iterations."""
    from struphy.linear_algebra.multigrid.preconditioner import MultiGridOptions

    domain = domains.Colella(Lx=4.0, Ly=2.0, alpha=0.1, Lz=1.0)
    bcs = {
        "periodic": (None, None, None),
        "dirichlet": (("dirichlet", "dirichlet"), None, None),
        "neumann": (("free", "free"), None, None),
    }[bc_type]
    derham = Derham(TensorProductGrid(num_elements=[32, 32, 1]), DerhamOptions(degree=degree, bcs=bcs), comm=comm)
    mass_ops = WeightedMassOperators(derham, domain)
    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    def rho(e1, e2, e3):
        return xp.cos(2 * xp.pi * e1) * xp.sin(2 * xp.pi * e2) + 0.3 * xp.sin(4 * xp.pi * e2)

    phis = []
    infos = []
    for precond in [None, "MultiGrid"]:
        phi = FEECVariable(space="H1")
        phi.allocate(derham=derham, domain=domain)
        solver = PoissonSolve(rho=rho)
        solver.variables.phi = phi
        solver.options = solver.Options(
            stab_eps=1e-8,
            solver="pcg",
            precond=precond,
            # the Jacobi smoother is robust w.r.t. the mapping (the default mass smoother is robust w.r.t. the degree);
            # no null space: the system is regularized by stab_eps
            multigrid=MultiGridOptions(smoother_precond="jacobi"),
            solver_params=SolverParameters(tol=1e-11, maxiter=3000, recycle=False),
        )
        solver.allocate()
        solver(1.0)
        phis.append(phi.spline.vector.toarray())
        infos.append(solver._solver._info)

    # global coefficient arrays (toarray only fills the local part)
    if comm.Get_size() > 1:
        phis = [comm.allreduce(p, op=MPI.SUM) for p in phis]
    if bc_type != "dirichlet":
        # solutions are defined up to a constant (the stabilization is tiny)
        phis = [p - xp.mean(p) for p in phis]
    assert xp.max(xp.abs(phis[0] - phis[1])) < 1e-6 * xp.max(xp.abs(phis[0]))
    assert infos[1]["niter"] <= 25
    assert infos[1]["niter"] < infos[0]["niter"]


def test_implicit_diffusion_multigrid_dt():
    """With divide_by_dt, the multigrid preconditioner follows changes of dt."""
    from struphy.linear_algebra.multigrid.preconditioner import MultiGridOptions
    from struphy.propagators.implicit_diffusion import ImplicitDiffusion

    domain = domains.Cuboid(l1=0.0, r1=2.0, l2=0.0, r2=1.0, l3=0.0, r3=1.0)
    derham = Derham(
        TensorProductGrid(num_elements=[32, 16, 1]),
        DerhamOptions(degree=[2, 2, 1], bcs=(("dirichlet", "dirichlet"), None, None)),
        comm=comm,
    )
    mass_ops = WeightedMassOperators(derham, domain)
    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    phi = FEECVariable(space="H1")
    phi.allocate(derham=derham, domain=domain)
    phi.spline.vector = derham.P0(lambda e1, e2, e3: xp.sin(xp.pi * e1) * xp.cos(2 * xp.pi * e2))

    prop = ImplicitDiffusion()
    prop.variables.phi = phi
    prop.options = prop.Options(
        sigma_1=1.0,
        sigma_2=1.0,
        sigma_3=0.0,
        divide_by_dt=True,
        precond="MultiGrid",
        multigrid=MultiGridOptions(),
        solver_params=SolverParameters(tol=1e-12, maxiter=100, recycle=False),
    )
    prop.allocate()

    for dt in [0.1, 0.1, 0.01]:
        rhs = (1.0 / dt) * mass_ops.M0.dot(phi.spline.vector)
        prop(dt)
        A = (1.0 / dt) * mass_ops.M0 + derham.grad.T @ mass_ops.M1 @ derham.grad
        r = rhs - A.dot(phi.spline.vector)
        assert xp.sqrt(r.inner(r)) < 1e-9 * xp.sqrt(rhs.inner(rhs))
        assert prop._solver._info["niter"] <= 15


@pytest.mark.parametrize("stab_mat", ["Id", "M0"])
def test_poisson_net_charge_periodic_1d(stab_mat):
    """Periodic Poisson problem with a non-neutral source (net charge, e.g. Monte-Carlo noise).

    The constant functions span the kernel of the periodic Laplacian. With the default options the
    net charge is removed from the rhs (compatibility condition), such that phi stays O(1) and
    E = -grad phi is accurate. Without it, the constant mode of phi is (net charge) / stab_eps.
    """
    Lx = 12.56
    k = 2 * xp.pi / Lx
    amp = 0.1
    net = 0.3

    domain = domains.Cuboid(r1=Lx)
    derham = Derham(TensorProductGrid(num_elements=(16, 1, 1)), DerhamOptions(degree=(3, 1, 1)), comm=comm)
    mass_ops = WeightedMassOperators(derham, domain)
    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    def rho(e1, e2, e3):
        return net + amp * xp.cos(2 * xp.pi * e1)

    # uniform points without the duplicate endpoint, such that the mean of cos(k x) vanishes
    e1 = xp.linspace(0.0, 1.0, 100, endpoint=False)
    x = domain(e1, 0.0, 0.0)[0][:, 0, 0]
    phi_exact = amp / k**2 * xp.cos(k * x)
    e_exact = amp / k * xp.sin(k * x)

    def solve(**kwargs):
        phi = FEECVariable(space="H1")
        phi.allocate(derham=derham, domain=domain)
        poisson = PoissonSolve(rho=rho)
        poisson.variables.phi = phi
        poisson.options = poisson.Options(
            stab_mat=stab_mat,
            solver_params=SolverParameters(tol=1e-13, maxiter=3000, recycle=False),
            **kwargs,
        )
        poisson.allocate()
        poisson(1.0)
        e = FEECVariable(space="Hcurl")
        e.allocate(derham=derham, domain=domain)
        derham.grad.dot(-phi.spline.vector, out=e.spline.vector)
        phi_vals = domain.push(phi.spline, e1, 0.0, 0.0, kind="0")[:, 0, 0]
        e_vals = domain.push(e.spline, e1, 0.0, 0.0, kind="1")[0][:, 0, 0]
        return poisson, phi_vals, e_vals

    # default options (stab_eps -> 1e-14): phi is O(1) and E is accurate
    poisson, phi_vals, e_vals = solve()
    assert poisson.operator_is_singular
    e_err = xp.max(xp.abs(e_vals - e_exact)) / xp.max(xp.abs(e_exact))
    phi_err = xp.max(xp.abs(phi_vals - xp.mean(phi_vals) - phi_exact)) / xp.max(xp.abs(phi_exact))
    logger.info(f"{stab_mat=}: {xp.max(xp.abs(phi_vals))=}, {e_err=}, {phi_err=}")
    assert xp.max(xp.abs(phi_vals)) < 2.0 * xp.max(xp.abs(phi_exact))
    assert e_err < 1e-3
    assert phi_err < 1e-3

    assert poisson._precond == "StiffnessPreconditioner"

    # without compatibility, the constant mode of phi is huge: (net charge) / stab_eps; precond="auto" falls back to
    # no preconditioner (pcg with the stiffness preconditioner stalls on this nearly singular, incompatible system)
    poisson_nc, phi_vals_nc, _ = solve(enforce_compatibility=False)
    assert poisson_nc._precond is None
    logger.info(f"{stab_mat=}, enforce_compatibility=False: {xp.max(xp.abs(phi_vals_nc))=}")
    assert xp.max(xp.abs(phi_vals_nc)) > 1e10

    # for stab_mat="M0" and a finite stab_eps, the projection changes phi only by a constant
    if stab_mat == "M0":
        _, phi1, e1_vals = solve(stab_eps=1e-2)
        _, phi2, e2_vals = solve(stab_eps=1e-2, enforce_compatibility=False)
        assert xp.max(xp.abs(e1_vals - e2_vals)) < 1e-10 * xp.max(xp.abs(e_exact))
        shift = phi2 - phi1
        assert xp.max(xp.abs(shift - xp.mean(shift))) < 1e-10 * xp.max(xp.abs(phi_exact))


def test_poisson_dirichlet_not_singular():
    """With Dirichlet boundary conditions the Poisson operator is regular and the rhs is not modified."""
    domain = domains.Cuboid(r1=4.0)
    derham = Derham(
        TensorProductGrid(num_elements=(8, 1, 1)),
        DerhamOptions(degree=(2, 1, 1), bcs=(("dirichlet", "dirichlet"), None, None)),
        comm=comm,
    )
    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = WeightedMassOperators(derham, domain)

    phi = FEECVariable(space="H1")
    phi.allocate(derham=derham, domain=domain)
    poisson = PoissonSolve(rho=lambda e1, e2, e3: 1.0 + 0.0 * e1)
    poisson.variables.phi = phi
    poisson.allocate()
    assert not poisson.operator_is_singular
    assert poisson._ones is None


@pytest.mark.parametrize("stab_mat", ["M0", "Id"])
@pytest.mark.parametrize("bc_type", ["periodic", "dirichlet", "neumann"])
def test_poisson_2d_kronecker_preconds(bc_type, stab_mat):
    """PoissonSolve with the Kronecker preconditioners agrees with the unpreconditioned solve (pcg and cg);
    the stiffness preconditioner needs fewer iterations than no preconditioner (the mass-matrix
    preconditioner does not approximate the Laplacian and is only checked for the solution)."""
    domain = domains.Colella(Lx=4.0, Ly=2.0, alpha=0.1, Lz=1.0)
    bcs = {
        "periodic": (None, None, None),
        "dirichlet": (("dirichlet", "dirichlet"), None, None),
        "neumann": (("free", "free"), None, None),
    }[bc_type]
    derham = Derham(TensorProductGrid(num_elements=[32, 32, 1]), DerhamOptions(degree=[2, 2, 1], bcs=bcs), comm=comm)
    mass_ops = WeightedMassOperators(derham, domain)
    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    def rho(e1, e2, e3):
        return xp.cos(2 * xp.pi * e1) * xp.sin(2 * xp.pi * e2) + 0.3 * xp.sin(4 * xp.pi * e2)

    phis = []
    infos = []
    for solver_name, precond in [
        ("pcg", None),
        ("pcg", "MassMatrixPreconditioner"),
        ("pcg", "StiffnessPreconditioner"),
        ("cg", None),
    ]:
        phi = FEECVariable(space="H1")
        phi.allocate(derham=derham, domain=domain)
        solver = PoissonSolve(rho=rho)
        solver.variables.phi = phi
        solver.options = solver.Options(
            stab_eps=1e-8,
            stab_mat=stab_mat,
            solver=solver_name,
            precond=precond,
            solver_params=SolverParameters(tol=1e-11, maxiter=3000, recycle=False),
        )
        solver.allocate()
        solver(1.0)
        phis.append(phi.spline.vector.toarray())
        infos.append(solver._solver._info)

    # global coefficient arrays (toarray only fills the local part)
    if comm.Get_size() > 1:
        phis = [comm.allreduce(p, op=MPI.SUM) for p in phis]
    if bc_type != "dirichlet":
        # solutions are defined up to a constant (the stabilization is tiny)
        phis = [p - xp.mean(p) for p in phis]
    for p in phis[1:]:
        assert xp.max(xp.abs(p - phis[0])) < 1e-6 * xp.max(xp.abs(phis[0]))
    assert all(info["success"] for info in infos)
    assert infos[2]["niter"] < infos[0]["niter"]


def test_implicit_diffusion_stiffness_dt():
    """With divide_by_dt, the stiffness preconditioner follows changes of dt."""
    from struphy.propagators.implicit_diffusion import ImplicitDiffusion

    domain = domains.Cuboid(l1=0.0, r1=2.0, l2=0.0, r2=1.0, l3=0.0, r3=1.0)
    derham = Derham(
        TensorProductGrid(num_elements=[32, 16, 1]),
        DerhamOptions(degree=[2, 2, 1], bcs=(("dirichlet", "dirichlet"), None, None)),
        comm=comm,
    )
    mass_ops = WeightedMassOperators(derham, domain)
    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    phi = FEECVariable(space="H1")
    phi.allocate(derham=derham, domain=domain)
    phi.spline.vector = derham.P0(lambda e1, e2, e3: xp.sin(xp.pi * e1) * xp.cos(2 * xp.pi * e2))

    prop = ImplicitDiffusion()
    prop.variables.phi = phi
    prop.options = prop.Options(
        sigma_1=1.0,
        sigma_2=1.0,
        sigma_3=0.0,
        divide_by_dt=True,
        precond="StiffnessPreconditioner",
        solver_params=SolverParameters(tol=1e-12, maxiter=100, recycle=False),
    )
    prop.allocate()

    for dt in [0.1, 0.1, 0.01]:
        rhs = (1.0 / dt) * mass_ops.M0.dot(phi.spline.vector)
        prop(dt)
        assert prop._stiffness_pc.sigma == 1.0 / dt
        A = (1.0 / dt) * mass_ops.M0 + derham.grad.T @ mass_ops.M1 @ derham.grad
        r = rhs - A.dot(phi.spline.vector)
        assert xp.sqrt(r.inner(r)) < 1e-9 * xp.sqrt(rhs.inner(rhs))
        # exact inverse on the Cuboid (up to round-off)
        assert prop._solver._info["niter"] <= 3


def test_implicit_diffusion_many_calls_large_sigma_2():
    """Many calls with a large sigma_2 / dt stay finite: the right-hand side sigma_2 / dt M phi^n must not scale the
    padding of the product at every call (with particle sources, whose deposits leave values in the padding, it
    overflowed after about 100 calls of factor 1000, then the solution was NaN)."""
    from struphy.propagators.implicit_diffusion import ImplicitDiffusion

    domain = domains.Cuboid(l1=0.0, r1=1.0, l2=0.0, r2=1.0, l3=0.0, r3=1.0)
    derham = Derham(TensorProductGrid(num_elements=[16, 8, 1]), DerhamOptions(degree=[2, 2, 1]), comm=comm)
    mass_ops = WeightedMassOperators(derham, domain)
    Propagator.derham = derham
    Propagator.domain = domain
    Propagator.mass_ops = mass_ops

    phi = FEECVariable(space="H1")
    phi.allocate(derham=derham, domain=domain)
    phi.spline.vector = derham.P0(lambda e1, e2, e3: xp.sin(2 * xp.pi * e1) * xp.cos(2 * xp.pi * e2))

    prop = ImplicitDiffusion()
    prop.variables.phi = phi
    prop.options = prop.Options(
        sigma_1=1.0,
        sigma_2=1.0,
        sigma_3=0.0,
        divide_by_dt=True,
        precond="MassMatrixPreconditioner",
        solver_params=SolverParameters(tol=1e-12, maxiter=100),
    )
    prop.allocate()
    # values in the padding of the right-hand side, as left by particle deposits (rhs += sources)
    prop._rhs._data[:] = 1.0

    dt = 1e-3
    norm_0 = xp.sqrt(phi.spline.vector.inner(mass_ops.M0.dot(phi.spline.vector)))
    for _ in range(120):
        prop(dt)
    assert xp.all(xp.isfinite(prop._rhs._data))
    norm = xp.sqrt(phi.spline.vector.inner(mass_ops.M0.dot(phi.spline.vector)))
    # heat equation, backward Euler: decay of the mode (eigenvalue 8 pi^2) by (1 + 8 pi^2 dt)^-1 per step
    expected = (1.0 + 8 * xp.pi**2 * dt) ** -120
    assert abs(norm / norm_0 / expected - 1.0) < 0.05, (norm / norm_0, expected)


if __name__ == "__main__":
    # direction = 0
    # bc_type = "dirichlet"
    mapping = ["Cuboid", {"l1": 0.0, "r1": 4.0, "l2": 0.0, "r2": 2.0, "l3": 0.0, "r3": 3.0}]
    # mapping = ['Orthogonal', {'Lx': 4., 'Ly': 2., 'alpha': .1, 'Lz': 3.}]
    # test_poisson_1d(direction, bc_type, mapping, projected_rhs=True, show_plot=True)

    # num_elements = [64, 64, 1]
    # degree = [2, 2, 1]
    # bc_type = 'neumann'
    # # mapping = ['Cuboid', {'l1': 0., 'r1': 4., 'l2': 0., 'r2': 2., 'l3': 0., 'r3': 3.}]
    # # mapping = ['Orthogonal', {'Lx': 4., 'Ly': 2., 'alpha': .1, 'Lz': 1.}]
    # mapping = ['Colella', {'Lx': 4., 'Ly': 2., 'alpha': .1, 'Lz': 1.}]
    # test_poisson_2d(num_elements, degree, bc_type, mapping, projected_rhs=True, show_plot=True)

    test_poisson_accum_1d(mapping, do_plot=True)
