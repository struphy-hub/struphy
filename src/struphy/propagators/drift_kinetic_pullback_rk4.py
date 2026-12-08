"Electromagnetic drift kinetics with the potentials phi and A_par: explicit Runge-Kutta step in mixed variables with pullback."

import logging
from dataclasses import dataclass

import cunumpy as xp
from feectools.linalg.solvers import inverse
from line_profiler import profile

from struphy.feec import preconditioner
from struphy.io.options import LiteralOptions, OptionsBase
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable, PICVariable
from struphy.ode.utils import ButcherTableau
from struphy.pic.accumulation.particles_to_grid import ParticlesToGrid
from struphy.pic.pushing.kernels.push_gc_em_pullback_stage import push_gc_em_pullback_stage
from struphy.pic.pushing.kernels.push_gc_pullback import push_gc_pullback
from struphy.pic.pushing.pusher import Pusher
from struphy.propagators.base import Propagator
from struphy.propagators.gyrokinetic_poisson_solve import GyrokineticPoissonSolve
from struphy.propagators.implicit_diffusion import ImplicitDiffusion
from struphy.utils.utils import check_option

logger = logging.getLogger("struphy")


class DriftKineticPullbackRK4(Propagator):
    r"""Guiding centers of two species (ions and electrons) coupled to the potentials :math:`\phi` and
    :math:`A_\parallel` (quasi-neutrality and parallel Ampère law), in the mixed-variable formulation with pullback
    (:math:`A_\parallel = A^s_\parallel + A^h_\parallel`), integrated with an explicit Runge-Kutta method.

    :ref:`time_discret`: explicit Runge-Kutta (default RK4); the potentials are solved at every stage.

    **Continuous problem.** Find :math:`f_s(\mathbf X, u_\parallel, \mu, t)` (:math:`s \in \{i, e\}`),
    :math:`\phi, A^s_\parallel, A^h_\parallel \in H^1` such that the markers move along

    .. math::

        \dot{\mathbf X} = \frac{1}{B^*_\parallel} \left[ \left( u_\parallel - \frac{A^h_\parallel}{\varepsilon_s}
        \right) \mathbf B^*_s + \mathbf E^*_s \times \mathbf b_0 \right]\,,\qquad
        \dot u_\parallel = \frac{1}{\varepsilon_s} \left[ \frac{\mathbf B^*_s \cdot \mathbf E^*_s}{B^*_\parallel}
        - \partial_t A^s_\parallel \right]\,,

    with :math:`\mathbf E^*_s = -\nabla \phi - \varepsilon_s \mu \nabla |B_0| + u_\parallel \nabla A^h_\parallel`,
    :math:`\mathbf B^*_s = \mathbf B_0 + \varepsilon_s u_\parallel \nabla \times \mathbf b_0
    + \nabla A^s_\parallel \times \mathbf b_0`, :math:`B^*_\parallel = \mathbf b_0 \cdot \mathbf B^*_s`, the
    symplectic part evolves by the ideal Ohm's law

    .. math::

        \partial_t A^s_\parallel = -\mathbf b_0 \cdot \nabla \phi\,,

    and :math:`\phi`, :math:`A^h_\parallel` solve, at each instant, for all :math:`\psi \in H^1`,

    .. math::

        \int P \frac{n_0}{|B_0|^2} \left( \nabla_\perp \psi \cdot \nabla_\perp \phi
        + \alpha_\parallel \nabla_\parallel \psi \nabla_\parallel \phi \right) \textrm d \mathbf x
        &= \frac{1}{\varepsilon_i} \sum_s c_{\rho,s} \int \psi\, n_s \,\textrm d \mathbf x\,,
        \\
        \int \nabla_\perp \psi \cdot \nabla_\perp A^h_\parallel + K n_0\, \psi A^h_\parallel \,\textrm d \mathbf x
        &= \sigma \sum_s c_{j,s} \int \psi\, j_s(u_\parallel) \,\textrm d \mathbf x
        - \int \nabla_\perp \psi \cdot \nabla_\perp A^s_\parallel \,\textrm d \mathbf x\,,

    with the gyrocenter densities :math:`n_s = \iint f_s B^*_\parallel \textrm d u_\parallel \textrm d \mu` and
    currents :math:`j_s(u_\parallel) = \iint u_\parallel f_s B^*_\parallel \textrm d u_\parallel \textrm d \mu`
    (for the control variate, of :math:`f_s - f_{0,s}`; full-f densities get the neutralizing background
    :math:`-n_0`), the coefficients ``rho_coeffs`` :math:`c_{\rho,s}` (polarization factor :math:`P` included),
    ``j_coeffs`` :math:`c_{j,s}`, the skin coefficient ``skin`` :math:`K` and the current coefficient ``sigma``
    :math:`\sigma` (from the model). The physical parallel velocity is
    :math:`v_\parallel = u_\parallel - A^h_\parallel/\varepsilon_s`. After each time step the pullback
    :math:`A^s_\parallel \leftarrow A^s_\parallel + A^h_\parallel`,
    :math:`u_\parallel \leftarrow u_\parallel - A^h_\parallel/\varepsilon_s` (at fixed :math:`v_\parallel`, hence
    fixed :math:`f_s`) resets :math:`A^h_\parallel` to (nearly) zero, which keeps the skin term
    :math:`K n_0 A^h_\parallel` and the marker current, which nearly cancel, small (cancellation problem).

    **Semi-discrete problem.** :math:`\boldsymbol \phi, \mathbf a^s, \mathbf a^h \in \mathbb R^{N_0}` are the
    coefficients in :math:`V^0_h`, the markers :math:`(\boldsymbol \eta_p, u_{\parallel,p}, \mu_p, w_p)`:

    .. math::

        \mathbb G^\top \left( \mathbb M^1_\textnormal{gyro} + \alpha_\parallel \mathbb M^1_{\parallel} \right)
        \mathbb G\, \boldsymbol \phi &= \frac{1}{\varepsilon_i} \sum_s c_{\rho,s} \sum_p w_p \Lambda^0(\boldsymbol \eta_p)\,,
        \\
        \left( \mathbb G^\top \mathbb M^1_\perp \mathbb G + K \mathbb M^0_{n_0} \right) (\mathbf a^s + \mathbf a^h)
        &= K \mathbb M^0_{n_0} \mathbf a^s + \sigma \sum_s c_{j,s} \sum_p w_p u_{\parallel,p}
        \Lambda^0(\boldsymbol \eta_p)\,,
        \\
        \mathbb M^0 \dot{\mathbf a}^s &= - \mathbb M^{01}_{\mathbf b_0} \mathbb G \boldsymbol \phi\,,

    where :math:`\mathbb M^1_\textnormal{gyro}` and :math:`\mathbb M^1_\parallel` are the mass matrices of
    :class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve` (weights
    :math:`\frac{n_0}{|B_0|^2}(G^{-1} - \mathbf b_0 \mathbf b_0^\top)` and
    :math:`\frac{n_0}{|B_0|^2} \mathbf b_0 \mathbf b_0^\top`), :math:`\mathbb M^1_\perp`
    (:attr:`~struphy.feec.mass.WeightedMassOperators.M1perp`) the unweighted one with
    :math:`G^{-1} - \mathbf b_0 \mathbf b_0^\top`, :math:`\mathbb M^0_{n_0}`
    (:attr:`~struphy.feec.mass.WeightedMassOperators.M0ad`) the :math:`n_0`-weighted 0-form mass matrix and
    :math:`\mathbb M^{01}_{\mathbf b_0}` the mixed mass matrix (rows :math:`V^0_h`, columns :math:`V^1_h`) with the
    weight :math:`\sqrt g\, \hat{\mathbf b}_0` (contravariant components), i.e. the weak form of
    :math:`\mathbf b_0 \cdot \nabla \phi`. The first two systems are solved with
    :class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve` (without adiabatic electrons,
    ``which_geometry=None``) and :class:`~struphy.propagators.implicit_diffusion.ImplicitDiffusion` (variable
    :math:`\mathbf a^s` before the solve, :math:`\mathbf a^s + \mathbf a^h` after it). The markers move with the
    kernel :func:`~struphy.pic.pushing.kernels.push_gc_em_pullback_stage.push_gc_em_pullback_stage_kernels.push_gc_em_pullback_stage`,
    which evaluates :math:`\partial_t A^s_\parallel` as the spline of :math:`\dot{\mathbf a}^s`. The skin term uses
    the density :math:`n_0` of the MHD equilibrium: the background densities of the species must be :math:`n_0`
    (ions) and :math:`Z_i n_0 / |Z_e|` (electrons), otherwise the skin term does not cancel the part
    :math:`-n_s A^h_\parallel / \varepsilon_s` of the marker current.

    **Time discretization.** The ODE system for the markers of both species and :math:`\mathbf a^s` is integrated
    with the explicit Runge-Kutta method of ``butcher`` (default RK4; only tableaux with ``a`` on the first
    sub-diagonal). Before each stage, :math:`\boldsymbol \phi` and :math:`\mathbf a^h` are solved from the markers
    and :math:`\mathbf a^s` of that stage, and :math:`\dot{\mathbf a}^s` is computed (a mass-matrix solve). After the
    last stage, :math:`\mathbf a^h` is solved once more and the pullback is applied:
    :math:`\mathbf a^s \leftarrow \mathbf a^s + \mathbf a^h`, :math:`u_{\parallel,p} \leftarrow u_{\parallel,p} -
    A^h_\parallel(\boldsymbol \eta_p) / \varepsilon_s`. The variable ``a_par`` holds :math:`\mathbf a^s` (after
    the pullback, the total :math:`A_\parallel` up to the small rest :math:`\mathbf a^h` of the next solve). The
    scheme is explicit: the time step is limited by the fastest mode, the :math:`\omega_H` mode
    (:math:`\alpha_\parallel = 0`) or the electron transit.

    Parameters
    ----------
    rho : list of ParticlesToGrid, optional
        Guiding-center density deposits of the ions and the electrons (quasi-neutrality).
    rho_coeffs : list of float, optional
        Coefficients :math:`c_{\rho,s}` of the densities.
    j_par : list of ParticlesToGrid, optional
        Parallel current deposits (:math:`w_p u_{\parallel,p}`) of the ions and the electrons.
    j_coeffs : list of float, optional
        Coefficients :math:`c_{j,s}` of the currents.
    epsilon : float
        Normalized cyclotron period of the ions (quasi-neutrality).
    Z : int
        Charge number of the ions.
    skin : float
        Skin coefficient :math:`K > 0` of the parallel Ampère law.
    sigma : float
        Coefficient :math:`\sigma` of the currents in the parallel Ampère law.
    """

    class Variables:
        def __init__(self):
            self._ions: PICVariable = None
            self._electrons: PICVariable = None
            self._phi: FEECVariable = None
            self._a_par: FEECVariable = None

        @property
        def ions(self) -> PICVariable:
            return self._ions

        @ions.setter
        def ions(self, new):
            assert isinstance(new, PICVariable)
            assert new.space == "Particles5D"
            self._ions = new

        @property
        def electrons(self) -> PICVariable:
            return self._electrons

        @electrons.setter
        def electrons(self, new):
            assert isinstance(new, PICVariable)
            assert new.space == "Particles5D"
            self._electrons = new

        @property
        def phi(self) -> FEECVariable:
            return self._phi

        @phi.setter
        def phi(self, new):
            assert isinstance(new, FEECVariable)
            assert new.space == "H1"
            self._phi = new

        @property
        def a_par(self) -> FEECVariable:
            return self._a_par

        @a_par.setter
        def a_par(self, new):
            assert isinstance(new, FEECVariable)
            assert new.space == "H1"
            self._a_par = new

    def __init__(
        self,
        rho: list = None,
        rho_coeffs: list = None,
        j_par: list = None,
        j_coeffs: list = None,
        epsilon: float = 1.0,
        Z: int = 1,
        skin: float = 1.0,
        sigma: float = 1.0,
    ):
        self.variables = self.Variables()
        for src in (rho or []) + (j_par or []):
            assert isinstance(src, ParticlesToGrid)
        self.rho = rho
        self.rho_coeffs = rho_coeffs
        self.j_par = j_par
        self.j_coeffs = j_coeffs
        self.epsilon = epsilon
        self.Z = Z
        self.skin = skin
        self.sigma = sigma

    @dataclass(repr=False)
    class Options(OptionsBase):
        r"""Configuration options for :class:`DriftKineticPullbackRK4`.

        Parameters
        ----------
        butcher : ButcherTableau, default=None
            Explicit Runge-Kutta method; ``None`` gives ``ButcherTableau("rk4")``.

        alpha_par : float, default=0.0
            Parallel polarization :math:`\alpha_\parallel \geq 0` of the quasi-neutrality equation, see
            :class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve`. 0 is the standard
            model; its operator is singular for potentials varying only along :math:`\mathbf b_0`.

        poisson_precond : LiteralOptions.OptsDiffusionPrecond, default=None
            Preconditioner of the quasi-neutrality solve (pcg).

        poisson_solver_params : SolverParameters, default=None
            Solver parameters of the quasi-neutrality solve; ``None`` gives ``SolverParameters()``.

        ampere_precond : LiteralOptions.OptsDiffusionPrecond, default="MassMatrixPreconditioner"
            Preconditioner of the parallel Ampère solve (pcg).

        ampere_solver_params : SolverParameters, default=None
            Solver parameters of the parallel Ampère solve; ``None`` gives ``SolverParameters()``.

        mass_solver_params : SolverParameters, default=None
            Solver parameters of the 0-form mass-matrix solve for :math:`\partial_t A^s_\parallel` (pcg with
            the mass-matrix preconditioner); ``None`` gives ``SolverParameters()``.
        """

        butcher: ButcherTableau = None
        alpha_par: float = 0.0
        poisson_precond: LiteralOptions.OptsDiffusionPrecond = None
        poisson_solver_params: SolverParameters = None
        ampere_precond: LiteralOptions.OptsDiffusionPrecond = "MassMatrixPreconditioner"
        ampere_solver_params: SolverParameters = None
        mass_solver_params: SolverParameters = None

        def __post_init__(self):
            check_option(self.poisson_precond, LiteralOptions.OptsDiffusionPrecond)
            check_option(self.ampere_precond, LiteralOptions.OptsDiffusionPrecond)
            assert self.alpha_par >= 0.0, f"alpha_par must be >= 0, got {self.alpha_par}."
            if self.butcher is None:
                self.butcher = ButcherTableau("rk4")
            # the stage kernels support tableaux with a on the first sub-diagonal only (raises otherwise)
            self.butcher.a_stage
            if self.poisson_solver_params is None:
                self.poisson_solver_params = SolverParameters()
            if self.ampere_solver_params is None:
                self.ampere_solver_params = SolverParameters()
            if self.mass_solver_params is None:
                self.mass_solver_params = SolverParameters()

    @property
    def options(self) -> Options:
        if not hasattr(self, "_options"):
            self._options = self.Options()
        return self._options

    @options.setter
    def options(self, new):
        assert isinstance(new, self.Options)
        self._options = new
        logger.info(f"\nNew options for propagator '{self.__class__.__name__}':\n{self._options}")

    @profile
    def allocate(self):
        assert self.skin > 0.0, f"The skin coefficient must be positive, got {self.skin}."
        derham = self.derham
        opts = self.options
        species = (self.variables.ions, self.variables.electrons)
        self._eps_s = [var.species.equation_params.epsilon for var in species]

        # quasi-neutrality (no adiabatic electrons, no flux-surface average)
        self._qn = GyrokineticPoissonSolve(
            rho=self.rho,
            rho_coeffs=self.rho_coeffs,
            epsilon=self.epsilon,
            Z=self.Z,
            adiabatic_electrons=False,
        )
        self._qn.options = GyrokineticPoissonSolve.Options(
            which_geometry=None,
            alpha_par=opts.alpha_par,
            precond=opts.poisson_precond,
            solver_params=opts.poisson_solver_params,
        )
        self._qn.variables.phi = self.variables.phi
        self._qn.allocate()

        # parallel Ampere law for a^s + a^h: (G^T M1perp G + K M0ad) a = K M0ad a^s + sigma sum_s c_s j_s
        self._a_tot = FEECVariable(space="H1")
        self._a_tot.allocate(derham, domain=self.domain)
        self._ampere = ImplicitDiffusion(
            rho=self.j_par,
            rho_coeffs=self.j_coeffs,
            neutralizing_background=False,
        )
        self._ampere.options = ImplicitDiffusion.Options(
            sigma_1=self.skin,
            sigma_2=self.skin,
            sigma_3=self.sigma,
            divide_by_dt=False,
            stab_mat="M0ad",
            diffusion_mat="M1perp",
            precond=opts.ampere_precond,
            solver_params=opts.ampere_solver_params,
        )
        self._ampere.variables.phi = self._a_tot
        self._ampere.allocate()

        # d_t a^s = - M0^{-1} M01_b0 G phi
        eq = self.mass_ops.eq_mhd
        self._M01b = self.mass_ops.create_weighted_mass(
            "Hcurl",
            "H1",
            weights=[[eq.unit_b2_1, eq.unit_b2_2, eq.unit_b2_3]],
            name="M01b0",
            assemble=True,
        )
        msp = opts.mass_solver_params
        self._M0_inv = inverse(
            self.mass_ops.M0,
            "pcg",
            pc=preconditioner.MassMatrixPreconditioner(self.mass_ops.M0),
            tol=msp.tol,
            maxiter=msp.maxiter,
            verbose=msp.verbose,
            recycle=msp.recycle,
        )

        # FE vectors (polar or tensor-product) and tensor-product coefficients for the kernels
        self._E0T = derham.extraction_ops["0"].transpose()
        self._E1T = derham.extraction_ops["1"].transpose()
        v0 = self.variables.phi.spline.vector.space
        v1 = derham.grad.codomain
        self._a_s = self.variables.a_par.spline.vector
        self._a_s0 = v0.zeros()
        self._a_s_acc = v0.zeros()
        self._a_h = v0.zeros()
        self._dt_a_s = v0.zeros()
        self._tmp0 = v0.zeros()
        self._tmp1 = v1.zeros()
        self._a_h_tp = derham.V0.zeros()
        self._dt_a_s_tp = derham.V0.zeros()
        self._grad_phi_tp = derham.V1.zeros()
        self._grad_a_s_tp = derham.V1.zeros()
        self._grad_a_h_tp = derham.V1.zeros()

        # pushers (one per species, MPI sorted after each stage for the deposits of the next one)
        tp = self.projected_equil.tp
        butcher = opts.butcher
        self._butcher = butcher
        self._pushers = []
        self._pullbacks = []
        for var, eps in zip(species, self._eps_s):
            args_kernel = (
                derham.args_derham,
                eps,
                tp.b2[0]._data,
                tp.b2[1]._data,
                tp.b2[2]._data,
                tp.curl_unit_b2[0]._data,
                tp.curl_unit_b2[1]._data,
                tp.curl_unit_b2[2]._data,
                tp.unit_b1[0]._data,
                tp.unit_b1[1]._data,
                tp.unit_b1[2]._data,
                tp.gradB1[0]._data,
                tp.gradB1[1]._data,
                tp.gradB1[2]._data,
                tp.absB0._data,
                tp.curl_unit_b_dot_b0._data,
                self._grad_phi_tp[0]._data,
                self._grad_phi_tp[1]._data,
                self._grad_phi_tp[2]._data,
                self._grad_a_s_tp[0]._data,
                self._grad_a_s_tp[1]._data,
                self._grad_a_s_tp[2]._data,
                self._a_h_tp._data,
                self._grad_a_h_tp[0]._data,
                self._grad_a_h_tp[1]._data,
                self._grad_a_h_tp[2]._data,
                self._dt_a_s_tp._data,
                butcher.a_stage,
                butcher.b,
                butcher.c,
            )
            self._pushers.append(
                Pusher(
                    var.particles,
                    push_gc_em_pullback_stage,
                    args_kernel,
                    self.domain.args_domain,
                    alpha_in_kernel=1.0,
                    n_stages=butcher.n_stages,
                    mpi_sort="each",
                    pushes_eta=True,
                )
            )
            self._pullbacks.append(
                Pusher(
                    var.particles,
                    push_gc_pullback,
                    (derham.args_derham, eps, self._a_h_tp._data),
                    self.domain.args_domain,
                    alpha_in_kernel=1.0,
                    pushes_eta=False,
                )
            )

        self._info = opts.poisson_solver_params.info or opts.ampere_solver_params.info

    def solve_potentials(self):
        r"""Solve the quasi-neutrality equation for :math:`\boldsymbol \phi` and the parallel Ampère law for
        :math:`\mathbf a^h` from the current markers and :math:`\mathbf a^s`, compute
        :math:`\dot{\mathbf a}^s`, and update the tensor-product coefficients used by the kernels."""
        derham = self.derham

        # phi (written to the variable phi by the solve)
        self._qn(1.0)
        phi = self.variables.phi.spline.vector

        # a^h = (a^s + a^h) - a^s
        self._a_s.copy(out=self._a_tot.spline.vector)
        self._a_tot.spline.vector.update_ghost_regions()
        self._ampere(1.0)
        self._a_tot.spline.vector.copy(out=self._a_h)
        self._a_h -= self._a_s

        # d_t a^s = - M0^{-1} M01_b0 G phi
        grad_phi = derham.grad.dot(phi, out=self._tmp1)
        rhs = self._M01b.dot(grad_phi, out=self._tmp0)
        rhs *= -1.0
        self._M0_inv.solve(rhs, out=self._dt_a_s)

        # tensor-product coefficients for the kernels
        self._E1T.dot(grad_phi, out=self._grad_phi_tp)
        self._E1T.dot(derham.grad.dot(self._a_s, out=self._tmp1), out=self._grad_a_s_tp)
        self._E1T.dot(derham.grad.dot(self._a_h, out=self._tmp1), out=self._grad_a_h_tp)
        self._E0T.dot(self._a_h, out=self._a_h_tp)
        self._E0T.dot(self._dt_a_s, out=self._dt_a_s_tp)
        for vec in (self._grad_phi_tp, self._grad_a_s_tp, self._grad_a_h_tp, self._a_h_tp, self._dt_a_s_tp):
            vec.update_ghost_regions()

    def pullback(self):
        r"""Pullback with the :math:`\mathbf a^h` of the last :meth:`solve_potentials`:
        :math:`\mathbf a^s \leftarrow \mathbf a^s + \mathbf a^h`, :math:`u_{\parallel,p} \leftarrow u_{\parallel,p}
        - A^h_\parallel(\boldsymbol \eta_p) / \varepsilon_s`, and the control-variate weights at the new
        coordinates."""
        for pullback in self._pullbacks:
            pullback(0.0)
        self._a_s += self._a_h
        self._a_s.update_ghost_regions()
        for var in (self.variables.ions, self.variables.electrons):
            if var.particles.control_variate:
                var.particles.update_weights()

    @property
    def poisson(self) -> GyrokineticPoissonSolve:
        """The quasi-neutrality solve (e.g. for its :meth:`quadratic_form`)."""
        return self._qn

    def perp_quadratic_form(self, a) -> float:
        r""":math:`\mathbf a^\top \mathbb G^\top \mathbb M^1_\perp \mathbb G\, \mathbf a`, i.e.
        :math:`\int |\nabla_\perp A_\parallel|^2 \textrm d \mathbf x` (collective)."""
        grad_a = self.derham.grad.dot(a, out=self._tmp1)
        return grad_a.inner(self.mass_ops.M1perp.dot(grad_a))

    @property
    def a_h(self):
        """Coefficients of :math:`A^h_\\parallel` of the last solve (after a step: the rest after the pullback)."""
        return self._a_h

    @profile
    def __call__(self, dt):
        butcher = self._butcher
        a_stage, b = butcher.a_stage, butcher.b
        n_stages = butcher.n_stages

        self._a_s.copy(out=self._a_s0)
        self._a_s_acc *= 0.0

        for pusher in self._pushers:
            pusher.start_push()

        for stage in range(n_stages):
            # potentials at the stage (markers sorted, a^s of the stage)
            self.solve_potentials()

            # markers of both species
            for pusher in self._pushers:
                pusher.push_stage(dt, stage)

            # a^s, as in the kernels: a^s = a^s_0 + dt a_stage k + last * sum_stages dt b k
            self._a_s_acc.mul_iadd(dt * b[stage], self._dt_a_s)
            self._a_s0.copy(out=self._a_s)
            self._a_s.mul_iadd(dt * a_stage[stage], self._dt_a_s)
            if stage == n_stages - 1:
                self._a_s += self._a_s_acc
            self._a_s.update_ghost_regions()

        for pusher in self._pushers:
            pusher.finish_push()

        # pullback: potentials at t^{n+1}, then a^s <- a^s + a^h and u <- u - A^h / epsilon_s
        self.solve_potentials()
        self.pullback()

        if self._info:
            # M0-norm on all ranks (collective), printed on rank 0
            norm_h = xp.sqrt(self._a_h.inner(self.mass_ops.M0.dot(self._a_h, out=self._tmp0)))
            if self.rank == 0:
                logger.info(f"{self.__class__.__name__}: |a^h|_M0 before pullback = {norm_h}")
