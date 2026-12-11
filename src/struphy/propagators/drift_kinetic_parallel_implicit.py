"Implicit, energy-conserving parallel coupling of two drift-kinetic species with the potentials phi and A_par."

import logging
from dataclasses import dataclass

import cunumpy as xp
from line_profiler import profile

from struphy.feec import preconditioner
from struphy.io.options import LiteralOptions, OptionsBase
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable, PICVariable
from struphy.pic.accumulation.kernels.dk_parallel_implicit import dk_parallel_implicit
from struphy.pic.accumulation.particles_to_grid import AccumulatorVector, ParticlesToGrid
from struphy.pic.pushing.kernels.push_gc_parallel_implicit import push_gc_parallel_implicit
from struphy.pic.pushing.pusher import Pusher
from struphy.propagators.base import Propagator
from struphy.propagators.gyrokinetic_poisson_solve import GyrokineticPoissonSolve
from struphy.propagators.utils import MagneticPerturbationProjection
from struphy.utils.utils import check_option

logger = logging.getLogger("struphy")


class DriftKineticParallelImplicit(Propagator):
    r"""Parallel motion of two guiding-center species (ions and electrons) coupled implicitly to the potentials
    :math:`\phi` (quasi-neutrality) and :math:`A_\parallel` (parallel Ampère law), energy conserving.

    **Continuous problem.** For each species :math:`s` with :math:`q_s = m_s/\varepsilon_s` (charge in units of
    :math:`Z_i e/\varepsilon_i`; :math:`m_s` in units of :math:`m_i`), find the trajectories
    :math:`(\mathbf X, v_\parallel)` and :math:`\phi, A_\parallel \in H^1` with

    .. math::

        \dot{\mathbf X} = v_\parallel \mathbf c\,,\qquad
        \dot v_\parallel = -\frac{1}{\varepsilon_s} \left( \mathbf c \cdot \nabla \phi
        + \frac{\partial A_\parallel}{\partial t} \right) - \mu\, \mathbf c \cdot \nabla |B_0|\,,\qquad
        \mathbf c = \frac{\mathbf B^*}{B^*_\parallel}\,,

    with :math:`\mathbf B^* = \mathbf B_0 + \delta \mathbf B + \varepsilon_s v_\parallel \nabla \times \mathbf b_0`
    frozen in the step, and the constraints (quasi-neutrality and parallel Ampère law)

    .. math::

        -\nabla \cdot \left( P \frac{n_0}{|\mathbf B_0|^2} (\nabla_\perp + \alpha_\parallel \nabla_\parallel)
        \phi \right) &= \sum_s q_s n_s\,,
        \\
        -\frac{1}{\beta} \nabla \cdot \nabla_\perp A_\parallel &= \sum_s q_s n_s u_{\parallel,s}\,,\qquad
        \beta = \varepsilon_i^2 \kappa_i^2\,.

    This is the parallel sub-flow of the Poisson splitting of the drift-kinetic system with :math:`\phi` and
    :math:`A_\parallel` in the :math:`v_\parallel` formulation; it conserves
    :math:`W = \sum_s \frac{m_s}{2} \int f_s v_\parallel^2 + \frac12 \int P \frac{n_0}{|\mathbf B_0|^2}
    (|\nabla_\perp \phi|^2 + \alpha_\parallel |\nabla_\parallel \phi|^2) + \frac{1}{2\beta} \int
    |\nabla_\perp A_\parallel|^2` (and the magnetic-moment energy up to the frozen path).

    **Semi-discrete problem.** With :math:`\boldsymbol \phi, \mathbf a \in \mathbb R^{N_0}`, the markers
    :math:`(\boldsymbol \eta_p, v_{\parallel,p}, w_p)`, :math:`\mathbb Q = P\, \mathbb G^\top
    \mathbb M^1_{\perp,\alpha} \mathbb G` (the operator of
    :class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve`, scaled) and
    :math:`\mathbb S = \mathbb G^\top \mathbb M^1_\perp \mathbb G`
    (:attr:`~struphy.feec.mass.WeightedMassOperators.M1perp`):

    .. math::

        \dot{\boldsymbol \eta}_p &= v_{\parallel,p} \mathbf c_p\,,
        \\
        \dot v_{\parallel,p} &= -\frac{1}{\varepsilon_s} \left( \mathbf c_p \cdot \hat\nabla \phi_h
        + \dot A_h \right)(\boldsymbol \eta_p) - \mu_p\, \mathbf c_p \cdot \hat\nabla \hat B(\boldsymbol \eta_p)\,,
        \\
        \mathbb Q \boldsymbol \phi &= \sum_p q_p w_p \Lambda^0(\boldsymbol \eta_p)\,,
        \\
        \frac1\beta \mathbb S \mathbf a &= \sum_p q_p w_p v_{\parallel,p} \Lambda^0(\boldsymbol \eta_p)\,.

    **Time discretization.** The quasi-neutrality equation is solved for :math:`\boldsymbol \phi^n` at the current
    positions (:class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve`, options
    ``alpha_par``, ``poisson_precond``, ``poisson_solver_params``). Then the implicit mid-point rule, with ``n_picard`` Picard iterations on the marker positions: the
    predictor :math:`\boldsymbol \eta^*_p = \boldsymbol \eta^n_p + \Delta t\, v^n_{\parallel,p} \mathbf c_p`, the
    mid-point :math:`\bar{\boldsymbol \eta}_p = (\boldsymbol \eta^n_p + \boldsymbol \eta^*_p)/2`, and with
    :math:`g_{p,i} = \mathbf c_p \cdot \hat\nabla \Lambda^0_i(\bar{\boldsymbol \eta}_p)`,
    :math:`L_{p,i} = \Lambda^0_i(\bar{\boldsymbol \eta}_p)`, :math:`H_p = (\frac{\Delta t}{2} \mathbf g_p^\top,
    \mathbf L_p^\top)` and :math:`D_p = \frac{m_s}{\varepsilon_s^2} w_{0,p}`, the symmetric positive (semi-)definite
    system for the mid-point potential :math:`\bar{\boldsymbol \phi}` and :math:`\mathbf b = \bar{\mathbf a} -
    \mathbf a^n`

    .. math::

        \left[ \begin{pmatrix} \mathbb Q & 0 \\ 0 & \mathbb S/\beta \end{pmatrix} + \sum_p D_p H_p^\top H_p \right]
        \begin{pmatrix} \bar{\boldsymbol \phi} \\ \mathbf b \end{pmatrix}
        = \begin{pmatrix} \mathbb Q \boldsymbol \phi^n \\ -\mathbb S \mathbf a^n/\beta \end{pmatrix}
        + \sum_p \frac{m_s}{\varepsilon_s} w_p v^n_{\parallel,p} H_p^\top\,,

    solved matrix-free with pcg (one accumulation per iteration, kernel
    :func:`~struphy.pic.accumulation.kernels.dk_parallel_implicit.dk_parallel_implicit_kernels.dk_parallel_implicit`),
    then

    .. math::

        \bar v_{\parallel,p} &= v^n_{\parallel,p} - \frac{1}{\varepsilon_s} H_p \begin{pmatrix} \bar{\boldsymbol \phi}
        \\ \mathbf b \end{pmatrix} - \frac{\Delta t}{2} \mu_p \mathbf c_p \cdot \hat\nabla \hat B(\bar{\boldsymbol
        \eta}_p)\,,
        \\
        v^{n+1}_{\parallel,p} &= 2 \bar v_{\parallel,p} - v^n_{\parallel,p}\,,
        \\
        \boldsymbol \eta^{n+1}_p &= \boldsymbol \eta^n_p + \Delta t\, \bar v_{\parallel,p} \mathbf c_p\,,
        \\
        \boldsymbol \phi^{n+1} &= 2 \bar{\boldsymbol \phi} - \boldsymbol \phi^n\,,
        \\
        \mathbf a^{n+1} &= \mathbf a^n + 2 \mathbf b\,,

    (kernel :func:`~struphy.pic.pushing.kernels.push_gc_parallel_implicit.push_gc_parallel_implicit_kernels.push_gc_parallel_implicit`),
    and :math:`\delta \mathbf B` from :math:`\mathbf a^{n+1}`
    (:class:`~struphy.propagators.utils.MagneticPerturbationProjection`). The energy :math:`W` (with the full-f
    weights :math:`w_{0,p}` in the kinetic energy, :math:`\mu = 0` and without control variate) is conserved exactly for any positions in
    :math:`H_p`, also without iterating on them; the quasi-neutrality :math:`\mathbb Q \boldsymbol \phi^{n+1} =
    \boldsymbol \rho(\boldsymbol \eta^{n+1})` holds up to the error of the predictor (or exactly, with
    ``resolve_potential=True``, at the price of exact energy conservation). The implicitness acts as a parallel
    polarization :math:`(\Delta t/2)^2 \sum_p D_p \mathbf g_p \mathbf g_p^\top`: the scheme is stable for any
    :math:`\Delta t`, also for :math:`\alpha_\parallel = 0`.

    *No mixed variables needed.* The step stays in the physical parallel velocity :math:`v_\parallel` and ``a_par``
    is the total :math:`A_\parallel`; there is no ideal Ohm's law and no separate pullback, unlike the explicit
    :class:`~struphy.propagators.drift_kinetic_pullback_rk4.DriftKineticPullbackRK4`. The mixed variables
    (:math:`A_\parallel = A^s_\parallel + A^h_\parallel`, :math:`p_\parallel = v_\parallel +
    A^h_\parallel/\varepsilon_s`) solve two problems of explicit schemes, neither of which arises here: (i) the
    inductive force :math:`\partial_t A_\parallel` of the :math:`v_\parallel` formulation is implicit, but here it is
    :math:`2 \mathbf b/\Delta t` from the same linear system as :math:`\bar{\boldsymbol \phi}`; (ii) the skin term
    and the marker current of the :math:`p_\parallel` formulation nearly cancel (cancellation problem) when the skin
    term uses the equilibrium density, but here the skin part :math:`\sum_p D_p \mathbf L_p \mathbf L_p^\top` of the
    matrix is assembled from the same markers as the current, so nothing cancels. Since the split of
    :math:`A_\parallel` does not change the physical state (up to terms cubic in the perturbations), an Ohm's law
    step would essentially only change the unknowns of the linear system. Read in mixed variables
    (:math:`A^s_\parallel = \mathbf a^n` frozen in the step), :math:`\mathbf b` is :math:`A^h_\parallel` at the
    mid-point (zero at the start of each step) and :math:`2 \mathbf b` its value at the end:
    :math:`\mathbf a^{n+1} = \mathbf a^n + 2 \mathbf b` moves it into the field, and :math:`v^{n+1}_{\parallel,p} = 2
    \bar v_{\parallel,p} - v^n_{\parallel,p}` contains the marker shift :math:`-\frac{2}{\varepsilon_s} \mathbf
    L_p^\top \mathbf b`: the pullback, applied in every step.

    With the control variate, the right-hand side uses the
    weights :math:`w_p` of :math:`f - f_0` and the matrix the full-f weights (the energy is then conserved up to the
    noise of the background current). Supported: periodic marker boundary conditions, no pole, no polar splines.

    Parameters
    ----------
    rho : list of ParticlesToGrid
        Charge deposits of the ions and the electrons (for the quasi-neutrality solve of ``resolve_potential``).
    rho_coeffs : list of float
        Coefficients :math:`(Z_s/Z_i)/P` of the deposits (as for
        :class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve`).
    epsilon : float
        :math:`\varepsilon_i` of the ions.
    Z : int
        Charge number of the ions.
    sigma : float
        :math:`\varepsilon_i \kappa_i^2` (current coefficient of the parallel Ampère law), :math:`\beta =
        \varepsilon_i \sigma`.
    """

    class Variables:
        def __init__(self):
            self._ions: PICVariable = None
            self._electrons: PICVariable = None
            self._phi: FEECVariable = None
            self._a_par: FEECVariable = None
            self._b_field: FEECVariable = None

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

        @property
        def b_field(self) -> FEECVariable:
            return self._b_field

        @b_field.setter
        def b_field(self, new):
            assert isinstance(new, FEECVariable)
            assert new.space == "Hdiv"
            self._b_field = new

    def __init__(
        self,
        rho: list = None,
        rho_coeffs: list = None,
        epsilon: float = 1.0,
        Z: int = 1,
        sigma: float = 1.0,
    ):
        self.variables = self.Variables()
        for src in rho or []:
            assert isinstance(src, ParticlesToGrid)
        self.rho = rho
        self.rho_coeffs = rho_coeffs
        self.epsilon = epsilon
        self.Z = Z
        self.sigma = sigma

    @dataclass(repr=False)
    class Options(OptionsBase):
        r"""Configuration options for :class:`DriftKineticParallelImplicit`.

        Parameters
        ----------
        alpha_par : float, default=0.0
            Parallel polarization :math:`\alpha_\parallel \geq 0` in the quasi-neutrality operator.
        solver_params : SolverParameters, default=None
            Parameters of the matrix-free pcg of the implicit step (``tol`` relative to the right-hand side);
            ``None`` gives ``SolverParameters(tol=1e-10, maxiter=1000)``.
        n_picard : int, default=2
            Number of solves of the implicit step; after each, the predicted positions are replaced by
            :math:`\boldsymbol \eta^n_p + \Delta t\, \bar v_{\parallel,p} \mathbf c_p` (Picard iteration on the
            positions, warm-started pcg). The energy is conserved for any number; more iterations reduce the error of
            the quasi-neutrality at the new positions (large for fast electrons with one solve).
        picard_tol : float, default=1e-6
            Relative tolerance of the pcg in all but the last Picard iteration (these only predict the positions; the
            last solve, with ``solver_params.tol``, gives the energy conservation).
        precond : bool, default=True
            Block-diagonal preconditioner of the pcg: :class:`~struphy.feec.preconditioner.StiffnessPreconditioner` of
            :math:`\mathbb G^\top (P \mathbb M^1_{\perp,\alpha} + (\Delta t/2)^2 N \mathbb M^1_{\parallel}) \mathbb G`
            and of :math:`\mathbb S/\beta + N \mathbb M^0_{n_0}` (the marker matrices replaced by their analogs with
            the equilibrium density, :math:`N = \sum_s m_s n_{0,s} / (\varepsilon_s^2 n_0)`).
        resolve_potential : bool, default=False
            Solve the quasi-neutrality equation at the new positions for :math:`\boldsymbol \phi^{n+1}` instead of
            :math:`2 \bar{\boldsymbol \phi} - \boldsymbol \phi^n` (exact quasi-neutrality, energy conserved only up
            to the error of the predictor).
        poisson_precond : LiteralOptions.OptsDiffusionPrecond, default="MassMatrixPreconditioner"
            Preconditioner of the quasi-neutrality solve (``resolve_potential``).
        poisson_solver_params : SolverParameters, default=None
            Solver parameters of the quasi-neutrality solve; ``None`` gives ``SolverParameters()``.
        mass_solver_params : SolverParameters, default=None
            Solver parameters of the mass-matrix solve for the magnetic perturbation; ``None`` gives
            ``SolverParameters()``.
        """

        alpha_par: float = 0.0
        solver_params: SolverParameters = None
        n_picard: int = 2
        picard_tol: float = 1e-6
        precond: bool = True
        resolve_potential: bool = False
        poisson_precond: LiteralOptions.OptsDiffusionPrecond = "MassMatrixPreconditioner"
        poisson_solver_params: SolverParameters = None
        mass_solver_params: SolverParameters = None

        def __post_init__(self):
            assert self.alpha_par >= 0.0, f"alpha_par must be >= 0, got {self.alpha_par}."
            assert isinstance(self.resolve_potential, bool)
            assert isinstance(self.precond, bool)
            assert self.picard_tol > 0.0, f"picard_tol must be > 0, got {self.picard_tol}."
            assert isinstance(self.n_picard, int) and self.n_picard >= 1, f"n_picard must be >= 1, got {self.n_picard}."
            check_option(self.poisson_precond, LiteralOptions.OptsDiffusionPrecond)
            if self.solver_params is None:
                self.solver_params = SolverParameters(tol=1e-10, maxiter=1000)
            if self.poisson_solver_params is None:
                self.poisson_solver_params = SolverParameters()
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
        derham = self.derham
        opts = self.options
        assert not derham.polar_splines, f"{self.__class__.__name__} does not support polar splines yet."
        assert not self.domain.pole, f"{self.__class__.__name__} does not support a domain with a pole yet."
        for var in (self.variables.ions, self.variables.electrons):
            # boundary conditions act on the predicted positions; only periodic ones are consistent with the mid-point
            assert all(b == "periodic" for b in var.particles.bc), (
                f"{self.__class__.__name__} needs periodic marker boundary conditions, got {var.particles.bc}."
            )
        assert self.rho_coeffs is not None and len(self.rho_coeffs) == 2, "rho_coeffs of ions and electrons needed."

        species = (self.variables.ions, self.variables.electrons)
        eps_i = self.epsilon
        # P from the ion coefficient 1/P; charge ratios Z_s/Z_i from the coefficients
        pol = 1.0 / self.rho_coeffs[0]
        self._eps_s = [var.species.equation_params.epsilon for var in species]
        z_ratio = [c * pol for c in self.rho_coeffs]
        # masses m_s = q_s eps_s with q_s = (Z_s/Z_i)/eps_i
        self._mass_s = [zr / eps_i * eps for zr, eps in zip(z_ratio, self._eps_s)]
        self._beta = eps_i * self.sigma

        # quasi-neutrality: its operator (scaled to Q) and, optionally, the solve at the new positions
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
        # Q = P grad^T M grad: the quasi-neutrality solve is grad^T M grad phi = sigma_3 sum_s c_s rho_s (sigma_3 = 1/eps_i
        # on the right-hand side only) with c_s = (Z_s/Z_i)/P, and here Q phi = sum_s q_s rho_s, q_s = (Z_s/Z_i)/eps_i
        self._Q = pol * self._qn._diffusion_op
        self._S = derham.grad.T @ self.mass_ops.M1perp @ derham.grad

        # equilibrium analog of the marker matrices: N = sum_s m_s n_0s / (eps_s^2 n_0), n_0s/n_0 = 1/|Z_s/Z_i| (electrons)
        self._n_coef = sum(
            m / eps**2 / (abs(zr) if k > 0 else 1.0)
            for k, (m, eps, zr) in enumerate(zip(self._mass_s, self._eps_s, z_ratio))
        )
        mid = self._qn._stiffness_mid()
        self._qn_mid = getattr(self.mass_ops, mid) if isinstance(mid, str) else mid
        self._pol = pol
        self._pc_dt = None
        self._pc_phi = None
        self._pc_b = None

        self._delta_b = MagneticPerturbationProjection(derham, self.mass_ops, opts.mass_solver_params)

        # total magnetic field B0 + b (2-form, tensor product) in B*
        tp = self.projected_equil.tp
        self._b2_eq = tp.b2
        self._b2 = self._b2_eq.space.zeros()
        self._E2T = derham.extraction_ops["2"].transpose()
        self._E0T = derham.extraction_ops["0"].transpose()

        # tensor-product coefficients of the trial vectors (kernels)
        self._x_phi_tp = derham.V0.zeros()
        self._x_b_tp = derham.V0.zeros()

        # accumulators (two V0 vectors) and two-stage pushers, per species
        args_b_star = (
            self._b2[0]._data,
            self._b2[1]._data,
            self._b2[2]._data,
            tp.curl_unit_b2[0]._data,
            tp.curl_unit_b2[1]._data,
            tp.curl_unit_b2[2]._data,
            tp.absB0._data,
            tp.curl_unit_b_dot_b0._data,
        )
        self._accums = []
        self._pushers = []
        self._columns = []
        for var, eps in zip(species, self._eps_s):
            particles = var.particles
            assert particles.n_cols_aux >= 6, f"{self.__class__.__name__} needs 6 free (auxiliary) marker columns."
            column = particles.args_markers.first_free_idx
            self._columns.append(column)
            self._accums.append(
                AccumulatorVector(
                    particles, "H1", dk_parallel_implicit, self.mass_ops, self.domain.args_domain, n_vectors=2
                )
            )
            args_kernel = (
                (derham.args_derham, eps, column)
                + args_b_star
                + (
                    tp.gradB1[0]._data,
                    tp.gradB1[1]._data,
                    tp.gradB1[2]._data,
                    self._x_phi_tp._data,
                    self._x_b_tp._data,
                )
            )
            self._pushers.append(
                Pusher(
                    particles,
                    push_gc_parallel_implicit,
                    args_kernel,
                    self.domain.args_domain,
                    alpha_in_kernel=0.5,
                    n_stages=2,
                    mpi_sort="last",
                    pushes_eta=True,
                )
            )
        self._args_b_star = args_b_star

        # FE vectors
        v0 = self.variables.phi.spline.vector.space
        self._phi_bar = v0.zeros()
        self._b = v0.zeros()
        self._rhs = (v0.zeros(), v0.zeros())
        self._r = (v0.zeros(), v0.zeros())
        self._p = (v0.zeros(), v0.zeros())
        self._ap = (v0.zeros(), v0.zeros())
        self._z = (v0.zeros(), v0.zeros())
        self._zp = (v0.zeros(), v0.zeros())
        self._tmp = v0.zeros()
        self._phi_new = v0.zeros()
        self._a_new = v0.zeros()
        self._info = opts.solver_params.info
        self._last_info = {}

    def _update_b_star(self):
        """Total magnetic field B0 + b (2-form, tensor product) for B*."""
        b2 = self._E2T.dot(self.variables.b_field.spline.vector, out=self._b2)
        b2 += self._b2_eq
        b2.update_ghost_regions()

    def _accumulate(self, mode: int, half_dt: float, x_phi=None, x_b=None):
        """Sum over the species of the marker part (mode 0: right-hand side; mode 1: H^T D H x), into self._tmp
        buffers of the accumulators; returns the two summed FE vectors in self._z."""
        if mode == 1:
            self._E0T.dot(x_phi, out=self._x_phi_tp)
            self._E0T.dot(x_b, out=self._x_b_tp)
            self._x_phi_tp.update_ghost_regions()
            self._x_b_tp.update_ghost_regions()
        out_phi, out_b = self._z
        out_phi *= 0.0
        out_b *= 0.0
        for accum, eps, mass, column in zip(self._accums, self._eps_s, self._mass_s, self._columns):
            accum(mode, self._x_phi_tp._data, self._x_b_tp._data, half_dt, eps, mass, column, *self._args_b_star)
            vec_phi, vec_b = accum.vectors
            out_phi += vec_phi
            out_b += vec_b
        return out_phi, out_b

    def _apply(self, x, out, half_dt):
        """out = A x with the block operator of the implicit step (collective)."""
        acc_phi, acc_b = self._accumulate(1, half_dt, x[0], x[1])
        out_phi, out_b = out
        self._Q.dot(x[0], out=out_phi)
        out_phi += acc_phi
        self._S.dot(x[1], out=out_b)
        out_b *= 1.0 / self._beta
        out_b += acc_b
        return out

    def _build_precond(self, dt):
        """Block-diagonal preconditioner for the time step dt (rebuilt only if dt changes)."""
        if not self.options.precond or dt == self._pc_dt:
            return
        mid = self._pol * self._qn_mid + (0.5 * dt) ** 2 * self._n_coef * self.mass_ops.M1para_MHDeq
        # the constants are in the kernel of the phi block (sigma only regularizes the preconditioner)
        self._pc_phi = preconditioner.StiffnessPreconditioner(self.mass_ops, "grad", sigma=1e-4, mid=mid)
        self._pc_b = preconditioner.StiffnessPreconditioner(
            self.mass_ops, "grad", sigma=self._beta * self._n_coef, mid="M1perp", stab="M0ad"
        )
        self._pc_dt = dt

    def _apply_precond(self, r, out):
        if self._pc_phi is None:
            r[0].copy(out=out[0])
            r[1].copy(out=out[1])
            return out
        self._pc_phi.solve(r[0], out=out[0])
        self._pc_b.solve(r[1], out=out[1])
        out_b = out[1]
        out_b *= self._beta
        return out

    @staticmethod
    def _inner(x, y):
        return x[0].inner(y[0]) + x[1].inner(y[1])

    def _pcg(self, half_dt, warm: bool = False, tol: float = None):
        """Matrix-free pcg for (phi_bar, b) from the right-hand side self._rhs; initial guess (phi^n, 0), or the last
        solution for ``warm=True``."""
        sp = self.options.solver_params
        x = (self._phi_bar, self._b)
        if not warm:
            self.variables.phi.spline.vector.copy(out=self._phi_bar)
            self._b *= 0.0
        r, p, ap, z = self._r, self._p, self._ap, self._zp
        self._apply(x, ap, half_dt)
        for k in range(2):
            rk = self._rhs[k].copy(out=r[k])
            rk -= ap[k]
        self._apply_precond(r, z)
        for k in range(2):
            z[k].copy(out=p[k])
        rz = self._inner(r, z)
        rr = self._inner(r, r)
        norm_rhs = xp.sqrt(self._inner(self._rhs, self._rhs))
        tol2 = ((sp.tol if tol is None else tol) * max(norm_rhs, 1e-300)) ** 2
        niter = 0
        success = rr <= tol2
        while not success and niter < sp.maxiter:
            self._apply(p, ap, half_dt)
            alpha = rz / self._inner(p, ap)
            for k in range(2):
                x[k].mul_iadd(alpha, p[k])
                r[k].mul_iadd(-alpha, ap[k])
            rr = self._inner(r, r)
            niter += 1
            if rr <= tol2:
                success = True
                break
            self._apply_precond(r, z)
            rz_new = self._inner(r, z)
            beta = rz_new / rz
            rz = rz_new
            for k in range(2):
                pk = p[k]
                pk *= beta
                pk += z[k]
        for v in x:
            v.update_ghost_regions()
        return {"success": success, "niter": niter, "res_norm": float(xp.sqrt(rr) / max(norm_rhs, 1e-300))}

    @property
    def poisson(self) -> GyrokineticPoissonSolve:
        """The quasi-neutrality solve (at the start of each step)."""
        return self._qn

    def perp_quadratic_form(self, a) -> float:
        r""":math:`\mathbf a^\top \mathbb S \mathbf a = \int |\nabla_\perp A_h|^2 \textrm d \mathbf x` (collective)."""
        return a.inner(self._S.dot(a, out=self._tmp))

    def update_b_field(self):
        """Magnetic perturbation from ``a_par`` (collective)."""
        self._delta_b.dot(self.variables.a_par.spline.vector, out=self.variables.b_field.spline.vector)
        self.variables.b_field.spline.vector.update_ghost_regions()

    @property
    def last_info(self) -> dict:
        """Solver info of the last step (``success``, ``niter``, ``res_norm``)."""
        return self._last_info

    def energy_fields(self) -> tuple[float, float]:
        r""":math:`\frac12 \boldsymbol \phi^\top \mathbb Q \boldsymbol \phi` and :math:`\frac{1}{2\beta} \mathbf a^\top
        \mathbb S \mathbf a` (collective)."""
        phi = self.variables.phi.spline.vector
        a = self.variables.a_par.spline.vector
        en_phi = 0.5 * phi.inner(self._Q.dot(phi, out=self._tmp))
        en_a = 0.5 * a.inner(self._S.dot(a, out=self._tmp)) / self._beta
        return en_phi, en_a

    @profile
    def __call__(self, dt):
        half_dt = 0.5 * dt
        # quasi-neutrality at the current positions (the markers moved in the other propagators)
        self._qn(1.0)
        phi = self.variables.phi.spline.vector
        a = self.variables.a_par.spline.vector
        self._update_b_star()

        # predictor eta* = eta^n + dt v^n c(eta^n), then sort for the mid-point (alpha = 1/2)
        for pusher in self._pushers:
            pusher.start_push()
            pusher.push_stage(dt, 0)
            pusher._sort_for_alpha(0.5)

        self._build_precond(dt)
        niter = 0
        for k in range(self.options.n_picard):
            if k > 0:
                # new predictor eta^n + dt v_bar c (positions after the last update), sorted for the new mid-point
                for pusher in self._pushers:
                    pusher._sort_for_alpha(0.5)

            # right-hand side (stores c and the mid-point in the marker columns)
            acc_phi, acc_b = self._accumulate(0, half_dt)
            rhs_phi, rhs_b = self._rhs
            self._Q.dot(phi, out=rhs_phi)
            rhs_phi += acc_phi
            self._S.dot(a, out=rhs_b)
            rhs_b *= -1.0 / self._beta
            rhs_b += acc_b

            # implicit step for (phi_bar, b = a_bar - a^n)
            last = k == self.options.n_picard - 1
            info = self._pcg(
                half_dt, warm=k > 0, tol=None if last else max(self.options.picard_tol, self.options.solver_params.tol)
            )
            niter += info["niter"]

            # markers: v^{n+1}, eta^{n+1} (with phi_bar and b in the tensor-product buffers)
            self._E0T.dot(self._phi_bar, out=self._x_phi_tp)
            self._E0T.dot(self._b, out=self._x_b_tp)
            self._x_phi_tp.update_ghost_regions()
            self._x_b_tp.update_ghost_regions()
            for pusher in self._pushers:
                pusher.push_stage(dt, 1)
        info["niter"] = niter
        self._last_info = info
        if not info["success"] and self.rank == 0:
            logger.warning(
                f"{self.__class__.__name__}: pcg not converged ({info}); the energy is not conserved in this step."
            )
        for pusher in self._pushers:
            pusher.finish_push()
            if pusher.particles.control_variate:
                pusher.particles.update_weights()

        # fields: phi^{n+1} = 2 phi_bar - phi^n (or quasi-neutrality at the new positions), a^{n+1} = a^n + 2 b
        a_new = a.copy(out=self._a_new)
        a_new.mul_iadd(2.0, self._b)
        if self.options.resolve_potential:
            phi_new = None
        else:
            phi_new = self._phi_bar.copy(out=self._phi_new)
            phi_new *= 2.0
            phi_new -= phi
        if phi_new is None:
            self.update_feec_variables(a_par=a_new)
            self._qn(1.0)
        else:
            self.update_feec_variables(phi=phi_new, a_par=a_new)
        self.update_b_field()

        if self._info and self.rank == 0:
            logger.info(f"{self.__class__.__name__}: {info}")
