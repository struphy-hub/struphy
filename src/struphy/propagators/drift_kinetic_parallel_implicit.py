"Implicit, energy-conserving parallel coupling of drift-kinetic species with the potentials phi (and A_par)."

import logging
from dataclasses import dataclass
from typing import Literal

import cunumpy as xp
from feectools.linalg.basic import MatrixFreeLinearOperator
from feectools.linalg.block import BlockVector, BlockVectorSpace
from feectools.linalg.solvers import inverse
from line_profiler import profile

from struphy.feec import preconditioner
from struphy.feec.utilities import LocalProjectionMatrix
from struphy.io.options import LiteralOptions, OptionsBase
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable, PICVariable
from struphy.pic.accumulation.filter import AccumFilter, FilterParameters, as_filter_params, resolve_filter_params
from struphy.pic.accumulation.kernels.dk_parallel_implicit import dk_parallel_implicit
from struphy.pic.accumulation.particles_to_grid import AccumulatorVector, ParticlesToGrid
from struphy.pic.pushing.kernels.push_gc_parallel_implicit import push_gc_parallel_implicit
from struphy.pic.pushing.pusher import Pusher
from struphy.propagators.base import Propagator
from struphy.propagators.gyrokinetic_poisson_solve import GyrokineticPoissonSolve
from struphy.propagators.implicit_diffusion import ImplicitDiffusion
from struphy.propagators.utils import MagneticPerturbationProjection
from struphy.utils.utils import check_option

logger = logging.getLogger("struphy")


class DriftKineticParallelImplicit(Propagator):
    r"""Parallel motion of guiding-center species (ions and electrons, or ions with adiabatic electrons) coupled
    implicitly to the potentials :math:`\phi` (quasi-neutrality) and, in the electromagnetic version,
    :math:`A_\parallel` (parallel Ampère law), energy conserving.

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

    *Electrostatic version* (no variable ``a_par``, models :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies`
    and :class:`~struphy.models.DriftKineticElectrostaticAdiabatic` with ``time_stepping="split"``): no
    :math:`A_\parallel` (:math:`\partial_t A_\parallel = 0`, :math:`\delta \mathbf B = 0`), no Ampère law, and
    :math:`W` without the magnetic term. The electrons are optional: with ``adiabatic_electrons=True`` (constructor
    argument, fixed by the model) only the ions are kinetic and the quasi-neutrality equation has the adiabatic term
    :math:`\frac{1}{Z \varepsilon_i^2} \frac{n_0}{T_0} \phi` (no flux-surface average) on its left-hand side, which
    adds :math:`\frac{1}{2 Z \varepsilon_i^2} \int \frac{n_0}{T_0} \phi^2` to :math:`W`.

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

    Electrostatic version: without the last equation and :math:`\dot A_h`; with adiabatic electrons
    :math:`\mathbb Q = P \left( \frac{1}{Z \varepsilon_i^2} \mathbb M^0_{\textnormal{ad},T} + \mathbb G^\top
    \mathbb M^1_{\perp,\alpha} \mathbb G \right)` (:math:`P = 1`, the operator of
    :class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve` with ``which_geometry=None``).

    **Time discretization.** The quasi-neutrality equation is solved for :math:`\boldsymbol \phi^n` at the current
    positions (:class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve`, options
    ``alpha_par``, ``poisson_precond``, ``poisson_solver_params``). Then the implicit mid-point rule, with ``n_picard`` Picard iterations on the marker positions: the
    predictor :math:`\boldsymbol \eta^*_p = \boldsymbol \eta^n_p + \Delta t\, v^n_{\parallel,p} \mathbf c_p`, the
    mid-point :math:`\bar{\boldsymbol \eta}_p = (\boldsymbol \eta^n_p + \boldsymbol \eta^*_p)/2`, and with
    :math:`g_{p,i} = \mathbf c_p \cdot \hat\nabla \Lambda^0_i(\bar{\boldsymbol \eta}_p)`,
    :math:`L_{p,i} = \Lambda^0_i(\bar{\boldsymbol \eta}_p)`, :math:`H_p = (\frac{\Delta t}{2} \mathbf g_p^\top,
    \mathbf L_p^\top)` and :math:`D_p = \frac{m_s}{\varepsilon_s^2} w_{p0}`, the symmetric positive (semi-)definite
    system for the mid-point potential :math:`\bar{\boldsymbol \phi}` and :math:`\mathbf b = \bar{\mathbf a} -
    \mathbf a^n`

    .. math::

        \left[ \begin{pmatrix} \mathbb Q & 0 \\ 0 & \mathbb S/\beta \end{pmatrix} + \sum_p D_p H_p^\top H_p \right]
        \begin{pmatrix} \bar{\boldsymbol \phi} \\ \mathbf b \end{pmatrix}
        = \begin{pmatrix} \mathbb Q \boldsymbol \phi^n \\ -\mathbb S \mathbf a^n/\beta \end{pmatrix}
        + \sum_p \frac{m_s}{\varepsilon_s} w_p v^n_{\parallel,p} H_p^\top\,,

    solved matrix-free with the flexible cg of feectools
    (:class:`~feectools.linalg.solvers.FlexibleConjugateGradient`, restarts from the true residual; inner solves of
    the preconditioner by :class:`~feectools.linalg.solvers.PConjugateGradient`; one accumulation per iteration, kernel
    :func:`~struphy.pic.accumulation.kernels.dk_parallel_implicit.dk_parallel_implicit_kernels.dk_parallel_implicit`),
    preconditioned by the block factorization of its analog with the equilibrium density (option ``precond``),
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
    weights :math:`w_{p0}` in the kinetic energy, :math:`\mu = 0` and without control variate) is conserved exactly
    for any positions in :math:`H_p`, also without iterating on them; the quasi-neutrality
    :math:`\mathbb Q \boldsymbol \phi^{n+1} =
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

    With the control variate, the right-hand side uses the weights :math:`\delta w_p` of :math:`f - f_0` and the
    matrix the initial full-f weights :math:`w_{p0}` (the energy is then conserved up to the noise of the background
    current). Supported: no pole, no polar splines; periodic marker boundary conditions, and in the electrostatic
    version also non-periodic ones (e.g. markers removed at walls in :math:`\eta_1`) along logical directions in which
    :math:`\mathbf c` has no component (:math:`\mathbf b_0` and :math:`\nabla \times \mathbf b_0` orthogonal to
    :math:`\nabla \eta_k`): the parallel motion does not reach those boundaries. (In the electromagnetic version
    :math:`\delta \mathbf B` moves the markers across any direction, so its boundary conditions must be periodic.)

    *Electrostatic version:* :math:`H_p = \frac{\Delta t}{2} \mathbf g_p^\top` and the implicit step is the single
    system

    .. math::

        \Big[ \mathbb Q + \Big(\frac{\Delta t}{2}\Big)^2 \sum_p D_p \mathbf g_p \mathbf g_p^\top \Big]
        \bar{\boldsymbol \phi} = \mathbb Q \boldsymbol \phi^n + \frac{\Delta t}{2} \sum_p
        \frac{m_s}{\varepsilon_s} w_p v^n_{\parallel,p} \mathbf g_p\,,

    solved by the same flexible cg, preconditioned (``precond="schur"`` or ``"block"``) by the
    :class:`~struphy.feec.preconditioner.StiffnessPreconditioner` of its FEEC analog :math:`\mathbb Q + c N
    \mathbb G^\top \mathbb M^1_{n_0 \mathbf b_0 \mathbf b_0} \mathbb G` (one block, no Schur complement needed;
    Dirichlet conditions allowed); then the marker and :math:`\boldsymbol \phi` updates above. The energy is
    conserved in the same way.

    Parameters
    ----------
    rho : list of ParticlesToGrid
        Charge deposits of the ions and the electrons (only the ions with ``adiabatic_electrons=True``).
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
    j_par : list of ParticlesToGrid, optional
        Parallel current deposits :math:`\sum_p w_p v_{\parallel,p} \Lambda^0(\boldsymbol \eta_p)` of the ions and
        the electrons, for the initial solve of the parallel Ampère law (:meth:`solve_ampere`).
    j_coeffs : list of float, optional
        Coefficients :math:`Z_s/Z_i` of the current deposits.
    adiabatic_electrons : bool
        Electrostatic version with adiabatic electrons (ions only, adiabatic term in the quasi-neutrality operator).
        Default ``False``: the charge of all species is in ``rho``.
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
        j_par: list = None,
        j_coeffs: list = None,
        adiabatic_electrons: bool = False,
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
        self.sigma = sigma
        self.adiabatic_electrons = adiabatic_electrons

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
        precond : {"schur", "block", None}, default="schur"
            Preconditioner of the (flexible) cg. Both replace the marker matrices by their analogs with the equilibrium
            density, :math:`\sum_p D_p H_p^\top H_p \approx N \begin{pmatrix} (\Delta t/2)^2 \mathbb G^\top
            \mathbb M^1_{\parallel} \mathbb G & (\Delta t/2) \mathbb M_\parallel^\top \\ (\Delta t/2)
            \mathbb M_\parallel & \mathbb M^0_{n_0} \end{pmatrix}`, :math:`N = \sum_s m_s n_{0,s} /
            (\varepsilon_s^2 n_0)`, :math:`\mathbb M_\parallel = \mathbb M^{01}_{\mathbf b_0} \mathbb G` (weak
            :math:`\mathbf b_0 \cdot \nabla`), all with the weight :math:`n_0`. ``"schur"``: block factorization of
            this FEEC analog :math:`\tilde{\mathbb A}`. Its blocks :math:`N \mathbb A_b^{-1} = (\mathbb M^0_{n_0} +
            \epsilon \mathbb S)^{-1}`, :math:`\epsilon = 1/(\beta N)`, are applied by inner pcg (tolerance 1e-12,
            preconditioned by the :class:`~struphy.feec.preconditioner.StiffnessPreconditioner` of
            :math:`\mathbb A_b`), and the Schur complement, written without the cancellation of the :math:`O(N)` terms
            (:math:`N` is huge for real electrons),

            .. math::

                \mathbb Q + c N \left[ \mathbb G^\top \mathbb M^1_{n_0 \mathbf b_0 \mathbf b_0} \mathbb G
                - \mathbb M_\parallel^\top (\mathbb M^0_{n_0})^{-1} \mathbb M_\parallel \right] + \frac{c}{\beta}
                \mathbb M_\parallel^\top (\mathbb M^0_{n_0})^{-1} \mathbb S (\mathbb M^0_{n_0} + \epsilon
                \mathbb S)^{-1} \mathbb M_\parallel\,,\qquad c = (\Delta t/2)^2\,,

            by an inner pcg (tolerance ``precond_inner_tol``, preconditioned by the stiffness preconditioner of
            :math:`\mathbb Q`, without the constants). It captures the coupling of :math:`\bar{\boldsymbol \phi}` and
            :math:`\mathbf b` by the electrons (few outer iterations for any :math:`\beta`, mass ratio and time step);
            needs no Dirichlet conditions for the 0-forms. ``"block"``: the stiffness preconditioners of the diagonal
            blocks :math:`\mathbb Q + c N \mathbb G^\top \mathbb M^1_{n_0 \mathbf b_0 \mathbf b_0} \mathbb G` and
            :math:`\mathbb A_b = \mathbb S/\beta + N \mathbb M^0_{n_0}` only.
        precond_inner_tol : float, default=1e-2
            Relative tolerance of the inner pcg of ``precond="schur"``.
        precond_inner_maxiter : int, default=100
            Maximum number of iterations of the inner pcg of ``precond="schur"``.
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
        filter_params : FilterParameters, default=None
            Filter of the fields (e.g. ``use_filter="fourier_mask"`` with
            :func:`~struphy.pic.accumulation.filter.field_aligned_mask`): applied as a symmetric projector P to the
            charge and current deposits of the quasi-neutrality and Ampère solves and to the marker part of the
            implicit step (right-hand side and P H^T D H P), so that phi and a_par stay in the range of P. ``None``
            (default) or ``use_filter=None``: no filter.
        """

        alpha_par: float = 0.0
        solver_params: SolverParameters = None
        n_picard: int = 2
        picard_tol: float = 1e-6
        precond: Literal["schur", "block", None] = "schur"
        precond_inner_tol: float = 1e-2
        precond_inner_maxiter: int = 100
        resolve_potential: bool = False
        poisson_precond: LiteralOptions.OptsDiffusionPrecond = "MassMatrixPreconditioner"
        poisson_solver_params: SolverParameters = None
        mass_solver_params: SolverParameters = None
        filter_params: FilterParameters = None

        def __post_init__(self):
            assert self.alpha_par >= 0.0, f"alpha_par must be >= 0, got {self.alpha_par}."
            assert isinstance(self.resolve_potential, bool)
            self.filter_params = as_filter_params(self.filter_params)
            assert self.precond in ("schur", "block", None), (
                f"precond must be 'schur', 'block' or None, got {self.precond}."
            )
            assert self.precond_inner_tol > 0.0 and self.precond_inner_maxiter >= 1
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
        # electromagnetic (with a_par) or electrostatic; kinetic electrons or adiabatic ones (ions only)
        self._em = self.variables.a_par is not None
        if self.adiabatic_electrons:
            assert self.variables.electrons is None, "adiabatic_electrons=True: no kinetic electrons."
            assert not self._em, "adiabatic_electrons=True needs the electrostatic version (no a_par)."
        else:
            assert self.variables.electrons is not None, "Kinetic electrons needed (or adiabatic_electrons=True)."
        species = tuple(var for var in (self.variables.ions, self.variables.electrons) if var is not None)
        self._check_marker_bcs(species)
        assert self.rho_coeffs is not None and len(self.rho_coeffs) == len(species), (
            f"rho_coeffs needed for each of the {len(species)} kinetic species."
        )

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
            adiabatic_electrons=self.adiabatic_electrons,
        )
        # optional field filter (one projector for both potentials, all deposits and the implicit step)
        fp = resolve_filter_params(opts.filter_params, self.domain, self.mass_ops.eq_mhd, derham)
        self._filter = AccumFilter(fp, derham, "H1") if fp is not None else None
        species_filters = None if self._filter is None else {var: fp for var in species}
        self._qn.options = GyrokineticPoissonSolve.Options(
            which_geometry=None,
            alpha_par=opts.alpha_par,
            precond=opts.poisson_precond,
            solver_params=opts.poisson_solver_params,
            filter_params=species_filters,
        )
        self._qn.variables.phi = self.variables.phi
        self._qn.allocate()

        # parallel Ampere law S a = sigma sum_s (Z_s/Z_i) j_s, for an initial a_par consistent with the initial currents
        # (solve_ampere). S is singular on the constants: the net (noise) current is removed from the right-hand side
        # (enforce_compatibility), else the constant of a_par would be the net current over the 1e-14 stabilization;
        # sigma_2 = 0: the solution does not depend on the a_par before the solve
        self._ampere = None
        if self._em and self.j_par is not None:
            assert self.j_coeffs is not None and len(self.j_coeffs) == len(self.j_par), "j_coeffs needed for j_par."
            self._ampere = ImplicitDiffusion(rho=self.j_par, rho_coeffs=self.j_coeffs, neutralizing_background=False)
            self._ampere.options = ImplicitDiffusion.Options(
                sigma_1=0.0,
                sigma_2=0.0,
                sigma_3=self.sigma,
                divide_by_dt=False,
                diffusion_mat="M1perp",
                enforce_compatibility=True,
                precond=opts.poisson_precond,
                solver_params=opts.poisson_solver_params,
                filter_params=None if self._filter is None else {src.pic_variable: fp for src in self.j_par},
            )
            self._ampere.variables.phi = self.variables.a_par
            self._ampere.allocate()
            # b0 along a logical axis with several elements: every a_par constant across b0 (k_perp = 0) is in the
            # kernel of S, not only the constants, and the static Ampere law fixes no a_par for such currents
            self._b0_grid_axis = self._grid_aligned_axis()
        # Q = P grad^T M grad: the quasi-neutrality solve is grad^T M grad phi = sigma_3 sum_s c_s rho_s (sigma_3 = 1/eps_i
        # on the right-hand side only) with c_s = (Z_s/Z_i)/P, and here Q phi = sum_s q_s rho_s, q_s = (Z_s/Z_i)/eps_i
        # (with adiabatic electrons Q also has the adiabatic term sigma_1 stab_mat, sigma_1 = 1/(Z eps_i^2))
        self._Q = pol * self._qn._diffusion_op
        if self.adiabatic_electrons:
            self._Q = self._Q + (pol * self._qn._sigma_1) * self._qn._stab_mat
        self._S = derham.grad.T @ self.mass_ops.M1perp @ derham.grad if self._em else None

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
        self._pc_m0n = None
        self._pc_q = None
        if self._em and opts.precond == "schur":
            # the constant mode is removed in the inner solves: it must be the kernel of Q (no Dirichlet conditions)
            assert all(bc == (False, False) for bc in derham.dirichlet_bc), (
                f'{self.__class__.__name__}: precond="schur" needs 0-forms without Dirichlet conditions.'
            )
        # the FEEC analog of the marker matrices, all with the weight n0 (consistent weights make the analog positive
        # definite: M_par^T (M0_n0)^-1 M_par <= G^T M1_n0bb G): weak b0 . grad (V0 -> V0) and the parallel stiffness
        eq = self.mass_ops.eq_mhd
        m01b = self.mass_ops.create_weighted_mass(
            "Hcurl",
            "H1",
            weights=[
                [
                    lambda *e: eq.n0(*e) * eq.unit_b2_1(*e),
                    lambda *e: eq.n0(*e) * eq.unit_b2_2(*e),
                    lambda *e: eq.n0(*e) * eq.unit_b2_3(*e),
                ]
            ],
            name="M01n0b0",
            assemble=True,
        )
        bb = LocalProjectionMatrix(eq.unit_bv_1, eq.unit_bv_2, eq.unit_bv_3)
        self._m1_nbb = self.mass_ops.create_weighted_mass(
            "Hcurl", "Hcurl", weights=(bb, lambda *e: eq.n0(*e), "sqrt_g"), name="M1n0bb", assemble=True
        )
        self._m_par = m01b @ derham.grad
        self._m_par_t = derham.grad.T @ m01b.T
        self._par2 = derham.grad.T @ self._m1_nbb @ derham.grad

        self._delta_b = (
            MagneticPerturbationProjection(derham, self.mass_ops, opts.mass_solver_params) if self._em else None
        )

        # total magnetic field B0 + b (2-form, tensor product) in B* (electrostatic: B0, set once)
        tp = self.projected_equil.tp
        self._b2_eq = tp.b2
        self._b2 = self._b2_eq.space.zeros()
        self._b2_eq.copy(out=self._b2)
        self._b2.update_ghost_regions()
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
                (derham.args_derham, float(eps), column)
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

        # FE vectors: the unknowns (phi_bar, b) and the right-hand side as block vectors of V0 x V0 (electrostatic:
        # phi_bar and the right-hand side in V0, b stays zero)
        v0 = self.variables.phi.spline.vector.space
        self._v0 = v0
        v2 = BlockVectorSpace(v0, v0)
        self._phi_bar = v0.zeros()
        self._b = v0.zeros()
        if self._em:
            self._x = BlockVector(v2, blocks=(self._phi_bar, self._b))
            self._rhs = v2.zeros()
        else:
            self._x = self._phi_bar
            self._rhs = v0.zeros()
        self._z = (v0.zeros(), v0.zeros())
        # filtered copies of the arguments of the marker part (filter only)
        self._xf = (v0.zeros(), v0.zeros())
        # buffers of the Schur preconditioner
        self._y_b = v0.zeros()
        self._r_phi = v0.zeros()
        self._t0 = v0.zeros()
        self._t1 = v0.zeros()
        self._t2 = v0.zeros()
        # the constants (kernel of Q, of the Schur complement for b0 . grad = 0 and of the phi block)
        self._ones = v0.zeros()
        self._ones._data[...] = 1.0
        self._ones.update_ghost_regions()
        self._n_ones = self._ones.inner(self._ones)
        self._ab_its = 0
        self._inner_its = []
        self._inner_not_converged = 0

        # the implicit step: flexible cg of feectools (restarts from the true residual) on the matrix-free block
        # operator, with the (variable, for "schur") preconditioner; tol and maxiter are set at each solve
        self._half_dt = None
        if self._em:
            a_op = MatrixFreeLinearOperator(v2, v2, dot=lambda x, *, out=None: self._apply_block(x, out))
            # the preconditioner is the identity for precond=None (_apply_precond), so the option may change later
            pc_op = MatrixFreeLinearOperator(v2, v2, dot=lambda r, *, out=None: self._apply_precond_block(r, out))
        else:
            a_op = MatrixFreeLinearOperator(v0, v0, dot=lambda x, *, out=None: self._apply_es(x, out))
            pc_op = MatrixFreeLinearOperator(v0, v0, dot=lambda r, *, out=None: self._apply_precond_es(r, out))
        # warn=False: a non-converged solve is reported below (with the consequence for the energy)
        self._fcg = inverse(a_op, "fcg", pc=pc_op, x0=self._x, truncation=1, warn=False)
        self._tmp = v0.zeros()
        self._phi_new = v0.zeros()
        self._a_new = v0.zeros()
        self._last_info = {}

    def _check_marker_bcs(self, species):
        """Marker boundary conditions: periodic, or (electrostatic version only) any along a logical direction k in
        which the parallel motion has no component (b0 and curl b0 orthogonal to grad eta_k on a coarse grid of logical
        points), since the boundary conditions act on the predicted positions of the mid-point rule. With a_par, the
        magnetic perturbation moves the markers in every direction: periodic only. Evaluates the equilibrium (no
        collective)."""
        if self._em:
            for var in species:
                assert all(b == "periodic" for b in var.particles.bc), (
                    f"{self.__class__.__name__} with a_par needs periodic marker boundary conditions, got "
                    f"{var.particles.bc}."
                )
            return
        eq = self.mass_ops.eq_mhd
        pts = xp.linspace(0.05, 0.95, 5)
        b_vec = xp.asarray(eq.unit_bv(pts, pts, pts)).reshape(3, -1)
        scale = float(xp.max(xp.abs(b_vec))) + 1e-300
        curl_b = xp.asarray(eq.curl_unit_b2(pts, pts, pts)).reshape(3, -1)
        for var in species:
            for k, bc in enumerate(var.particles.bc):
                if bc == "periodic":
                    continue
                along = max(float(xp.max(xp.abs(b_vec[k]))), float(xp.max(xp.abs(curl_b[k]))))
                assert along <= 1e-10 * scale, (
                    f"{self.__class__.__name__}: marker boundary condition {bc!r} in eta_{k + 1} needs the parallel "
                    f"motion orthogonal to grad eta_{k + 1} (got a component {along:.3e}); use periodic ones."
                )

    def _update_b_star(self):
        """Total magnetic field B0 + b (2-form, tensor product) for B* (electrostatic: B0, set in allocate)."""
        if not self._em:
            return
        b2 = self._E2T.dot(self.variables.b_field.spline.vector, out=self._b2)
        b2 += self._b2_eq
        b2.update_ghost_regions()

    def _accumulate(self, mode: int, half_dt: float, x_phi=None, x_b=None):
        """Sum over the species of the marker part (mode 0: right-hand side; mode 1: H^T D H x), into self._tmp
        buffers of the accumulators; returns the two summed FE vectors in self._z. With the filter P: the marker part
        P H^T D H P x (mode 1) and P times the right-hand side (mode 0)."""
        if mode == 1 and self._filter is not None:
            x_phi = self._filter(x_phi.copy(out=self._xf[0]))
            if self._em:
                # (electrostatic: x_b is zero)
                x_b = self._filter(x_b.copy(out=self._xf[1]))
        if mode == 1:
            self._E0T.dot(x_phi, out=self._x_phi_tp)
            self._E0T.dot(x_b, out=self._x_b_tp)
            self._x_phi_tp.update_ghost_regions()
            self._x_b_tp.update_ghost_regions()
        out_phi, out_b = self._z
        out_phi *= 0.0
        out_b *= 0.0
        for accum, eps, mass, column in zip(self._accums, self._eps_s, self._mass_s, self._columns):
            accum(
                mode,
                self._x_phi_tp._data,
                self._x_b_tp._data,
                float(half_dt),
                float(eps),
                float(mass),
                column,
                *self._args_b_star,
            )
            vec_phi, vec_b = accum.vectors
            out_phi += vec_phi
            out_b += vec_b
        if self._filter is not None:
            self._filter(out_phi)
            if self._em:
                self._filter(out_b)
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

    def _apply_es(self, x, out):
        """out = A x with the operator of the electrostatic implicit step, Q + P H^T D H P (collective)."""
        acc_phi, _ = self._accumulate(1, self._half_dt, x, self._b)
        self._Q.dot(x, out=out)
        out += acc_phi
        return out

    def _apply_precond_es(self, r, out):
        """Electrostatic preconditioner: the stiffness preconditioner of Q + c N G^T M1_n0bb G (collective)."""
        if self.options.precond is None:
            return r.copy(out=out)
        self._pc_phi.solve(r, out=out)
        return out

    def _build_precond(self, dt):
        """Preconditioner for the time step dt (rebuilt only if dt changes)."""
        if self.options.precond is None or dt == self._pc_dt:
            return
        if not self._em:
            # the FEEC analog of the electrostatic operator, P (sigma_1 stab + G^T mid G) + c N G^T M1_n0bb G; without
            # adiabatic term sigma only regularizes the preconditioner (constants in the kernel, or Dirichlet walls)
            c = (0.5 * dt) ** 2 * self._n_coef
            mid = self._pol * self._qn_mid + c * self._m1_nbb
            if self.adiabatic_electrons:
                sigma, stab = self._pol * self._qn._sigma_1, self._qn.options.stab_mat
            else:
                sigma, stab = 1e-4, None
            self._pc_phi = preconditioner.StiffnessPreconditioner(
                self.mass_ops, "grad", sigma=sigma, mid=mid, stab=stab
            )
            self._pc_dt = dt
            return
        self._pc_b = preconditioner.StiffnessPreconditioner(
            self.mass_ops, "grad", sigma=self._beta * self._n_coef, mid="M1perp", stab="M0ad"
        )
        if self.options.precond == "block":
            c = (0.5 * dt) ** 2 * self._n_coef
            mid = self._pol * self._qn_mid + c * self._m1_nbb
            # the constants are in the kernel of the phi block (sigma only regularizes the preconditioner)
            self._pc_phi = preconditioner.StiffnessPreconditioner(self.mass_ops, "grad", sigma=1e-4, mid=mid)
        elif self._pc_q is None:
            # N A_b = M0_n0 + eps S, eps = 1/(beta N): the Schur complement in a form without the cancellation of the
            # O(N) terms (N ~ m_e/eps_e^2 is huge for real electrons); independent of dt
            self._eps_reg = 1.0 / (self._beta * self._n_coef)
            self._m0n = self.mass_ops.M0ad
            self._m0n_eps = self._m0n + self._eps_reg * self._S
            self._pc_m0n = preconditioner.MassMatrixPreconditioner(self._m0n)
            # the inner pcg is preconditioned by the stiffness preconditioner of Q (the Schur complement removes most
            # of the parallel term for electromagnetic problems)
            self._pc_q = preconditioner.StiffnessPreconditioner(
                self.mass_ops, "grad", sigma=1e-4, mid=self._pol * self._qn_mid
            )
            # inner pcg solves (feectools): M0_n0, and the Schur complement (matrix-free, for the dt of the current
            # step) preconditioned by the stiffness preconditioner of Q without the constants; inexact by design
            # (preconditioner), so no warning if not converged (warn=False; counted in inner_not_converged)
            v0 = self._v0
            # (maxiter of feectools pcg includes the initial residual: + 1 for 200 cg updates)
            self._inv_m0n = inverse(self._m0n, "pcg", pc=self._pc_m0n, maxiter=201, warn=False)
            schur_op = MatrixFreeLinearOperator(v0, v0, dot=lambda u, *, out=None: self._schur_dot(u, out, self._pc_dt))
            pc_q_op = MatrixFreeLinearOperator(v0, v0, dot=lambda r, *, out=None: self._pc_q_solve(r, out))
            self._inv_schur = inverse(schur_op, "pcg", pc=pc_q_op, warn=False)
        if self.options.precond == "schur":
            # N A_b^-1 = (M0_n0 + eps S)^-1 by pcg with the stiffness preconditioner of A_b. Not scaled by beta N (pcg
            # is invariant to a scaling of the preconditioner): the scaling would multiply the stale ghost regions of
            # the reused pcg buffers by beta N at every application, until they overflow to inf and NaN
            self._inv_m0n_eps = inverse(self._m0n_eps, "pcg", pc=self._pc_b, maxiter=201, warn=False)
        self._pc_dt = dt

    def _apply_pb(self, r, out):
        """out = P_b r, the stiffness preconditioner of A_b = S/beta + N M0_n0 (collective)."""
        self._pc_b.solve(r, out=out)
        out *= self._beta
        return out

    @staticmethod
    def _solve_rel(solver, rhs, out, rtol, **options):
        """out = A^{-1} rhs with the feectools pcg (initial guess 0) to the relative tolerance ``rtol``; a zero
        right-hand side gives zero. Returns ``success`` and ``niter``, the number of cg updates (feectools pcg counts
        the initial residual as an iteration) (collective)."""
        norm = float(xp.sqrt(rhs.inner(rhs)))
        if norm == 0.0:
            # zero right-hand side (e.g. markers at rest): the solution is zero
            out *= 0.0
            return {"niter": 0, "success": True}
        solver.set_options(tol=rtol * norm, **options)
        solver.solve(rhs, out=out)
        info = solver.get_info()
        return {"niter": max(info["niter"] - 1, 0), "success": bool(info["success"])}

    def _solve_m0n_eps(self, r, out):
        """out = (M0_n0 + eps S)^{-1} r = N A_b^{-1} r, pcg with the (unscaled) stiffness preconditioner of A_b
        (collective)."""
        self._ab_its += self._solve_rel(self._inv_m0n_eps, r, out, 1e-12)["niter"]
        return out

    def _solve_m0n(self, r, out):
        """out = M0_n0^{-1} r, pcg with the mass-matrix preconditioner (collective)."""
        self._ab_its += self._solve_rel(self._inv_m0n, r, out, 1e-12)["niter"]
        return out

    def _schur_dot(self, u, out, dt):
        r"""out = S_phi u with the Schur complement of the FEEC analog, written without cancellation,
        :math:`\mathbb Q + c N [\mathbb G^\top \mathbb M^1_{n_0 bb} \mathbb G - \mathbb M_\parallel^\top
        (\mathbb M^0_{n_0})^{-1} \mathbb M_\parallel] + \frac{c}{\beta} \mathbb M_\parallel^\top
        (\mathbb M^0_{n_0})^{-1} \mathbb S (\mathbb M^0_{n_0} + \epsilon \mathbb S)^{-1} \mathbb M_\parallel`,
        :math:`c = (\Delta t/2)^2`, :math:`\epsilon = 1/(\beta N)` (collective)."""
        c = (0.5 * dt) ** 2
        w = self._m_par.dot(u, out=self._t2)
        # c N (par2 u - M_par^T M0^-1 M_par u): the projection residual of b0 . grad (O(1), positive semi-definite)
        self._par2.dot(u, out=out)
        self._m_par_t.dot(self._solve_m0n(w, self._t0), out=self._t1)
        out -= self._t1
        out *= c * self._n_coef
        # + Q u
        out += self._Q.dot(u, out=self._t1)
        # + c/beta M_par^T M0^-1 S (M0 + eps S)^-1 M_par u
        self._solve_m0n_eps(w, self._t0)
        self._S.dot(self._t0, out=self._t1)
        self._solve_m0n(self._t1, self._t0)
        self._m_par_t.dot(self._t0, out=self._t1)
        out.mul_iadd(c / self._beta, self._t1)
        return out

    def _remove_constants(self, v):
        """Remove the constant mode (Euclidean projection) from the V0 vector v (collective)."""
        v.mul_iadd(-v.inner(self._ones) / self._n_ones, self._ones)
        return v

    def _pc_q_solve(self, r, z):
        """Stiffness preconditioner of Q, without the constants (they are in the kernel of the Schur complement)."""
        self._pc_q.solve(r, out=z)
        self._remove_constants(z)
        return z

    def _inner_pcg(self, rhs, out):
        """Inner pcg for the Schur complement (initial guess 0), preconditioned by the stiffness preconditioner of
        A_phi; returns the number of iterations."""
        opts = self.options
        info = self._solve_rel(
            self._inv_schur, rhs, out, opts.precond_inner_tol, maxiter=opts.precond_inner_maxiter + 1
        )
        self._inner_not_converged += int(not info["success"])
        return info["niter"]

    def _apply_precond(self, r, out, dt):
        precond = self.options.precond
        if precond is None:
            r[0].copy(out=out[0])
            r[1].copy(out=out[1])
            return out
        if precond == "block":
            self._pc_phi.solve(r[0], out=out[0])
            self._apply_pb(r[1], out[1])
            return out
        # block factorization of the FEEC analog, with N A_b^-1 = (M0_n0 + eps S)^-1:
        # y_b = A_b^-1 r_b, Schur solve for z_phi from r_phi - dt/2 N M_par^T y_b, z_b = y_b - dt/2 N A_b^-1 M_par z_phi
        half = 0.5 * dt
        y_b = self._solve_m0n_eps(r[1], self._y_b)  # = N A_b^-1 r_b
        r_phi = r[0].copy(out=self._r_phi)
        r_phi.mul_iadd(-half, self._m_par_t.dot(y_b, out=self._t0))
        self._remove_constants(r_phi)
        self._inner_its.append(self._inner_pcg(r_phi, out[0]))
        self._m_par.dot(out[0], out=self._t0)
        self._solve_m0n_eps(self._t0, self._t1)
        y_b.copy(out=out[1])
        out_b = out[1]
        out_b *= 1.0 / self._n_coef
        out_b.mul_iadd(-half, self._t1)
        return out

    def _apply_block(self, x, out):
        """out = A x for the block vectors of the implicit step (operator of the flexible cg, collective)."""
        self._apply(x.blocks, out.blocks, self._half_dt)
        return out

    def _apply_precond_block(self, r, out):
        """out = P r for the block vectors of the implicit step (preconditioner of the flexible cg, collective)."""
        self._apply_precond(r.blocks, out.blocks, 2.0 * self._half_dt)
        return out

    def _solve(self, half_dt, warm: bool = False, tol: float = None):
        """Flexible cg of feectools (:class:`~feectools.linalg.solvers.FlexibleConjugateGradient`, restarts from the
        true residual) for (phi_bar, b) from the right-hand side self._rhs; initial guess (phi^n, 0), or the last
        solution for ``warm=True``; ``tol`` relative to the right-hand side (default ``solver_params.tol``)."""
        sp = self.options.solver_params
        if not warm:
            self.variables.phi.spline.vector.copy(out=self._phi_bar)
            if self._em:
                self._b *= 0.0
        self._half_dt = half_dt
        norm_rhs = max(float(xp.sqrt(self._rhs.inner(self._rhs))), 1e-300)
        self._fcg.set_options(tol=(sp.tol if tol is None else tol) * norm_rhs, maxiter=sp.maxiter)
        self._fcg.solve(self._rhs, out=self._x)
        info = self._fcg.get_info()
        self._x.update_ghost_regions()
        return {
            "success": bool(info["success"]),
            "niter": info["niter"],
            "res_norm": float(info["res_norm"]) / norm_rhs,
            "nrestart": info["nrestart"],
        }

    @property
    def poisson(self) -> GyrokineticPoissonSolve:
        """The quasi-neutrality solve (at the start of each step)."""
        return self._qn

    def perp_quadratic_form(self, a) -> float:
        r""":math:`\mathbf a^\top \mathbb S \mathbf a = \int |\nabla_\perp A_h|^2 \textrm d \mathbf x` (collective)."""
        assert self._em, "perp_quadratic_form needs the electromagnetic version (a_par)."
        return a.inner(self._S.dot(a, out=self._tmp))

    def quadratic_form(self, phi) -> float:
        r""":math:`\boldsymbol \phi^\top \mathbb Q \boldsymbol \phi` with the operator :math:`\mathbb Q` of the
        step (with the adiabatic term for ``adiabatic_electrons=True``; collective)."""
        return phi.inner(self._Q.dot(phi, out=self._tmp))

    def _grid_aligned_axis(self):
        """The logical axis k with ``b0`` parallel to grad eta_k everywhere (on a coarse grid of logical points), if that
        axis has more than one element; else ``None``. Then every a(eta_k) is in the kernel of
        :math:`\\mathbb S = \\mathbb G^\\top \\mathbb M^1_\\perp \\mathbb G` (its quadratic form is
        :math:`\\int (\\partial_k a)^2 (G^{-1}_{kk} - \\hat b_k^2)`, zero iff the covariant components of
        :math:`\\mathbf b_0` other than k vanish), not only the constants. Evaluates the equilibrium (no collective)."""
        pts = xp.linspace(0.05, 0.95, 5)
        b1 = xp.asarray(self.mass_ops.eq_mhd.unit_b1(pts, pts, pts))
        mags = xp.max(xp.abs(b1.reshape(3, -1)), axis=1)
        for k in range(3):
            others = [mags[i] for i in range(3) if i != k]
            # 1e-10: roundoff of numerically mapped domains
            if self.derham.num_elements[k] > 1 and max(others) <= 1e-10 * mags[k]:
                return k
        return None

    def solve_ampere(self):
        r"""Solve the parallel Ampère law :math:`\frac{1}{\beta} \mathbb S \mathbf a = \sum_p q_p w_p v_{\parallel,p}
        \Lambda^0(\boldsymbol \eta_p)` for ``a_par`` at the current markers and update the magnetic perturbation
        (collective). The implicit step enforces this law at the mid-point: an initial ``a_par`` that violates it
        (e.g. zero with an initial parallel current) leaves an undamped period-2 oscillation of the residual
        (:math:`\mathbf a^{n+1} - \mathbf a_* = -(\mathbf a^n - \mathbf a_*)`); the model calls this at the setup,
        so an initial ``a_par`` given in the parameter file is replaced by the solution (its constant part is zero:
        the net current is removed from the right-hand side). Needs ``j_par``."""
        assert self._em and self._ampere is not None, "solve_ampere needs a_par and the current deposits j_par."
        if self._b0_grid_axis is not None:
            if self.rank == 0:
                logger.warning(
                    f"{self.__class__.__name__}: b0 is parallel to grad eta_{self._b0_grid_axis + 1}; the parallel "
                    "Ampere law fixes no a_par for currents constant across b0 (S is singular on them), so the initial "
                    "a_par is kept (an inconsistent a_par oscillates with period 2). Tilt b0 against the grid."
                )
        else:
            self._ampere(1.0)
        if self._filter is not None:
            # also a given a_par (grid-aligned b0, or the Ampere solution up to the solver tolerance) in the filter
            self._filter(self.variables.a_par.spline.vector)
        self.update_b_field()

    def update_b_field(self):
        """Magnetic perturbation from ``a_par`` (collective; nothing in the electrostatic version)."""
        if not self._em:
            return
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
        en_phi = 0.5 * self.quadratic_form(phi)
        if not self._em:
            return en_phi, 0.0
        a = self.variables.a_par.spline.vector
        en_a = 0.5 * a.inner(self._S.dot(a, out=self._tmp)) / self._beta
        return en_phi, en_a

    @profile
    def __call__(self, dt):
        half_dt = 0.5 * dt
        # quasi-neutrality at the current positions (the markers moved in the other propagators)
        self._qn(1.0)
        phi = self.variables.phi.spline.vector
        a = self.variables.a_par.spline.vector if self._em else None
        self._update_b_star()

        # predictor eta* = eta^n + dt v^n c(eta^n), then sort for the mid-point (alpha = 1/2)
        for pusher in self._pushers:
            pusher.start_push()
            pusher.push_stage(dt, 0)
            pusher._sort_for_alpha(0.5)

        self._build_precond(dt)
        self._inner_its = []
        self._inner_not_converged = 0
        self._ab_its = 0
        niter = 0
        nrestart = 0
        for k in range(self.options.n_picard):
            if k > 0:
                # new predictor eta^n + dt v_bar c (positions after the last update), sorted for the new mid-point
                for pusher in self._pushers:
                    pusher._sort_for_alpha(0.5)

            # right-hand side (stores c and the mid-point in the marker columns)
            acc_phi, acc_b = self._accumulate(0, half_dt)
            rhs_phi = self._rhs.blocks[0] if self._em else self._rhs
            self._Q.dot(phi, out=rhs_phi)
            rhs_phi += acc_phi
            if self._em:
                rhs_b = self._rhs.blocks[1]
                self._S.dot(a, out=rhs_b)
                rhs_b *= -1.0 / self._beta
                rhs_b += acc_b

            # implicit step for (phi_bar, b = a_bar - a^n)
            last = k == self.options.n_picard - 1
            info = self._solve(
                half_dt, warm=k > 0, tol=None if last else max(self.options.picard_tol, self.options.solver_params.tol)
            )
            niter += info["niter"]
            nrestart += info["nrestart"]
            if self._filter is not None:
                # in the range of P up to the solver tolerance; remove the rest
                self._filter(self._phi_bar)
                if self._em:
                    self._filter(self._b)

            # markers: v^{n+1}, eta^{n+1} (with phi_bar and b in the tensor-product buffers)
            self._E0T.dot(self._phi_bar, out=self._x_phi_tp)
            self._E0T.dot(self._b, out=self._x_b_tp)
            self._x_phi_tp.update_ghost_regions()
            self._x_b_tp.update_ghost_regions()
            for pusher in self._pushers:
                pusher.push_stage(dt, 1)
        info["niter"] = niter
        info["nrestart"] = nrestart
        info["inner_niter"] = sum(self._inner_its)
        info["inner_not_converged"] = self._inner_not_converged
        info["ab_niter"] = self._ab_its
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
        new = {}
        if self._em:
            a_new = a.copy(out=self._a_new)
            a_new.mul_iadd(2.0, self._b)
            new["a_par"] = a_new
        if not self.options.resolve_potential:
            phi_new = self._phi_bar.copy(out=self._phi_new)
            phi_new *= 2.0
            phi_new -= phi
            new["phi"] = phi_new
        if new:
            self.update_feec_variables(**new)
        if self.options.resolve_potential:
            self._qn(1.0)
        self.update_b_field()

        logger.debug(f"{self.__class__.__name__}: {info}")
