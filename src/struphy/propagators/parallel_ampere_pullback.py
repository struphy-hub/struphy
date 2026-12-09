"Parallel Ampere law for the Hamiltonian part of A_par (mixed variables) and the pullback."

import logging
from dataclasses import dataclass

from line_profiler import profile

from struphy.io.options import LiteralOptions, OptionsBase
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable, PICVariable
from struphy.propagators.base import Propagator
from struphy.propagators.utils import MagneticPerturbationProjection, MarkerParallelShift, ParallelAmpereSolver
from struphy.utils.utils import check_option

logger = logging.getLogger("struphy")


class ParallelAmperePullback(Propagator):
    r"""Parallel Ampère law for the Hamiltonian part :math:`A^h_\parallel` of the parallel vector potential in the
    mixed-variable formulation of two guiding-center species, followed by the pullback
    :math:`A^s_\parallel \leftarrow A^s_\parallel + A^h_\parallel`, :math:`A^h_\parallel \leftarrow 0`.

    **Continuous problem.** With :math:`A_\parallel = A^s_\parallel + A^h_\parallel` and the mixed variables
    :math:`p_\parallel = v_\parallel + A^h_\parallel/\varepsilon_s`, find :math:`A^h_\parallel \in H^1` such that,
    for all :math:`\psi \in H^1`,

    .. math::

        \int \nabla_\perp \psi \cdot \nabla_\perp A^h_\parallel + K n_0\, \psi A^h_\parallel \,\textrm d \mathbf x
        = \sigma \sum_s c_s \int \psi\, j_s(p_\parallel) \,\textrm d \mathbf x
        - \int \nabla_\perp \psi \cdot \nabla_\perp A^s_\parallel \,\textrm d \mathbf x\,,

    with the currents :math:`j_s(p_\parallel) = \iint p_\parallel f_s B^*_\parallel \textrm d p_\parallel
    \textrm d \mu` (for the control variate, of :math:`f_s - f_{0,s}`), the coefficients ``j_coeffs``
    :math:`c_s`, the skin coefficient ``skin`` :math:`K = \sigma \sum_s c_s n_s/(\varepsilon_s n_0)` and the current
    coefficient ``sigma`` :math:`\sigma` (from the model). This is the parallel Ampère law
    :math:`-\nabla \cdot \nabla_\perp A_\parallel = \sigma \sum_s c_s j_s(v_\parallel)` with :math:`v_\parallel =
    p_\parallel - A^h_\parallel/\varepsilon_s` (the skin term cancels the part :math:`-n_s A^h_\parallel/
    \varepsilon_s` of the current). Then the pullback changes the splitting of :math:`A_\parallel` at fixed
    :math:`v_\parallel` (fixed distribution functions):

    .. math::

        A^s_\parallel \leftarrow A^s_\parallel + A^h_\parallel\,,\qquad p_\parallel \leftarrow p_\parallel -
        \frac{A^h_\parallel(\mathbf X)}{\varepsilon_s}\,.

    The magnetic perturbation :math:`\delta \mathbf B = \nabla A^s_\parallel \times \mathbf b_0` (variable
    ``b_field``) is updated with :math:`A^s_\parallel`. The skin term uses the density :math:`n_0` of the MHD
    equilibrium: the background densities of the species must be :math:`n_0` (ions) and :math:`Z_i n_0 / |Z_e|`
    (electrons).

    **Semi-discrete problem.** With the coefficients in :math:`V^0_h` and the markers
    :math:`(\boldsymbol \eta_p, p_{\parallel,p}, w_p)`,

    .. math::

        \left( \mathbb G^\top \mathbb M^1_\perp \mathbb G + K \mathbb M^0_{n_0} \right) (\mathbf a^s + \mathbf a^h)
        = K \mathbb M^0_{n_0} \mathbf a^s + \sigma \sum_s c_s \sum_p w_p p_{\parallel,p} \Lambda^0(\boldsymbol \eta_p)\,,

    with :attr:`~struphy.feec.mass.WeightedMassOperators.M1perp` and
    :attr:`~struphy.feec.mass.WeightedMassOperators.M0ad`
    (:class:`~struphy.propagators.utils.ParallelAmpereSolver`), and
    :math:`\mathbb M^2 \mathbf b = - \mathbb M^{21}_{\mathbf b_0} \mathbb G\, \mathbf a^s`
    (:class:`~struphy.propagators.utils.MagneticPerturbationProjection`).

    **Time discretization.** None (a constraint and a change of variables): the solve with the current markers,
    :math:`\mathbf a^s \leftarrow \mathbf a^s + \mathbf a^h`, :math:`p_{\parallel,p} \leftarrow p_{\parallel,p} -
    \mathbf a^{h\top} \Lambda^0(\boldsymbol \eta_p) / \varepsilon_s`
    (:class:`~struphy.propagators.utils.MarkerParallelShift`), the control-variate weights at the new velocities and
    :math:`\mathbf b`. In a splitting with the guiding-center pushers and
    :class:`~struphy.propagators.ideal_ohm_apar.IdealOhmApar`, the pushers see :math:`A^h_\parallel = 0`, and the
    pullback applies the inductive parallel electric field :math:`-\partial_t A^h_\parallel` as the impulse
    :math:`-A^h_\parallel/\varepsilon_s`.

    Parameters
    ----------
    j_par : list of ParticlesToGrid
        Parallel current deposits (:math:`w_p p_{\parallel,p}`) of the ions and the electrons.
    j_coeffs : list of float
        Coefficients :math:`c_s` of the currents.
    skin : float
        Skin coefficient :math:`K > 0`.
    sigma : float
        Coefficient :math:`\sigma` of the currents.
    """

    class Variables:
        def __init__(self):
            self._a_par: FEECVariable = None
            self._b_field: FEECVariable = None
            self._ions: PICVariable = None
            self._electrons: PICVariable = None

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

    def __init__(
        self,
        j_par: list = None,
        j_coeffs: list = None,
        skin: float = 1.0,
        sigma: float = 1.0,
    ):
        self.variables = self.Variables()
        self.j_par = j_par
        self.j_coeffs = j_coeffs
        self.skin = skin
        self.sigma = sigma

    @dataclass(repr=False)
    class Options(OptionsBase):
        r"""Configuration options for :class:`ParallelAmperePullback`.

        Parameters
        ----------
        precond : LiteralOptions.OptsDiffusionPrecond, default="MassMatrixPreconditioner"
            Preconditioner of the parallel Ampère solve (pcg).

        solver_params : SolverParameters, default=None
            Solver parameters of the parallel Ampère solve; ``None`` gives ``SolverParameters()``.

        mass_solver_params : SolverParameters, default=None
            Solver parameters of the mass-matrix solve for the magnetic perturbation; ``None`` gives
            ``SolverParameters()``.
        """

        precond: LiteralOptions.OptsDiffusionPrecond = "MassMatrixPreconditioner"
        solver_params: SolverParameters = None
        mass_solver_params: SolverParameters = None

        def __post_init__(self):
            check_option(self.precond, LiteralOptions.OptsDiffusionPrecond)
            if self.solver_params is None:
                self.solver_params = SolverParameters()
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
        opts = self.options
        self._ampere = ParallelAmpereSolver(
            self.j_par, self.j_coeffs, self.skin, self.sigma, opts.precond, opts.solver_params
        )
        self._delta_b = MagneticPerturbationProjection(self.derham, self.mass_ops, opts.mass_solver_params)
        self._shift = MarkerParallelShift(
            [self.variables.ions, self.variables.electrons], self.derham, self.domain.args_domain, self.projected_equil
        )
        self._a_h = self.variables.a_par.spline.vector.space.zeros()

    @property
    def a_h(self):
        r"""Coefficients of :math:`A^h_\parallel` of the last solve (before its pullback)."""
        return self._a_h

    def perp_quadratic_form(self, a) -> float:
        r""":math:`\int |\nabla_\perp A_\parallel|^2 \textrm d \mathbf x` for the coefficients ``a`` (collective)."""
        return self._ampere.perp_quadratic_form(a)

    @profile
    def __call__(self, dt):
        a_s = self.variables.a_par.spline.vector
        a_h = self._ampere.solve(a_s, out=self._a_h)
        # pullback at fixed v_par: p_par <- p_par - A^h(X) / epsilon_s, a^s <- a^s + a^h
        self._shift(a_h)
        a_s += a_h
        a_s.update_ghost_regions()
        self._delta_b.dot(a_s, out=self.variables.b_field.spline.vector)
