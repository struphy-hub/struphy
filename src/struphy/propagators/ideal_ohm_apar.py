"Ideal Ohm's law for the symplectic part of A_par (mixed variables) and the fields derived from the potentials."

import logging
from dataclasses import dataclass

from feectools.linalg.solvers import inverse
from line_profiler import profile

from struphy.feec.preconditioner import MassMatrixPreconditioner
from struphy.io.options import OptionsBase
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable, PICVariable
from struphy.propagators.base import Propagator
from struphy.propagators.utils import (
    MagneticPerturbationProjection,
    MarkerParallelShift,
    ParallelGradientProjection,
)

logger = logging.getLogger("struphy")


class IdealOhmApar(Propagator):
    r"""Ideal Ohm's law for the symplectic part :math:`A^s_\parallel` of the parallel vector potential in the
    mixed-variable formulation, and the fields that the guiding-center pushers read: the perpendicular electric
    field :math:`\mathbf E_\perp = -\nabla_\perp \phi` and the magnetic perturbation
    :math:`\delta \mathbf B = \nabla A^s_\parallel \times \mathbf b_0`.

    **Continuous problem.** For a given potential :math:`\phi \in H^1`, find :math:`A^s_\parallel \in H^1` with

    .. math::

        \frac{\partial A^s_\parallel}{\partial t} = - \mathbf b_0 \cdot \nabla \phi\,,

    and set :math:`\mathbf E_\perp = -\nabla_\perp \phi = -(\mathbb I - \mathbf b_0 \mathbf b_0^\top) \nabla \phi
    \in H(\textnormal{curl})` and :math:`\delta \mathbf B = \nabla A^s_\parallel \times \mathbf b_0 \in
    H(\textnormal{div})` (L2 projections). In the mixed variables :math:`p_\parallel = v_\parallel +
    A^h_\parallel/\varepsilon_s`, the parallel force of the potential and the inductive force of :math:`A^s_\parallel`
    cancel, :math:`\frac{1}{\varepsilon_s} (-\mathbf b_0 \cdot \nabla \phi - \partial_t A^s_\parallel) = 0`: the
    guiding-center pushers get the electric field :math:`\mathbf E_\perp` only (in the E x B drift and in
    :math:`\mathbf B^* \cdot \mathbf E^*` with :math:`\mathbf B^* = \mathbf B_0 + \delta \mathbf B + \varepsilon_s
    p_\parallel \nabla \times \mathbf b_0`), and the parallel electric field is applied by the pullback of
    :class:`~struphy.propagators.parallel_ampere_pullback.ParallelAmperePullback`.

    **Semi-discrete problem.** With the coefficients :math:`\mathbf a^s, \boldsymbol \phi \in \mathbb R^{N_0}`,
    :math:`\mathbf e \in \mathbb R^{N_1}`, :math:`\mathbf b \in \mathbb R^{N_2}`,

    .. math::

        \mathbb M^0 \dot{\mathbf a}^s = - \mathbb M^{01}_{\mathbf b_0} \mathbb G\, \boldsymbol \phi\,,\qquad
        \mathbb M^1 \mathbf e = - \mathbb M^1_\perp \mathbb G\, \boldsymbol \phi\,,\qquad
        \mathbb M^2 \mathbf b = - \mathbb M^{21}_{\mathbf b_0} \mathbb G\, \mathbf a^s\,,

    with :math:`\mathbb M^{01}_{\mathbf b_0}` the weak form of :math:`\mathbf b_0 \cdot \nabla`
    (:class:`~struphy.propagators.utils.ParallelGradientProjection`), :math:`\mathbb M^1_\perp`
    (:attr:`~struphy.feec.mass.WeightedMassOperators.M1perp`, weight :math:`G^{-1} - \mathbf b_0 \mathbf b_0^\top`)
    and :math:`\mathbb M^{21}_{\mathbf b_0}` the weak form of :math:`\nabla(\cdot) \times \mathbf b_0`
    (:class:`~struphy.propagators.utils.MagneticPerturbationProjection`).

    **Time discretization.** Exact for the frozen potential:
    :math:`\mathbf a^s \leftarrow \mathbf a^s - \Delta t\, (\mathbb M^0)^{-1} \mathbb M^{01}_{\mathbf b_0}
    \mathbb G\, \boldsymbol \phi`, then :math:`\mathbf e` and :math:`\mathbf b` (three mass-matrix solves, pcg with
    the mass-matrix preconditioner).

    With ``residual_kick=True`` (default), the markers of the species ``ions`` and ``electrons`` are kicked by the
    projection residual of the parallel electric field,

    .. math::

        p_{\parallel,p} \leftarrow p_{\parallel,p} - \frac{\Delta t}{\varepsilon_s} \left[ \mathbf b_0 \cdot
        \nabla \phi_h - \Pi^0 (\mathbf b_0 \cdot \nabla \phi_h) \right](\boldsymbol \eta_p)\,,

    with :math:`\Pi^0` the L2 projection above (:class:`~struphy.propagators.utils.MarkerParallelShift`). Together
    with the pullback of :math:`A^h_\parallel` the markers then feel the pointwise parallel force
    :math:`-\mathbf b_0 \cdot \nabla \phi_h / \varepsilon_s`, which the quasi-neutrality solve needs for energy
    conservation.

    Parameters
    ----------
    phi : FEECVariable
        Electric potential (read).

    The species ``ions`` and ``electrons`` (``Particles5D``) are optional variables: they are updated only by the
    residual kick.
    """

    class Variables:
        def __init__(self):
            self._a_par: FEECVariable = None
            self._b_field: FEECVariable = None
            self._e_field: FEECVariable = None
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
        def e_field(self) -> FEECVariable:
            return self._e_field

        @e_field.setter
        def e_field(self, new):
            assert isinstance(new, FEECVariable)
            assert new.space == "Hcurl"
            self._e_field = new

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

    def __init__(self, phi: FEECVariable = None):
        self.variables = self.Variables()
        self.phi = phi

    @dataclass(repr=False)
    class Options(OptionsBase):
        r"""Configuration options for :class:`IdealOhmApar`.

        Parameters
        ----------
        solver_params : SolverParameters, default=None
            Solver parameters of the mass-matrix solves (pcg with the mass-matrix preconditioner); ``None`` gives
            ``SolverParameters()``.
        residual_kick : bool, default=True
            Kick the markers (of the variables ``ions`` and ``electrons``) by the projection residual of the parallel
            electric field, such that together with the pullback they feel the pointwise :math:`-\mathbf b_0 \cdot
            \nabla \phi` (energy consistency with the quasi-neutrality solve).
        """

        solver_params: SolverParameters = None
        residual_kick: bool = True

        def __post_init__(self):
            if self.solver_params is None:
                self.solver_params = SolverParameters()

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
        assert self.phi is not None, "IdealOhmApar needs the potential phi."
        sp = self.options.solver_params
        self._grad_par = ParallelGradientProjection(self.derham, self.mass_ops, sp)
        self._delta_b = MagneticPerturbationProjection(self.derham, self.mass_ops, sp)
        M1 = self.mass_ops.M1
        self._M1perp = self.mass_ops.M1perp
        self._M1_inv = inverse(
            M1,
            "pcg",
            pc=MassMatrixPreconditioner(M1),
            tol=sp.tol,
            maxiter=sp.maxiter,
            verbose=sp.verbose,
            recycle=sp.recycle,
        )
        self._d_a = self.variables.a_par.spline.vector.space.zeros()
        self._c = self.variables.a_par.spline.vector.space.zeros()
        species = [v for v in (self.variables.ions, self.variables.electrons) if v is not None]
        self._shift = None
        if self.options.residual_kick and species:
            self._shift = MarkerParallelShift(species, self.derham, self.domain.args_domain, self.projected_equil)
        self._tmp1 = self.derham.grad.codomain.zeros()
        self._tmp1b = self.derham.grad.codomain.zeros()
        self.update_fields()

    def update_fields(self):
        r"""The fields derived from the potentials: :math:`\mathbf e = -(\mathbb M^1)^{-1} \mathbb M^1_\perp
        \mathbb G \boldsymbol \phi` and :math:`\mathbf b` from :math:`\mathbf a^s` (collective)."""
        grad_phi = self.derham.grad.dot(self.phi.spline.vector, out=self._tmp1)
        rhs = self._M1perp.dot(grad_phi, out=self._tmp1b)
        rhs *= -1.0
        e = self.variables.e_field.spline.vector
        self._M1_inv.solve(rhs, out=e)
        e.update_ghost_regions()
        self._delta_b.dot(self.variables.a_par.spline.vector, out=self.variables.b_field.spline.vector)

    @profile
    def __call__(self, dt):
        a_s = self.variables.a_par.spline.vector
        # a^s <- a^s - dt P0(b0 . grad phi)
        phi = self.phi.spline.vector
        d_a = self._grad_par.dot(phi, out=self._d_a)
        a_s.mul_iadd(-dt, d_a)
        a_s.update_ghost_regions()
        # residual kick p_par <- p_par - dt/eps [b0 . grad phi - P0(b0 . grad phi)](X)
        if self._shift is not None:
            d_a.copy(out=self._c)
            self._c *= -dt
            self._shift(self._c, g=self.derham.grad.dot(phi, out=self._tmp1), dt=dt)
        self.update_fields()
