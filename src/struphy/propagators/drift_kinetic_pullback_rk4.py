"Drift kinetics with the potentials phi and A_par (or phi alone): explicit Runge-Kutta step, in mixed variables with pullback."

import logging
from dataclasses import dataclass

import cunumpy as xp
from line_profiler import profile

from struphy.io.options import LiteralOptions, OptionsBase
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable, PICVariable
from struphy.ode.utils import ButcherTableau
from struphy.pic.accumulation.filter import AccumFilter, FilterParameters, as_filter_params, resolve_filter_params
from struphy.pic.accumulation.particles_to_grid import ParticlesToGrid
from struphy.pic.pushing.kernels.push_gc_em_pullback_stage import push_gc_em_pullback_stage
from struphy.pic.pushing.pusher import Pusher
from struphy.propagators.base import Propagator
from struphy.propagators.gyrokinetic_poisson_solve import GyrokineticPoissonSolve
from struphy.propagators.utils import (
    MagneticPerturbationProjection,
    MarkerParallelShift,
    ParallelAmpereSolver,
    ParallelGradientProjection,
)
from struphy.utils.utils import check_option

logger = logging.getLogger("struphy")


class DriftKineticPullbackRK4(Propagator):
    r"""Guiding centers (ions and electrons, or ions with adiabatic electrons) coupled to the potentials
    :math:`\phi` and, in the electromagnetic version, :math:`A_\parallel` (quasi-neutrality and parallel Ampère law,
    mixed-variable formulation with pullback, :math:`A_\parallel = A^s_\parallel + A^h_\parallel`), integrated with an
    explicit Runge-Kutta method.

    :ref:`time_discret`: explicit Runge-Kutta (default RK4); the potentials are solved at every stage.

    **Continuous problem.** Find :math:`f_s(\mathbf X, p_\parallel, \mu, t)` (:math:`s \in \{i, e\}`),
    :math:`\phi, A^s_\parallel, A^h_\parallel \in H^1` such that the markers move along

    .. math::

        \dot{\mathbf X} = \frac{1}{B^*_\parallel} \left[ \left( p_\parallel - \frac{A^h_\parallel}{\varepsilon_s}
        \right) \mathbf B^*_s + \mathbf E^*_s \times \mathbf b_0 \right]\,,\qquad
        \dot p_\parallel = \frac{1}{\varepsilon_s} \left[ \frac{\mathbf B^*_s \cdot \mathbf E^*_s}{B^*_\parallel}
        - \partial_t A^s_\parallel \right]\,,

    with :math:`\mathbf E^*_s = -\nabla \phi - \varepsilon_s \mu \nabla |B_0| + p_\parallel \nabla A^h_\parallel`,
    :math:`\mathbf B^*_s = \mathbf B_0 + \varepsilon_s p_\parallel \nabla \times \mathbf b_0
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
        &= \sigma \sum_s c_{j,s} \int \psi\, j_s(p_\parallel) \,\textrm d \mathbf x
        - \int \nabla_\perp \psi \cdot \nabla_\perp A^s_\parallel \,\textrm d \mathbf x\,,

    with the gyrocenter densities :math:`n_s = \iint f_s B^*_\parallel \textrm d p_\parallel \textrm d \mu` and
    currents :math:`j_s(p_\parallel) = \iint p_\parallel f_s B^*_\parallel \textrm d p_\parallel \textrm d \mu`
    (for the control variate, of :math:`f_s - f_{0,s}`; full-f densities get the neutralizing background
    :math:`-n_0`), the coefficients ``rho_coeffs`` :math:`c_{\rho,s}` (polarization factor :math:`P` included),
    ``j_coeffs`` :math:`c_{j,s}`, the skin coefficient ``skin`` :math:`K` and the current coefficient ``sigma``
    :math:`\sigma` (from the model). The physical parallel velocity is
    :math:`v_\parallel = p_\parallel - A^h_\parallel/\varepsilon_s`. After each time step the pullback
    :math:`A^s_\parallel \leftarrow A^s_\parallel + A^h_\parallel`,
    :math:`p_\parallel \leftarrow p_\parallel - A^h_\parallel/\varepsilon_s` (at fixed :math:`v_\parallel`, hence
    fixed :math:`f_s`) resets :math:`A^h_\parallel` to (nearly) zero, which keeps the skin term
    :math:`K n_0 A^h_\parallel` and the marker current, which nearly cancel, small (cancellation problem).

    *Relation to the* :math:`v_\parallel` *formulation.* These are the equations of the model (in the physical
    parallel velocity :math:`v_\parallel`, see :class:`~struphy.models.DriftKineticElectromagneticTwoSpecies`)
    after the change of variables :math:`A_\parallel = A^s_\parallel + A^h_\parallel`, :math:`p_\parallel =
    v_\parallel + A^h_\parallel/\varepsilon_s`. In the Lagrangian of the model, :math:`(A_\parallel + \varepsilon_s
    v_\parallel)\, \mathbf b_0 = (A^s_\parallel + \varepsilon_s p_\parallel)\, \mathbf b_0` (only
    :math:`A^s_\parallel` in the symplectic part) and :math:`\frac{v_\parallel^2}{2} = \frac{p_\parallel^2}{2} -
    \frac{p_\parallel A^h_\parallel}{\varepsilon_s} + \frac{(A^h_\parallel)^2}{2 \varepsilon_s^2}`, where the last
    term is taken with the equilibrium densities :math:`n_{0,i} = n_0`, :math:`n_{0,e} = Z_i n_0 / |Z_e|`, like the
    polarization term (polarization factor :math:`P = 1 + \frac{m_e n_{0,e}}{m_i n_{0,i}}`):

    .. math::

        L = &\sum_s \frac{m_s}{m_i} \int f_s \left[ \frac{1}{\varepsilon_s} \left( \mathbf A_0
        + (A^s_\parallel + \varepsilon_s p_\parallel)\, \mathbf b_0 \right) \cdot \dot{\mathbf X}
        - \frac{p_\parallel^2}{2} + \frac{p_\parallel A^h_\parallel}{\varepsilon_s} - \mu |B_0|
        - \frac{\phi}{\varepsilon_s} \right] \textrm d \Omega_s
        - \sum_s \frac{m_s}{m_i} \int n_{0,s} \frac{(A^h_\parallel)^2}{2 \varepsilon_s^2} \,\textrm d \mathbf x
        \\
        &+ \frac{1}{2} \int P \frac{n_0}{|\mathbf B_0|^2} \left( |\nabla_\perp \phi|^2
        + \alpha_\parallel |\nabla_\parallel \phi|^2 \right) \textrm d \mathbf x
        - \frac{1}{2 \varepsilon_i^2 \kappa_i^2} \int |\nabla_\perp (A^s_\parallel + A^h_\parallel)|^2
        \,\textrm d \mathbf x\,.

    Its variations with respect to the trajectories, :math:`\phi` and :math:`A^h_\parallel` give the equations
    above; :math:`A^s_\parallel` is not varied, the ideal Ohm's law is imposed. The current in :math:`p_\parallel`
    exceeds the one in :math:`v_\parallel` by :math:`n_s A^h_\parallel / \varepsilon_s`; the skin term cancels this
    excess up to :math:`(n_s - n_{0,s}) A^h_\parallel / \varepsilon_s`. Up to this term (quadratic in the
    perturbations), terms quadratic in :math:`A^h_\parallel` and terms of order :math:`A^h_\parallel \nabla \times
    \mathbf b_0`, the mixed system is the :math:`v_\parallel` system for any split of :math:`A_\parallel`:
    :math:`A^h_\parallel = 0` is the :math:`v_\parallel` (symplectic) formulation, :math:`A^s_\parallel = 0` the
    :math:`p_\parallel` (Hamiltonian) formulation. The ideal Ohm's law fixes the split: the parallel force of
    :math:`\phi` and the inductive force of :math:`A^s_\parallel` cancel in :math:`\mathbf b_0 \cdot \mathbf E^*_s`,
    and :math:`A^h_\parallel` stays small. The energy

    .. math::

        W = &\sum_s \frac{m_s}{m_i} \iiint f_s B^*_\parallel \left( \frac{p_\parallel^2}{2}
        - \frac{p_\parallel A^h_\parallel}{\varepsilon_s} + \mu |B_0| \right)
        \textrm d p_\parallel \textrm d \mu \,\textrm d \mathbf x
        + \sum_s \frac{m_s}{m_i} \int n_{0,s} \frac{(A^h_\parallel)^2}{2 \varepsilon_s^2} \,\textrm d \mathbf x
        \\
        &+ \frac{1}{2} \int P \frac{n_0}{|\mathbf B_0|^2} \left( |\nabla_\perp \phi|^2
        + \alpha_\parallel |\nabla_\parallel \phi|^2 \right) \textrm d \mathbf x
        + \frac{1}{2 \varepsilon_i^2 \kappa_i^2} \int |\nabla_\perp (A^s_\parallel + A^h_\parallel)|^2
        \,\textrm d \mathbf x

    (static, uniform :math:`\mathbf B_0`, periodic boundaries) is conserved up to a term cubic in the
    perturbations, since the ideal Ohm's law is imposed and not variational,
    :math:`\frac{\textrm d W}{\textrm d t} = \sum_s \frac{m_s}{m_i \varepsilon_s^2} \int (n_s - n_{0,s})
    A^h_\parallel \partial_t A^s_\parallel \,\textrm d \mathbf x`; the pullback changes :math:`W` by the cubic term
    :math:`\sum_s \frac{m_s}{m_i} \int (n_s - n_{0,s}) \frac{(A^h_\parallel)^2}{2 \varepsilon_s^2} \textrm d
    \mathbf x`. The model's scalars are :math:`W` at :math:`A^h_\parallel = 0`.

    *Why mixed variables (explicit schemes only).* In the :math:`v_\parallel` formulation the parallel force contains
    :math:`\partial_t A_\parallel`, which an explicit scheme cannot evaluate without an extra (implicit) equation; the
    :math:`p_\parallel` formulation avoids it, but its skin term with the equilibrium density and the marker current
    nearly cancel (cancellation problem, noise amplified by :math:`m_i/m_e`). The mixed variables with the ideal Ohm's
    law and the pullback keep :math:`A^h_\parallel`, hence the cancellation error, small, and need no
    :math:`\partial_t A_\parallel` beyond :math:`\partial_t A^s_\parallel = -\mathbf b_0 \cdot \nabla \phi`. The split
    of :math:`A_\parallel` is a choice of representation, the physical state does not depend on it up to the terms
    above. An implicit scheme
    in :math:`v_\parallel` needs none of this, see
    :class:`~struphy.propagators.drift_kinetic_parallel_implicit.DriftKineticParallelImplicit`
    (``time_stepping="split"`` of the model).

    **Semi-discrete problem.** :math:`\boldsymbol \phi, \mathbf a^s, \mathbf a^h \in \mathbb R^{N_0}` are the
    coefficients in :math:`V^0_h`, the markers :math:`(\boldsymbol \eta_p, p_{\parallel,p}, \mu_p, w_p)`:

    .. math::

        \mathbb G^\top \left( \mathbb M^1_\textnormal{gyro} + \alpha_\parallel \mathbb M^1_{\parallel} \right)
        \mathbb G\, \boldsymbol \phi &= \frac{1}{\varepsilon_i} \sum_s c_{\rho,s} \sum_p w_p \Lambda^0(\boldsymbol \eta_p)\,,
        \\
        \left( \mathbb G^\top \mathbb M^1_\perp \mathbb G + K \mathbb M^0_{n_0} \right) (\mathbf a^s + \mathbf a^h)
        &= K \mathbb M^0_{n_0} \mathbf a^s + \sigma \sum_s c_{j,s} \sum_p w_p p_{\parallel,p}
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
    ``which_geometry=None``) and :class:`~struphy.propagators.utils.ParallelAmpereSolver`, the projection with
    :class:`~struphy.propagators.utils.ParallelGradientProjection`. The markers move with the
    kernel :func:`~struphy.pic.pushing.kernels.push_gc_em_pullback_stage.push_gc_em_pullback_stage_kernels.push_gc_em_pullback_stage`,
    which evaluates :math:`\partial_t A^s_\parallel` as the spline of :math:`\dot{\mathbf a}^s`. The skin term uses
    the density :math:`n_0` of the MHD equilibrium: the background densities of the species must be :math:`n_0`
    (ions) and :math:`Z_i n_0 / |Z_e|` (electrons), otherwise the skin term does not cancel the part
    :math:`-n_s A^h_\parallel / \varepsilon_s` of the marker current.

    **Time discretization.** The ODE system for the markers of all kinetic species and :math:`\mathbf a^s` is integrated
    with the explicit Runge-Kutta method of ``butcher`` (default RK4; only tableaux with ``a`` on the first
    sub-diagonal). Before each stage, :math:`\boldsymbol \phi` and :math:`\mathbf a^h` are solved from the markers
    and :math:`\mathbf a^s` of that stage, and :math:`\dot{\mathbf a}^s` is computed (a mass-matrix solve). After the
    last stage, :math:`\mathbf a^h` is solved once more and the pullback is applied:
    :math:`\mathbf a^s \leftarrow \mathbf a^s + \mathbf a^h`, :math:`p_{\parallel,p} \leftarrow p_{\parallel,p} -
    A^h_\parallel(\boldsymbol \eta_p) / \varepsilon_s`
    (:class:`~struphy.propagators.utils.MarkerParallelShift`). The variable ``a_par`` holds :math:`\mathbf a^s` (after
    the pullback, the total :math:`A_\parallel` up to the small rest :math:`\mathbf a^h` of the next solve), and
    ``b_field`` the projection of :math:`\nabla A^s_\parallel \times \mathbf b_0` into :math:`V^2_h`
    (:class:`~struphy.propagators.utils.MagneticPerturbationProjection`, for the output; the kernel evaluates
    :math:`\nabla A^s_\parallel \times \mathbf b_0` directly). The
    scheme is explicit: the time step is limited by the fastest mode, the :math:`\omega_H` mode
    (:math:`\alpha_\parallel = 0`) or the electron transit.

    *Electrostatic version* (continuous, semi-discrete and time-discrete problem). Without the variable ``a_par`` (models
    :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies` and
    :class:`~struphy.models.DriftKineticElectrostaticAdiabatic` with ``time_stepping="rk4"``) there is no
    :math:`A_\parallel` (:math:`A^s_\parallel = A^h_\parallel = 0`, :math:`p_\parallel = v_\parallel`): the
    markers move with :math:`\mathbf E^*_s = -\nabla \phi - \varepsilon_s \mu \nabla |B_0|`, only the
    quasi-neutrality equation is solved at every stage, and there is no pullback. The electrons are optional: with
    ``adiabatic_electrons=True`` (constructor argument, fixed by the model) only the ions are kinetic and the
    quasi-neutrality equation has the adiabatic term of
    :class:`~struphy.propagators.gyrokinetic_poisson_solve.GyrokineticPoissonSolve` (without flux-surface average,
    ``which_geometry=None``). The time step of the explicit scheme is then limited by the :math:`\omega_H` mode
    (kinetic electrons, :math:`\alpha_\parallel = 0`: unbounded for :math:`k_\perp \to 0`), by
    :math:`\omega_\textnormal{LH}/\sqrt{\alpha_\parallel}` (:math:`\alpha_\parallel > 0`) or by the transit
    and drift frequencies of the grid.

    Parameters
    ----------
    rho : list of ParticlesToGrid, optional
        Guiding-center density deposits of the ions and the electrons (quasi-neutrality; only the ions with
        ``adiabatic_electrons=True``).
    rho_coeffs : list of float, optional
        Coefficients :math:`c_{\rho,s}` of the densities.
    j_par : list of ParticlesToGrid, optional
        Parallel current deposits (:math:`w_p p_{\parallel,p}`) of the ions and the electrons.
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
    adiabatic_electrons : bool
        Electrostatic version with adiabatic electrons (ions only, adiabatic term in the quasi-neutrality equation).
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
        j_par: list = None,
        j_coeffs: list = None,
        epsilon: float = 1.0,
        Z: int = 1,
        skin: float = 1.0,
        sigma: float = 1.0,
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
        self.skin = skin
        self.sigma = sigma
        self.adiabatic_electrons = adiabatic_electrons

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
            Solver parameters of the mass-matrix solves for :math:`\partial_t A^s_\parallel` and the magnetic
            perturbation (pcg with the mass-matrix preconditioner); ``None`` gives ``SolverParameters()``.
        filter_params : FilterParameters, default=None
            Filter of the charge and current deposits of the quasi-neutrality and Ampère solves (e.g.
            ``use_filter="fourier_mask"`` with :func:`~struphy.pic.accumulation.filter.field_aligned_mask`); the
            potentials then stay in the filtered modes (the field operators of a uniform periodic slab do not couple
            Fourier modes). ``None`` (default) or ``use_filter=None``: no filter.
        """

        butcher: ButcherTableau = None
        alpha_par: float = 0.0
        poisson_precond: LiteralOptions.OptsDiffusionPrecond = None
        poisson_solver_params: SolverParameters = None
        ampere_precond: LiteralOptions.OptsDiffusionPrecond = "MassMatrixPreconditioner"
        ampere_solver_params: SolverParameters = None
        mass_solver_params: SolverParameters = None
        filter_params: FilterParameters = None

        def __post_init__(self):
            check_option(self.poisson_precond, LiteralOptions.OptsDiffusionPrecond)
            check_option(self.ampere_precond, LiteralOptions.OptsDiffusionPrecond)
            self.filter_params = as_filter_params(self.filter_params)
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

    def _species_filters(self, species) -> dict | None:
        """The resolved filter for the charge deposits of each species (or None)."""
        if self._fp is None:
            return None
        return {var: self._fp for var in species}

    @profile
    def allocate(self):
        derham = self.derham
        opts = self.options
        # electromagnetic (with a_par) or electrostatic; kinetic electrons or adiabatic ones (ions only)
        self._em = self.variables.a_par is not None
        if self._em:
            assert self.skin > 0.0, f"The skin coefficient must be positive, got {self.skin}."
        if self.adiabatic_electrons:
            assert self.variables.electrons is None, "adiabatic_electrons=True: no kinetic electrons."
            assert not self._em, "adiabatic_electrons=True needs the electrostatic version (no a_par)."
        else:
            assert self.variables.electrons is not None, "Kinetic electrons needed (or adiabatic_electrons=True)."
        species = tuple(var for var in (self.variables.ions, self.variables.electrons) if var is not None)
        self._eps_s = [var.species.equation_params.epsilon for var in species]
        # optional field filter (deposits of both solves; a^s is filtered in solve_potentials)
        self._fp = resolve_filter_params(opts.filter_params, self.domain, self.mass_ops.eq_mhd, derham)
        self._filter = AccumFilter(self._fp, derham, "H1") if self._fp is not None else None

        # quasi-neutrality (no flux-surface average)
        self._qn = GyrokineticPoissonSolve(
            rho=self.rho,
            rho_coeffs=self.rho_coeffs,
            epsilon=self.epsilon,
            Z=self.Z,
            adiabatic_electrons=self.adiabatic_electrons,
        )
        self._qn.options = GyrokineticPoissonSolve.Options(
            which_geometry=None,
            alpha_par=opts.alpha_par,
            precond=opts.poisson_precond,
            solver_params=opts.poisson_solver_params,
            filter_params=self._species_filters(species),
        )
        self._qn.variables.phi = self.variables.phi
        self._qn.allocate()

        # parallel Ampere law for a^h, projections of b0 . grad phi and of grad a^s x b0, the pullback of the markers
        # (electrostatic: none of them, A^s = A^h = 0)
        if self._em:
            self._ampere = ParallelAmpereSolver(
                self.j_par,
                self.j_coeffs,
                self.skin,
                self.sigma,
                opts.ampere_precond,
                opts.ampere_solver_params,
                filter_params=self._fp,
            )
            self._grad_par = ParallelGradientProjection(derham, self.mass_ops, opts.mass_solver_params)
            self._delta_b = MagneticPerturbationProjection(derham, self.mass_ops, opts.mass_solver_params)
            self._shift = MarkerParallelShift(list(species), derham, self.domain.args_domain, self.projected_equil)

        # FE vectors (polar or tensor-product) and tensor-product coefficients for the kernels
        self._E0T = derham.extraction_ops["0"].transpose()
        self._E1T = derham.extraction_ops["1"].transpose()
        v0 = self.variables.phi.spline.vector.space
        v1 = derham.grad.codomain
        self._a_s = self.variables.a_par.spline.vector if self._em else v0.zeros()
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

        self._info = opts.poisson_solver_params.info or opts.ampere_solver_params.info

    def solve_potentials(self):
        r"""Solve the quasi-neutrality equation for :math:`\boldsymbol \phi` and the parallel Ampère law for
        :math:`\mathbf a^h` from the current markers and :math:`\mathbf a^s`, compute
        :math:`\dot{\mathbf a}^s`, and update the tensor-product coefficients used by the kernels."""
        derham = self.derham
        if self._em and self._filter is not None:
            # a^s in the filter (a given initial a_par; later steps keep it there)
            self._filter(self._a_s)

        # phi (written to the variable phi by the solve)
        self._qn(1.0)
        phi = self.variables.phi.spline.vector
        if not self._em:
            # electrostatic: only grad phi (the a^s, a^h buffers of the kernel stay zero)
            grad_phi = derham.grad.dot(phi, out=self._tmp1)
            self._E1T.dot(grad_phi, out=self._grad_phi_tp)
            self._grad_phi_tp.update_ghost_regions()
            return

        # a^h from the parallel Ampere law, d_t a^s = - P0(b0 . grad phi)
        self._ampere.solve(self._a_s, out=self._a_h)
        self._grad_par.dot(phi, out=self._dt_a_s)
        self._dt_a_s *= -1.0
        grad_phi = derham.grad.dot(phi, out=self._tmp1)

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
        :math:`\mathbf a^s \leftarrow \mathbf a^s + \mathbf a^h`, :math:`p_{\parallel,p} \leftarrow p_{\parallel,p}
        - A^h_\parallel(\boldsymbol \eta_p) / \varepsilon_s`, and the control-variate weights at the new
        coordinates; then the magnetic perturbation ``b_field`` from :math:`\mathbf a^s`. Nothing in the electrostatic
        version."""
        if not self._em:
            return
        self._shift(self._a_h)
        self._a_s += self._a_h
        self._a_s.update_ghost_regions()
        if self.variables.b_field is not None:
            self._delta_b.dot(self._a_s, out=self.variables.b_field.spline.vector)

    @property
    def poisson(self) -> GyrokineticPoissonSolve:
        """The quasi-neutrality solve (e.g. for its :meth:`quadratic_form`)."""
        return self._qn

    def perp_quadratic_form(self, a) -> float:
        r""":math:`\mathbf a^\top \mathbb G^\top \mathbb M^1_\perp \mathbb G\, \mathbf a`, i.e.
        :math:`\int |\nabla_\perp A_\parallel|^2 \textrm d \mathbf x` (collective)."""
        assert self._em, "perp_quadratic_form needs the electromagnetic version (a_par)."
        return self._ampere.perp_quadratic_form(a)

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

            # markers of all kinetic species
            for pusher in self._pushers:
                pusher.push_stage(dt, stage)

            if not self._em:
                continue
            # a^s, as in the kernels: a^s = a^s_0 + dt a_stage k + last * sum_stages dt b k
            self._a_s_acc.mul_iadd(dt * b[stage], self._dt_a_s)
            self._a_s0.copy(out=self._a_s)
            self._a_s.mul_iadd(dt * a_stage[stage], self._dt_a_s)
            if stage == n_stages - 1:
                self._a_s += self._a_s_acc
            self._a_s.update_ghost_regions()

        for pusher in self._pushers:
            pusher.finish_push()

        # pullback: potentials at t^{n+1}, then a^s <- a^s + a^h and p_par <- p_par - A^h / epsilon_s
        self.solve_potentials()
        self.pullback()

        if self._info and self._em:
            # M0-norm on all ranks (collective), printed on rank 0
            norm_h = xp.sqrt(self._a_h.inner(self.mass_ops.M0.dot(self._a_h, out=self._tmp0)))
            if self.rank == 0:
                logger.info(f"{self.__class__.__name__}: |a^h|_M0 before pullback = {norm_h}")
