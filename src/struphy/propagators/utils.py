"""Utilities shared by several propagators (called explicitly from the propagators, no mixin classes).

Operators of a velocity 2-form weighted with the total density :math:`\\rho = \\rho_0 + \\tilde \\rho` of the
perturbative models (density 3-form evolving in time), on the quadrature grid of the mass matrices
(:class:`HdivDensityOperators`, :class:`VelocityMass`, :func:`velocity_mass`); the Kronecker preconditioner of the
Schur complement of the sound wave steps (:class:`SoundWaveSchurPreconditioner`); the building blocks of
electromagnetic drift kinetics with the potentials :math:`\\phi` and :math:`A_\\parallel` (in mixed variables:
:class:`ParallelAmpereSolver`, :class:`ParallelGradientProjection`, :class:`MarkerParallelShift`; in both
formulations: :class:`MagneticPerturbationProjection`)."""

import logging

import cunumpy as xp
from feectools.linalg.basic import Vector
from feectools.linalg.solvers import inverse
from maybempi import MPI

from struphy.feec import preconditioner
from struphy.feec.kronecker_block import derivative_operator
from struphy.feec.mass import L2Projector, WeightedMassOperators
from struphy.feec.preconditioner import MassMatrixPreconditioner
from struphy.feec.psydac_derham import Derham
from struphy.geometry.base import Domain
from struphy.polar.basic import PolarVector

logger = logging.getLogger("struphy")


class HdivDensityOperators:
    r"""Operators of a velocity :math:`\mathbf u \in H(\textnormal{div})` (2-form coefficients) weighted with a density
    3-form :math:`\hat \rho^3 = \sum_{ijk} \rho_{ijk} \Lambda^3_{ijk}` that changes in time:

    * the mass matrix :attr:`M_rho` (:meth:`update_M_rho`),

      .. math::

          \mathbb M^2_\rho = \int \hat \rho^3 \, \vec{\boldsymbol\Lambda}^2 \, G \, \vec{\boldsymbol\Lambda}^2 \frac{1}{g}\,\textnormal d \boldsymbol \eta\,,

      i.e. :math:`\mathbf v^\top \mathbb M^2_\rho \mathbf u = \int \rho\, \mathbf v \cdot \mathbf u \,\textnormal d \mathbf x`
      (as :attr:`~struphy.feec.mass.WeightedMassOperators.M2n` for :math:`\rho = \rho_0`);
    * the linear form :meth:`kinetic_form` of the kinetic energy in :math:`V^3_h`,
      :math:`k(\mathbf u)_{ijk} = \int \Lambda^3_{ijk} |\mathbf u|^2 \frac{1}{\sqrt g}\,\textnormal d \mathbf x`, such that
      :math:`\boldsymbol \rho^\top k(\mathbf u) = \mathbf u^\top \mathbb M^2_\rho \mathbf u` (same quadrature), the
      derivative of the kinetic energy :math:`\frac 12 \int \rho |\mathbf u|^2` with respect to the density
      coefficients;
    * the antisymmetric matrix :attr:`W` of the vorticity force (:meth:`update_W`),
      :math:`\mathbf v^\top \mathbb W \mathbf u = \int \rho\, \mathbf v \cdot (\boldsymbol \omega \times \mathbf u)
      \,\textnormal d \mathbf x` for a vorticity 1-form :math:`\boldsymbol \omega`.

    :meth:`update_M_rho` also checks the sign of the density: the discrete transport of the density is not
    positivity preserving, and where :math:`\rho \leq 0` at a quadrature point, :math:`\mathbb M^2_\rho` is no longer
    positive definite (its solves can fail, and the kinetic energy is no longer a norm). The minimum of the (physical)
    density at the quadrature points is :attr:`min_density`; a warning is logged when it becomes non-positive.

    Parameters
    ----------
    derham : Derham
        Discrete de Rham sequence.
    domain : Domain
        Mapping.
    mass_ops : WeightedMassOperators
        Weighted mass operators, used to create the weighted mass matrices.
    """

    def __init__(self, derham: Derham, domain: Domain, mass_ops: WeightedMassOperators):
        self._derham = derham
        grid = [grid_1d.flatten() for grid_1d in derham.V0splines.quad_grid_pts[0]]
        spans, bn, bd = derham.prepare_eval_tp_fixed(grid)
        self._spans = spans
        self._bases3 = bd
        self._bases2 = [tuple(bn[d] if d == c else bd[d] for d in range(3)) for c in range(3)]
        self._bases1 = [tuple(bd[d] if d == c else bn[d] for d in range(3)) for c in range(3)]

        sqrt_g = xp.abs(domain.jacobian_det(*grid))
        # push-forward of two 2-forms: G / g; of a 1-form and the cross product of two 2-forms: G^{-1} / sqrt(g)
        self._G_g = domain.metric(*grid) / sqrt_g**2
        self._Ginv_sqrt_g = domain.metric_inv(*grid) / sqrt_g
        self._inv_sqrt_g = 1.0 / sqrt_g

        shape = tuple(len(g) for g in grid)
        self._rho = xp.zeros(shape, dtype=float)
        self._u = [xp.zeros(shape, dtype=float) for _ in range(3)]
        self._omega = [xp.zeros(shape, dtype=float) for _ in range(3)]
        self._a = [xp.zeros(shape, dtype=float) for _ in range(3)]
        self._f = xp.zeros(shape, dtype=float)
        self._tmp = xp.zeros(shape, dtype=float)
        self._weights_M_rho = [[xp.zeros(shape, dtype=float) for _ in range(3)] for _ in range(3)]
        self._weights_W = [[xp.zeros(shape, dtype=float) for _ in range(3)] for _ in range(3)]

        self._rho_spline = derham.create_spline_function("rho_density_weighted", "L2")
        self._u_spline = derham.create_spline_function("u_density_weighted", "Hdiv")
        self._omega_spline = derham.create_spline_function("omega_density_weighted", "Hcurl")

        self._M_rho = mass_ops.create_weighted_mass("Hdiv", "Hdiv")
        self._W = mass_ops.create_weighted_mass("Hdiv", "Hdiv")
        self._get_dofs_V3 = L2Projector("L2", mass_ops).get_dofs

        self._min_density = None
        self._warned_non_positive = False

    @property
    def M_rho(self):
        r"""Density-weighted mass matrix :math:`\mathbb M^2_\rho` (assembled by :meth:`update_M_rho`)."""
        return self._M_rho

    @property
    def W(self):
        r"""Antisymmetric matrix of the vorticity force (assembled by :meth:`update_W`)."""
        return self._W

    def _eval_rho(self, rho: Vector):
        self._rho_spline.vector = rho
        return self._rho_spline.eval_tp_fixed_loc(self._spans, self._bases3, out=self._rho)

    @property
    def min_density(self) -> float:
        """Minimum of the physical density at the quadrature points (all MPI ranks) at the last :meth:`update_M_rho`."""
        return self._min_density

    def _check_density(self, rho_values):
        """Global minimum of the physical density rho^3 / sqrt(g) at the quadrature points, with a warning when it becomes
        non-positive (once, until it is positive again). Collective: call on all ranks."""
        self._tmp[:] = rho_values
        self._tmp *= self._inv_sqrt_g
        min_density = float(xp.min(self._tmp)) if self._tmp.size > 0 else float("inf")
        comm = MPI.COMM_WORLD
        if comm.Get_size() > 1:
            min_density = comm.allreduce(min_density, op=MPI.MIN)
        self._min_density = min_density
        if min_density <= 0.0:
            if not self._warned_non_positive and comm.Get_rank() == 0:
                logger.warning(
                    f"Total density rho0 + rho~ non-positive at quadrature points (minimum {min_density:.3e}): the "
                    "density-weighted mass matrix is not positive definite. The density transport is not positivity "
                    "preserving; reduce the time step or the amplitude, or refine the grid."
                )
            self._warned_non_positive = True
        else:
            self._warned_non_positive = False

    def update_M_rho(self, rho: Vector):
        r"""Assemble :attr:`M_rho` for the density 3-form with the coefficients ``rho`` (total density), and check its sign
        (:attr:`min_density`)."""
        rho_values = self._eval_rho(rho)
        self._check_density(rho_values)
        for i in range(3):
            for j in range(3):
                self._weights_M_rho[i][j][:] = rho_values
                self._weights_M_rho[i][j] *= self._G_g[i, j]
        self._M_rho.assemble(self._weights_M_rho)

    def kinetic_form(self, u: Vector, out: Vector) -> Vector:
        r"""The linear form :math:`k(\mathbf u)` in :math:`V^3_h` (see class docstring), written to ``out``."""
        self._u_spline.vector = u
        u_values = self._u_spline.eval_tp_fixed_loc(self._spans, self._bases2, out=self._u)
        # |u|^2 sqrt(g) = u^T G u / sqrt(g): the 3-form geometric weight 1/sqrt(g) of get_dofs gives u^T G u / g
        self._f *= 0.0
        for i in range(3):
            for j in range(3):
                self._tmp[:] = u_values[i]
                self._tmp *= self._G_g[i, j]
                self._tmp *= u_values[j]
                self._f += self._tmp
        self._f /= self._inv_sqrt_g
        return self._get_dofs_V3(self._f, dofs=out)

    def update_W(self, rho: Vector, omega: Vector):
        r"""Assemble :attr:`W` for the density 3-form ``rho`` and the vorticity 1-form ``omega``: with
        :math:`\mathbf a = \hat\rho^3 G^{-1} \hat{\boldsymbol\omega}^1 / \sqrt g`, the weight of
        :math:`\hat v_i \hat u_j` is :math:`\epsilon_{ikj} a_k` (:math:`\hat{\mathbf v} \cdot (\mathbf a \times \hat{\mathbf u})`)."""
        rho_values = self._eval_rho(rho)
        self._omega_spline.vector = omega
        omega_values = self._omega_spline.eval_tp_fixed_loc(self._spans, self._bases1, out=self._omega)
        for k in range(3):
            self._a[k] *= 0.0
            for m in range(3):
                self._tmp[:] = omega_values[m]
                self._tmp *= self._Ginv_sqrt_g[k, m]
                self._a[k] += self._tmp
            self._a[k] *= rho_values
        a0, a1, a2 = self._a
        w = self._weights_W
        for i in range(3):
            w[i][i][:] = 0.0
        w[0][1][:] = -a2
        w[0][2][:] = a1
        w[1][0][:] = a2
        w[1][2][:] = -a0
        w[2][0][:] = -a1
        w[2][1][:] = a0
        self._W.assemble(self._weights_W)


class VelocityMass:
    r"""Mass matrix of a velocity 2-form for the linear and perturbative models: :math:`\mathbb M^2_{\rho_0}`
    (:attr:`~struphy.feec.mass.WeightedMassOperators.M2n`) without a density variable, or the mass matrix
    :math:`\mathbb M^2_\rho` of the total density :math:`\rho = \rho_0 + \tilde \rho` (coefficients
    ``projected_equil.n3`` plus those of the density perturbation ``rho_field``), assembled by :meth:`update`.

    Parameters
    ----------
    derham : Derham
        Discrete de Rham sequence.
    domain : Domain
        Mapping.
    mass_ops : WeightedMassOperators
        Weighted mass operators.
    projected_equil : ProjectedFluidEquilibrium
        Projected equilibrium, for the coefficients of the equilibrium density 3-form.
    rho_field : FEECVariable, optional
        Density perturbation (``"L2"`` space, not updated); None for :math:`\mathbb M^2_{\rho_0}`.
    """

    def __init__(
        self, derham: Derham, domain: Domain, mass_ops: WeightedMassOperators, projected_equil, rho_field=None
    ):
        self._rho_field = rho_field
        if rho_field is None:
            self._M_rho = mass_ops.M2n
        else:
            self._ops = HdivDensityOperators(derham, domain, mass_ops)
            self._M_rho = self._ops.M_rho
            self._n3 = projected_equil.n3
            self._rho = self._n3.space.zeros()
            self.update()

    @property
    def M_rho(self):
        """The mass matrix (the same object after every :meth:`update`)."""
        return self._M_rho

    @property
    def weighted(self) -> bool:
        """Whether the mass matrix is weighted with the total density (``rho_field`` given)."""
        return self._rho_field is not None

    def update(self):
        """Assemble the mass matrix for the current density (nothing without ``rho_field``)."""
        if self._rho_field is None:
            return
        self._n3.copy(out=self._rho)
        self._rho += self._rho_field.spline.vector
        self._ops.update_M_rho(self._rho)


def check_removed_kernel_options(options):
    """Raise a clear error if the removed SPH options ``kernel_type`` or ``kernel_width`` are set in the options of
    an SPH propagator. The smoothing kernel is set per species with
    :class:`~struphy.particles.parameters.SPHParameters`.

    Parameters
    ----------
    options : OptionsBase
        Options of an SPH propagator with the (removed) fields ``kernel_type`` and ``kernel_width``.
    """
    for name in ("kernel_type", "kernel_width"):
        if getattr(options, name) is not None:
            raise ValueError(
                f"The option '{name}' of {type(options).__qualname__} was removed: the SPH smoothing kernel is now "
                "radial in physical space and set per species, e.g. "
                "species.set_markers(..., sph_params=SPHParameters(kernel='gaussian', kernel_width=None)), "
                "see struphy.SPHParameters."
            )


def warn_deprecated_model_option(options):
    """Warn if the deprecated option ``model`` is set in the options of a variational propagator. The variant is a
    constructor argument of the propagator now, fixed by the model (:func:`check_deprecated_model_option` checks that
    both agree).

    Parameters
    ----------
    options : OptionsBase
        Options of a variational propagator with the (deprecated) field ``model``.
    """
    if options.model is not None:
        logger.warning(
            f"The option 'model' of {type(options).__qualname__} is deprecated and ignored: the variant "
            f"model='{options.model}' is set by the model (constructor argument of the propagator)."
        )


def check_deprecated_model_option(propagator):
    """Raise an error if the deprecated option ``model`` of a variational propagator (e.g. from an old parameter
    file or old run metadata) differs from the variant the model passed to the propagator's constructor.

    Parameters
    ----------
    propagator : Propagator
        A variational propagator with the attribute ``model`` and the (deprecated) option ``model``.
    """
    old = propagator.options.model
    if old is not None and old != propagator.model:
        raise ValueError(
            f"{type(propagator).__name__}.Options(model='{old}') does not match the variant model='{propagator.model}' "
            "of the model. The option 'model' is deprecated: the variant is set by the model; remove it from the "
            "options."
        )


def velocity_mass(propagator, u_space: str, rho_field=None):
    r"""Mass matrix of the inertia of a velocity :math:`\tilde{\mathbf U}` in ``u_space``, for the propagators of the
    linear and perturbative models: :math:`\mathbb M^{\alpha}_{\rho_0}` (``mass_ops.M{alpha}n``), or the mass matrix
    :math:`\mathbb M^2_\rho` of the total density :math:`\rho = \rho_0 + \tilde \rho` if ``rho_field`` is given
    (only for ``u_space="Hdiv"``).

    Parameters
    ----------
    propagator : Propagator
        The propagator (for ``derham``, ``domain``, ``mass_ops`` and ``projected_equil``).
    u_space : str
        Space of the velocity, ``"Hcurl"``, ``"Hdiv"`` or ``"H1vec"``.
    rho_field : FEECVariable, optional
        Density perturbation (``"L2"`` space, not updated by the propagator).

    Returns
    -------
    vel_mass : VelocityMass | None
        For ``u_space="Hdiv"``; call its :meth:`VelocityMass.update` at the beginning of each step (no-op without
        ``rho_field``). None for the other spaces.
    M : WeightedMassOperator
        The mass matrix (the same object after each update).
    """
    assert rho_field is None or u_space == "Hdiv", 'rho_field (total-density inertia) needs u_space="Hdiv".'
    if u_space != "Hdiv":
        return None, getattr(propagator.mass_ops, "M" + propagator.derham.space_to_form[u_space] + "n")
    vel_mass = VelocityMass(
        propagator.derham,
        propagator.domain,
        propagator.mass_ops,
        propagator.projected_equil if rho_field is not None else None,
        rho_field=rho_field,
    )
    return vel_mass, vel_mass.M_rho


def extracted_ones(derham: Derham, form: str) -> Vector:
    """The vector of ones in the tensor-product space of the ``form`` (``"0"``, ``"1"``, ``"2"``, ``"3"`` or ``"v"``),
    mapped by the extraction operator, i.e. a vector of the coefficient space of the variables (polar with polar
    splines). Used for density averages such as ``ones^T A ones / ones^T M ones`` (e.g. the reference density of a
    stiffness preconditioner). With polar splines it is not the coefficient vector of a constant (the polar
    coefficients near the pole are sums over the angle), so such an average weights the region near the axis more;
    it is exact for a uniform density."""
    extraction = derham.extraction_ops[form]
    ones = extraction.domain.zeros()
    for block in getattr(ones, "blocks", (ones,)):
        block._data[:] = 1.0
    return extraction.dot(ones)


class SoundWaveSchurPreconditioner:
    r"""Kronecker (fast diagonalization) preconditioner of the Schur complement of the implicit sound wave steps
    (:class:`~struphy.propagators.sound_wave_linear.SoundWaveLinear`,
    :class:`~struphy.propagators.sound_wave_linear_with_q.SoundWaveLinearWithQ`),

    .. math::

        S \approx \mathbb M^2_{\rho_0} + \frac{\gamma \Delta t^2}{4} \mathbb D^\top \mathbb M^3_{p_0} \mathbb D\,,

    with the pressure-weighted mass matrix :math:`\mathbb M^3_{p_0}` (:attr:`~struphy.feec.mass.WeightedMassOperators.M3p`)
    in place of :math:`\mathbb M^3 (\mathbb M^3_{1/p_0})^{-1} \mathbb M^3` (variable :math:`p`) or
    :math:`\mathbb M^3_{q_0} (\mathbb M^3)^{-1} \mathbb M^3_{q_0}` (variable :math:`q = \sqrt p`):
    :class:`~struphy.feec.preconditioner.StiffnessPreconditioner` for the divergence with tensor-product splines,
    :class:`~struphy.feec.preconditioner.PolarKroneckerBlockPreconditioner` with polar splines. It is rebuilt when the
    time step size changes. With tensor-product splines, the correction on the kernel of :math:`\mathbb D`
    (``kernel_correction``) pays off where the stiffness term dominates (high beta, large time steps) and costs where the
    mass term does (low beta); with ``kernel_correction="auto"``, for each new time step size the first solve is made
    without and the second with the correction, and the preconditioner with fewer iterations is kept (an unconverged
    solve loses; ties go to the cheaper one without).

    Parameters
    ----------
    derham : Derham
        Discrete de Rham sequence.

    mass_ops : WeightedMassOperators
        Weighted mass operators (with ``M2n`` and ``M3p``).

    gamma : float
        Adiabatic index.

    kernel_correction : bool | str
        ``True``, ``False`` or ``"auto"`` (tensor-product splines only).

    name : str
        Name of the propagator, for the log message of the trial.
    """

    def __init__(self, derham: Derham, mass_ops: WeightedMassOperators, gamma: float, kernel_correction, name: str):
        self._derham = derham
        self._mass_ops = mass_ops
        self._gamma = gamma
        self._kernel_correction = kernel_correction
        self._name = name
        self.dt = None
        # trial of the kernel correction ("auto"): {kernel_correction: (preconditioner, iterations or None)}
        self.trial = None
        self.kernel_correction_active = None

    def build(self, dt: float, kernel_correction: bool = False):
        """The preconditioner for the time step ``dt`` (with tensor-product splines with or without the kernel
        correction)."""
        mid = (self._gamma * dt**2 / 4) * self._mass_ops.M3p
        if self._derham.polar_splines:
            return preconditioner.PolarKroneckerBlockPreconditioner(
                self._mass_ops, [(derivative_operator(self._derham, "div"), mid)], stab="M2n", sigma=1.0
            )
        return preconditioner.StiffnessPreconditioner(
            self._mass_ops, "div", sigma=1.0, mid=mid, stab="M2n", kernel_correction=kernel_correction
        )

    def update(self, schur_solver, dt: float):
        """Set the preconditioner of ``schur_solver`` for the time step ``dt`` (before the solve)."""
        trial = self._kernel_correction == "auto" and not self._derham.polar_splines
        if dt != self.dt:
            self.dt = dt
            self.kernel_correction_active = False if trial else self._kernel_correction is True
            pc = self.build(dt, self.kernel_correction_active)
            self.trial = {False: (pc, None)} if trial else None
            schur_solver.precond = pc
        elif self.trial is not None and self.trial[False][1] is not None and True not in self.trial:
            # the second solve with this dt: with the kernel correction
            self.trial[True] = (self.build(dt, True), None)
            self.kernel_correction_active = True
            schur_solver.precond = self.trial[True][0]

    def record(self, schur_solver, info: dict):
        """Record the iterations of a solve (after it) during a trial; after both, keep the faster preconditioner."""
        if self.trial is None:
            return
        pc, _ = self.trial[self.kernel_correction_active]
        # a solve that did not converge loses the trial
        self.trial[self.kernel_correction_active] = (pc, info["niter"] if info["success"] else float("inf"))
        if len(self.trial) == 2:
            best = self.trial[True][1] < self.trial[False][1]
            schur_solver.precond = self.trial[best][0]
            logger.info(
                f"{self._name} (dt = {self.dt}): kernel correction {'on' if best else 'off'} "
                f"({self.trial[True][1]} iterations with, {self.trial[False][1]} without)"
            )
            self.kernel_correction_active = best
            self.trial = None


# ---------------------------------------------------------------------------------------------------------------------
# Electromagnetic drift kinetics with the potentials phi and A_par: the parallel Ampere law for A^h, the projection
# of b0 . grad phi and the marker shift (mixed variables with pullback, DriftKineticPullbackRK4), and the magnetic
# perturbation grad A_par x b0 (also DriftKineticParallelImplicit)
# ---------------------------------------------------------------------------------------------------------------------


class ParallelAmpereSolver:
    r"""Solve of the parallel Ampère law for the Hamiltonian part :math:`A^h_\parallel` in the mixed-variable
    formulation,

    .. math::

        \left( \mathbb G^\top \mathbb M^1_\perp \mathbb G + K \mathbb M^0_{n_0} \right) (\mathbf a^s + \mathbf a^h)
        = K \mathbb M^0_{n_0} \mathbf a^s + \sigma \sum_s c_s \sum_p w_p p_{\parallel,p} \Lambda^0(\boldsymbol \eta_p)\,,

    i.e. :math:`(\mathbb G^\top \mathbb M^1_\perp \mathbb G + K \mathbb M^0_{n_0})\, \mathbf a^h = \sigma \sum_s c_s
    \mathbf j_s - \mathbb G^\top \mathbb M^1_\perp \mathbb G\, \mathbf a^s`, with :attr:`~struphy.feec.mass.WeightedMassOperators.M1perp`
    and :attr:`~struphy.feec.mass.WeightedMassOperators.M0ad`, solved with
    :class:`~struphy.propagators.implicit_diffusion.ImplicitDiffusion` (variable :math:`\mathbf a^s` before the solve,
    :math:`\mathbf a^s + \mathbf a^h` after it; no neutralizing background for the current sources). Call it from
    :meth:`~struphy.propagators.base.Propagator.allocate` (it uses the class attributes of
    :class:`~struphy.propagators.base.Propagator`).

    Parameters
    ----------
    j_par : list of ParticlesToGrid
        Parallel current deposits (:math:`w_p p_{\parallel,p}`) of the species.
    j_coeffs : list of float
        Coefficients :math:`c_s` of the currents.
    skin : float
        Skin coefficient :math:`K > 0`.
    sigma : float
        Coefficient :math:`\sigma` of the currents.
    precond : LiteralOptions.OptsDiffusionPrecond
        Preconditioner of the solve (pcg).
    solver_params : SolverParameters
        Solver parameters.
    filter_params : FilterParameters, optional
        Filter of the current deposits (e.g. ``use_filter="fourier_mask"``); None: no filter.
    """

    def __init__(
        self, j_par: list, j_coeffs: list, skin: float, sigma: float, precond, solver_params, filter_params=None
    ):
        from struphy.models.variables import FEECVariable
        from struphy.propagators.base import Propagator
        from struphy.propagators.implicit_diffusion import ImplicitDiffusion

        assert skin > 0.0, f"The skin coefficient must be positive, got {skin}."
        derham = Propagator.derham
        self._derham = derham
        self._mass_ops = Propagator.mass_ops
        self._a_tot = FEECVariable(space="H1")
        self._a_tot.allocate(derham, domain=Propagator.domain)
        self._ampere = ImplicitDiffusion(rho=j_par, rho_coeffs=j_coeffs, neutralizing_background=False)
        self._ampere.options = ImplicitDiffusion.Options(
            sigma_1=skin,
            sigma_2=skin,
            sigma_3=sigma,
            divide_by_dt=False,
            stab_mat="M0ad",
            diffusion_mat="M1perp",
            precond=precond,
            solver_params=solver_params,
            filter_params=(
                None
                if filter_params is None or filter_params.use_filter is None
                else {src.pic_variable: filter_params for src in j_par}
            ),
        )
        self._ampere.variables.phi = self._a_tot
        self._ampere.allocate()
        self._tmp1 = derham.grad.codomain.zeros()

    def kernels(self) -> tuple:
        """The kernels of the current deposits (for :meth:`~struphy.propagators.base.Propagator.kernels`)."""
        return self._ampere.kernels()

    @property
    def solver_info(self) -> dict:
        """Info of the last linear solve."""
        return self._ampere._solver._info

    def solve(self, a_s, out):
        r"""Return :math:`\mathbf a^h` (in ``out``) for the current markers and :math:`\mathbf a^s` (collective)."""
        vec = self._a_tot.spline.vector
        a_s.copy(out=vec)
        vec.update_ghost_regions()
        self._ampere(1.0)
        vec.copy(out=out)
        out -= a_s
        out.update_ghost_regions()
        return out

    def perp_quadratic_form(self, a) -> float:
        r""":math:`\mathbf a^\top \mathbb G^\top \mathbb M^1_\perp \mathbb G\, \mathbf a`, i.e.
        :math:`\int |\nabla_\perp A_\parallel|^2 \textrm d \mathbf x` (collective)."""
        grad_a = self._derham.grad.dot(a, out=self._tmp1)
        return grad_a.inner(self._mass_ops.M1perp.dot(grad_a))


class ParallelGradientProjection:
    r"""L2 projection of :math:`\mathbf b_0 \cdot \nabla \phi` into :math:`V^0_h`,

    .. math::

        \mathbb M^0\, \mathbf x = \mathbb M^{01}_{\mathbf b_0} \mathbb G\, \boldsymbol \phi\,,

    with the mixed mass matrix :math:`\mathbb M^{01}_{\mathbf b_0}` (rows :math:`V^0_h`, columns :math:`V^1_h`) of
    the weight :math:`\sqrt g\, \hat{\mathbf b}_0` (contravariant components, i.e. the 2-form of :math:`\mathbf b_0`),
    solved with pcg and the mass-matrix preconditioner.

    Parameters
    ----------
    derham : Derham
        Discrete de Rham sequence.
    mass_ops : WeightedMassOperators
        Weighted mass operators (with the MHD equilibrium).
    solver_params : SolverParameters
        Solver parameters of the mass-matrix solve.
    """

    def __init__(self, derham: Derham, mass_ops: WeightedMassOperators, solver_params):
        eq = mass_ops.eq_mhd
        self._derham = derham
        self._M01b = mass_ops.create_weighted_mass(
            "Hcurl",
            "H1",
            weights=[[eq.unit_b2_1, eq.unit_b2_2, eq.unit_b2_3]],
            name="M01b0",
            assemble=True,
        )
        self._M0_inv = inverse(
            mass_ops.M0,
            "pcg",
            pc=MassMatrixPreconditioner(mass_ops.M0),
            tol=solver_params.tol,
            maxiter=solver_params.maxiter,
            verbose=solver_params.verbose,
            recycle=solver_params.recycle,
        )
        self._tmp0 = mass_ops.M0.codomain.zeros()
        self._tmp1 = derham.grad.codomain.zeros()

    def dot(self, phi, out):
        r"""Return the coefficients of the projection of :math:`\mathbf b_0 \cdot \nabla \phi` (in ``out``)."""
        grad_phi = self._derham.grad.dot(phi, out=self._tmp1)
        rhs = self._M01b.dot(grad_phi, out=self._tmp0)
        self._M0_inv.solve(rhs, out=out)
        out.update_ghost_regions()
        return out


class MagneticPerturbationProjection:
    r"""L2 projection of the magnetic perturbation :math:`\delta \mathbf B = \nabla A_\parallel \times \mathbf b_0`
    into :math:`V^2_h`,

    .. math::

        \mathbb M^2\, \mathbf b = -\mathbb M^{21}_{\mathbf b_0}\, \mathbb G\, \mathbf a\,,

    where the 2-form of :math:`\nabla A_\parallel \times \mathbf b_0` is the cross product
    :math:`\hat \nabla \hat A_\parallel \times \hat{\mathbf b}^1_0` of the 1-form components, and
    :math:`\mathbb M^{21}_{\mathbf b_0}` (rows :math:`V^2_h`, columns :math:`V^1_h`) has the weight
    :math:`G\, \mathcal R(\hat{\mathbf b}^1_0) / \sqrt g` with the rotation matrix :math:`\mathcal R(\mathbf c)
    \mathbf v = \mathbf c \times \mathbf v`. It is the perturbation ``b_tilde`` (a 2-form) of the guiding-center
    pushers; :math:`\mathbf b_0 \cdot \delta \mathbf B = 0` up to the projection error.

    Parameters
    ----------
    derham : Derham
        Discrete de Rham sequence.
    mass_ops : WeightedMassOperators
        Weighted mass operators (with the MHD equilibrium).
    solver_params : SolverParameters
        Solver parameters of the mass-matrix solve.
    """

    def __init__(self, derham: Derham, mass_ops: WeightedMassOperators, solver_params):
        from struphy.feec.utilities import LocalRotationMatrix

        eq = mass_ops.eq_mhd
        self._derham = derham
        rot_b = LocalRotationMatrix(eq.unit_b1_1, eq.unit_b1_2, eq.unit_b1_3)
        self._M21b = mass_ops.create_weighted_mass(
            "Hcurl",
            "Hdiv",
            weights=("G", rot_b, "1/sqrt_g"),
            name="M21b0",
            assemble=True,
        )
        self._M2_inv = inverse(
            mass_ops.M2,
            "pcg",
            pc=MassMatrixPreconditioner(mass_ops.M2),
            tol=solver_params.tol,
            maxiter=solver_params.maxiter,
            verbose=solver_params.verbose,
            recycle=solver_params.recycle,
        )
        self._tmp1 = derham.grad.codomain.zeros()
        self._tmp2 = mass_ops.M2.codomain.zeros()

    def dot(self, a, out):
        r"""Return the coefficients of the projection of :math:`\nabla A_\parallel \times \mathbf b_0` (in ``out``)."""
        grad_a = self._derham.grad.dot(a, out=self._tmp1)
        rhs = self._M21b.dot(grad_a, out=self._tmp2)
        rhs *= -1.0
        self._M2_inv.solve(rhs, out=out)
        out.update_ghost_regions()
        return out


class MarkerParallelShift:
    r"""Shift of the parallel velocity coordinate of guiding-center markers by a potential :math:`c \in V^0_h` and,
    optionally, by the parallel component of a 1-form :math:`\mathbf g \in V^1_h` over a time step :math:`\Delta t`,

    .. math::

        p_{\parallel,p} \leftarrow p_{\parallel,p} - \frac{1}{\varepsilon_s} \left[ c(\boldsymbol \eta_p)
        + \Delta t\, \mathbf b_0 \cdot \mathbf g(\boldsymbol \eta_p) \right]\,,

    for each species :math:`s` (kernel :func:`~struphy.pic.pushing.kernels.push_gc_pullback.push_gc_pullback_kernels.push_gc_pullback`),
    followed by the update of the control-variate weights. With :math:`c = A^h_\parallel` (and no :math:`\mathbf g`)
    it is the pullback of the mixed variable :math:`p_\parallel = v_\parallel + A^h_\parallel/\varepsilon_s`; with
    :math:`c = \Delta A^s_\parallel` it is the parallel acceleration :math:`\dot p_\parallel = -\partial_t
    A^s_\parallel / \varepsilon_s` of a step of :math:`A^s_\parallel` at fixed positions; with :math:`\mathbf g =
    \nabla \phi` it adds the pointwise parallel electric force.

    Parameters
    ----------
    species : list of PICVariable
        Guiding-center species (``Particles5D``).
    derham : Derham
        Discrete de Rham sequence.
    args_domain : DomainArguments
        Arguments of the mapping.
    projected_equil : ProjectedFluidEquilibrium
        Projected equilibrium (for the tensor-product coefficients of :math:`\hat{\mathbf b}^2_0`).
    """

    def __init__(self, species: list, derham: Derham, args_domain, projected_equil):
        from struphy.pic.pushing.kernels.push_gc_pullback import push_gc_pullback
        from struphy.pic.pushing.pusher import Pusher

        self._species = species
        self._E0T = derham.extraction_ops["0"].transpose()
        self._E1T = derham.extraction_ops["1"].transpose()
        self._c_tp = derham.V0.zeros()
        self._g_tp = derham.V1.zeros()
        self._unit_b2_tp = projected_equil.tp.unit_b2
        self._pushers = [
            Pusher(
                var.particles,
                push_gc_pullback,
                (
                    derham.args_derham,
                    var.species.equation_params.epsilon,
                    self._c_tp._data,
                    self._g_tp[0]._data,
                    self._g_tp[1]._data,
                    self._g_tp[2]._data,
                    self._unit_b2_tp[0]._data,
                    self._unit_b2_tp[1]._data,
                    self._unit_b2_tp[2]._data,
                ),
                args_domain,
                alpha_in_kernel=1.0,
                pushes_eta=False,
            )
            for var in species
        ]

    def kernels(self) -> tuple:
        """The kernels of the pushers (for :meth:`~struphy.propagators.base.Propagator.kernels`)."""
        return tuple(k for pusher in self._pushers for k in pusher.kernels())

    def __call__(self, c, g=None, dt: float = 0.0):
        """Shift the markers of all species by the potential with the coefficients ``c`` and, if ``g`` is given, by
        ``dt`` times the parallel component of the 1-form with the coefficients ``g`` (collective)."""
        self._E0T.dot(c, out=self._c_tp)
        self._c_tp.update_ghost_regions()
        if g is None:
            dt = 0.0
        else:
            self._E1T.dot(g, out=self._g_tp)
            self._g_tp.update_ghost_regions()
        for pusher in self._pushers:
            pusher(dt)
        for var in self._species:
            if var.particles.control_variate:
                var.particles.update_weights()
