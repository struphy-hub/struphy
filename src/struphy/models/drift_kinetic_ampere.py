from struphy import BaseUnits
from struphy.models.guiding_center import GuidingCenter
from struphy.models.scalars import FunctionScalarFEEC
from struphy.models.species import FieldSpecies
from struphy.models.variables import FEECVariable
from struphy.pic.accumulation.kernels.gc_density_0form import gc_density_0form
from struphy.pic.accumulation.particles_to_grid import ParticlesToGrid
from struphy.propagators.drift_kinetic_maxwell_coupling import DriftKineticMaxwellCoupling
from struphy.propagators.gyrokinetic_poisson_solve import GyrokineticPoissonSolve


class DriftKineticAmpere(GuidingCenter):
    r"""Electrostatic drift-kinetic equation for one guiding-center species coupled to Ampère's law in weak gradient
    form (the time derivative of quasi-neutrality), in the thermal normalization, with an implicit (or explicit),
    energy conserving field-particle coupling that also holds in the quasi-neutral limit.

    The electric field :math:`\mathbf E = -\nabla \phi` evolves by Ampère's law with the guiding-center current and
    the (linearized) polarization current, tested with gradients: this is the time derivative of the quasi-neutrality
    equation of :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies` (charge continuity), not the
    quasi-neutrality equation itself. The potential at :math:`t = 0` solves quasi-neutrality. Extends
    :class:`~struphy.models.GuidingCenter` by the electrostatic field; :class:`~struphy.models.DriftKineticMaxwell`
    extends it by the magnetic perturbation (curl of :math:`\tilde{\mathbf B}` in Ampère's law, Faraday's law), with
    the same coupling propagator.

    Parameters
    ----------
    base_units: BaseUnits
        Base units for normalization (default: ``BaseUnits(kBT=1.0)``; the thermal energy defines the velocity unit).
    charge_number: int
        Charge number (in units of the positive elementary charge) of the species (default: 1)
    mass_number: float
        Mass number (in units of Proton mass) of the species (default: 1.0)
    epsilon: float, optional
        Normalized cyclotron period: 1 / (cyclotron frequency × time unit). If None, computed from units and charge/mass
        numbers.
    lam: float, optional
        Cyclotron frequency × length unit / speed of light. If None, computed from units and charge/mass numbers.
    kappa: float, optional
        Plasma frequency × length unit / speed of light. If None, computed from units and charge/mass numbers. The
        electrostatic dynamics do not depend on it (the polarization :math:`\varepsilon^2 \kappa^2` and the current
        :math:`\varepsilon \kappa^2` scale alike).
    """

    ## additional species

    class EMFields(FieldSpecies):
        def __init__(self):
            self.e_field = FEECVariable(space="Hcurl")
            self.phi = FEECVariable(space="H1")
            self.init_variables()

    ## additional propagators

    class Propagators(GuidingCenter.Propagators):
        """Propagators of :class:`~struphy.models.GuidingCenter` plus ``coupling`` (Ampère's law, currents and the
        parallel electric force in one step; electrostatic version without magnetic perturbation).

        Parameters
        ----------
        adiabatic_electrons : bool
            Adiabatic electron response in Ampère's law (see :class:`~struphy.models.DriftKineticAmpereAdiabatic`).
        **kwargs
            Passed to :class:`GuidingCenter.Propagators <struphy.models.GuidingCenter.Propagators>`.
        """

        splitting_order = ("coupling", "push_parallel", "push_bxe")

        def __init__(self, adiabatic_electrons: bool = False, **kwargs):
            super().__init__(**kwargs)
            self.coupling = DriftKineticMaxwellCoupling(adiabatic_electrons=adiabatic_electrons)

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    em_fields: EMFields
    propagators: Propagators

    ## abstract methods

    def __init__(
        self,
        base_units: BaseUnits = BaseUnits(kBT=1.0),
        charge_number: int = 1,
        mass_number: float = 1.0,
        epsilon: float = None,
        lam: float = None,
        kappa: float = None,
    ):
        # 0. store input parameters
        self._store_params(locals())

        # 1.-5. see GuidingCenter
        super().__init__(base_units, charge_number, mass_number, epsilon)

    def _create_species(self):
        """:meta private:"""
        self.em_fields = self.EMFields()
        super()._create_species()

    def _propagator_args(self):
        """:meta private:"""
        # the pushers of GuidingCenter with e_field in the E* x b drift; the parallel electric force is applied by the
        # coupling step only (push_parallel gets no phi, no e_field)
        return {**super()._propagator_args(), "e_field": self.em_fields.e_field}

    def _link_propagator_variables(self):
        """:meta private:"""
        super()._link_propagator_variables()
        self.propagators.coupling.variables.e = self.em_fields.e_field
        self.propagators.coupling.variables.phi = self.em_fields.phi
        self.propagators.coupling.variables.ions = self.kinetic_ions.var

    def _create_scalars(self):
        """The parts of the energy conserved by the coupling step (with the coefficients of the propagator, known
        after its allocation).

        :meta private:
        """
        scalars = super()._create_scalars()
        # the particle energy of the coupling step contains the magnetic-moment energy: it replaces en_f and en_mu
        scalars.pop("en_mu")
        scalars.pop("en_tot")
        coupling = self.propagators.coupling
        en_E = FunctionScalarFEEC(lambda: coupling.energies()[0])
        scalars["en_f"] = FunctionScalarFEEC(lambda: coupling.energies()[2])
        return {"en_E": en_E, **scalars, "en_tot": en_E + scalars["en_f"]}

    @property
    def velocity_scale(self):
        return "thermal"

    # initial quasi-neutrality: the deposits, their coefficients and the adiabatic term (hooks of the children)

    def _initial_qn_sources(self) -> tuple[list, list]:
        """Charge deposits and their coefficients (charge numbers over the ions, divided by the polarization factor)
        of the initial quasi-neutrality solve.

        :meta private:
        """
        return [ParticlesToGrid(self.kinetic_ions.var, "H1", gc_density_0form)], [1.0]

    @property
    def adiabatic_electrons(self) -> bool:
        """Adiabatic electron response (in Ampère's law and in the initial quasi-neutrality solve)."""
        return False

    def post_allocate(self):
        """Check that the parallel electric force is applied only once (by the coupling step), then the initial
        potential from the quasi-neutrality equation with the polarization of the coupling step (``alpha_par``),
        and :math:`\\mathbf E = -\\nabla \\phi`: Ampère's law in weak gradient form conserves the quasi-neutrality
        residual (charge continuity), so the initial state must satisfy it. An initial ``e_field`` or ``phi`` of the
        parameter file is replaced. The field filter of the coupling step (``filter_params``) is applied to the
        charge deposits (not to the neutralizing background of full-f deposits), which removes their noise in the
        filtered modes; the coupling step projects the initial potential and field onto the range of the filter in
        its first ``prepare_time_step``. With kinetic electrons and ``alpha_par=0`` the quasi-neutrality operator is
        singular for the potentials that vary only along :math:`\\mathbf b_0` (:math:`k_\\perp = 0`): there the
        marker noise of the deposits has no solution and the solver stalls, unless a filter
        (``use_filter="fourier_mask"`` with ``k_perp_min``, slab with uniform :math:`\\mathbf B_0`) removes these
        modes (with backgrounds that are quasi-neutral or constant along :math:`\\mathbf b_0`).

        :meta private:
        """
        push_parallel = self.propagators.push_parallel
        assert push_parallel.e_field is None and push_parallel._allocate_phi, (
            f"{self.__class__.__name__}: the parallel electric force b* . E is applied by the coupling step; "
            "push_parallel must not get an electric field or a potential (it would be applied twice)."
        )
        rho, coeffs = self._initial_qn_sources()
        eq = self.kinetic_ions.equation_params
        self.initial_qn = GyrokineticPoissonSolve(
            rho=rho,
            rho_coeffs=coeffs,
            epsilon=eq.epsilon,
            Z=self.kinetic_ions.charge_number,
            adiabatic_electrons=self.adiabatic_electrons,
        )
        from struphy.linear_algebra.solver import SolverParameters

        coupling_opts = self.propagators.coupling.options
        fp = coupling_opts.filter_params
        filter_params = None if fp is None or fp.use_filter is None else {r.pic_variable: fp for r in rho}
        self.initial_qn.options = GyrokineticPoissonSolve.Options(
            which_geometry=None,
            alpha_par=coupling_opts.alpha_par,
            solver_params=SolverParameters(tol=1e-12, maxiter=3000),
            filter_params=filter_params,
        )
        self.initial_qn.variables.phi = self.em_fields.phi
        self.initial_qn.allocate()
        self.initial_qn(1.0)
        e = self.em_fields.e_field.spline.vector
        self.initial_qn.derham.grad.dot(self.em_fields.phi.spline.vector, out=e)
        e *= -1.0
        e.update_ghost_regions()

    ## default parameters

    def generate_default_parameter_file(self, path=None, prompt=True):
        """The thermal velocity scale needs the thermal energy unit: ``BaseUnits(kBT=1.0)``. The coupling step is in
        the quasi-neutral limit (``lam=0.0``, the initial potential solves quasi-neutrality without displacement
        current) with the regularized polarization (``alpha_par=1.0``).

        :meta private:
        """
        params_path = super().generate_default_parameter_file(path=path, prompt=prompt)
        with open(params_path, "r") as f:
            lines = f.readlines()
        with open(params_path, "w") as f:
            for line in lines:
                if "BaseUnits(" in line:
                    line = "base_units = BaseUnits(kBT=1.0)\n"
                elif "model.propagators.coupling.options = " in line:
                    line = (
                        "model.propagators.coupling.options = model.propagators.coupling.Options("
                        "lam=0.0, alpha_par=1.0)\n"
                    )
                f.write(line)
        return params_path

    ## documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        Drift-kinetic equation for :math:`f(\mathbf X, v_\parallel, \mu, t)`:

        .. math::

            \frac{\partial f}{\partial t} + \frac{v_\parallel \mathbf B^* + \mathbf E^* \times \mathbf b_0}{B^*_\parallel}
            \cdot \nabla f + \frac{1}{\varepsilon} \frac{\mathbf B^* \cdot \mathbf E^*}{B^*_\parallel}
            \frac{\partial f}{\partial v_\parallel} = 0\,,

        with the electrostatic field :math:`\mathbf E = -\nabla \phi` and

        .. math::

            \mathbf E^* = \mathbf E - \varepsilon \mu \nabla |\mathbf B_0|\,,\qquad
            \mathbf B^* = \mathbf B_0 + \varepsilon v_\parallel \nabla \times \mathbf b_0\,,\qquad
            B^*_\parallel = \mathbf b_0 \cdot \mathbf B^*\,.

        Ampère's law in weak gradient form (its divergence, the time derivative of quasi-neutrality), with the
        displacement current and the (linearized) polarization current of the guiding centers:

        .. math::

            \nabla \cdot \left[ \varepsilon^2 \lambda^2 \frac{\partial \mathbf E}{\partial t}
            + \varepsilon^2 \kappa^2 \frac{n_0}{|\mathbf B_0|^2} \left( \frac{\partial \mathbf E_\perp}{\partial t}
            + \alpha_\parallel \frac{\partial E_\parallel}{\partial t} \mathbf b_0 \right)
            + \varepsilon \kappa^2 \iint f B^*_\parallel \left( v_\parallel \frac{\mathbf B^*}{B^*_\parallel}
            + \frac{\mathbf E \times \mathbf b_0}{B^*_\parallel} \right) \textrm d v_\parallel \textrm d \mu
            \right] = 0\,,

        and at :math:`t = 0` the quasi-neutrality equation

        .. math::

            -\nabla \cdot \left( \frac{n_0}{|\mathbf B_0|^2} \left( \nabla_\perp \phi + \alpha_\parallel
            \nabla_\parallel \phi \right) \right) = \frac{1}{\varepsilon} \iint (f - f_0) B^*_\parallel
            \,\textrm d v_\parallel \textrm d \mu\,.

        :math:`\mathbf B_0` is a static equilibrium field, :math:`n_0` the equilibrium density,
        :math:`\mathbf E_\perp = \mathbf E - (\mathbf b_0 \cdot \mathbf E) \mathbf b_0`, :math:`E_\parallel =
        \mathbf b_0 \cdot \mathbf E`. With charge continuity, Ampère's law in this form conserves the quasi-neutrality
        residual: the model has the dynamics of :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies` (one
        species), but the potential is evolved by Ampère's law instead of being solved from the charge. The current is
        the guiding-center current without the magnetic (grad-:math:`B`) drift. The parallel polarization
        :math:`\alpha_\parallel \geq 0` (option ``alpha_par`` of the coupling) regularizes the quasi-neutral limit
        (:math:`\lambda = 0`), in which :math:`E_\parallel` otherwise has no evolution equation (a constraint).
        Only the divergence of Ampère's law is imposed: its divergence-free part, balanced by
        :math:`\nabla \times \tilde{\mathbf B}` in :class:`~struphy.models.DriftKineticMaxwell`, is dropped together
        with the magnetic perturbation (electrostatic limit, :math:`\tilde{\mathbf B} = 0`). In the weak form,
        Ampère's law is tested with gradients :math:`\nabla \psi` and :math:`\mathbf E = -\nabla \phi`: the
        divergence-free part does not enter, and the discrete system is truly electrostatic.

        **Conserved quantities** (for :math:`\nabla |B_0| = 0`, periodic boundaries or :math:`\phi = 0` at the
        boundary): the energy

        .. math::

            \frac{\varepsilon^2 \lambda^2}{2} \int |\mathbf E|^2 \,\textrm d \mathbf x
            + \frac{\varepsilon^2 \kappa^2}{2} \int \frac{n_0}{|\mathbf B_0|^2} \left( |\mathbf E_\perp|^2
            + \alpha_\parallel E_\parallel^2 \right) \textrm d \mathbf x
            + \varepsilon^2 \kappa^2 \iiint f B^*_\parallel \left( \frac{v_\parallel^2}{2} + \mu |B_0| \right)
            \textrm d v_\parallel \textrm d \mu \,\textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""As :class:`~struphy.models.DriftKineticMaxwell`: the thermal velocity of the species is the reference
        velocity,

        .. math::

            \hat v = \sqrt{\frac{k_\textrm{B} \hat T}{m}}\,,\qquad \hat t = \frac{\hat x}{\hat v}\,,\qquad
            \hat E = \hat v \hat B\,,\qquad \hat \phi = \hat E \hat x\,,

        with :math:`\varepsilon = 1/(\hat\Omega_c \hat t)`, :math:`\lambda = \hat\Omega_c \hat x / c` and
        :math:`\kappa = \hat\Omega_p \hat x / c`. Ampère's law multiplied by :math:`\hat x / \hat B` has the
        coefficients :math:`\varepsilon^2 \lambda^2 = \hat v^2/c^2`, :math:`\varepsilon^2 \kappa^2 = \hat v^2/\hat
        v_A^2` (polarization) and :math:`\varepsilon \kappa^2` (current); their ratio :math:`1/\varepsilon` is that of
        the quasi-neutrality equation, which does not contain :math:`\kappa`."""

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation** (the parts of the energy conserved by the coupling
        step, with the coefficients of
        :class:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling`):

        - Electric field energy (displacement and polarization; with adiabatic electrons also the adiabatic energy):
          ``en_E``
        - Particle energy :math:`\varepsilon^2 \kappa^2 \sum_p w_{p0} (v_{\parallel,p}^2/2 + \mu_p |B_0|)` (initial
          full-f weights; with the magnetic-moment energy, no ``en_mu``): ``en_f``
        - Total energy: ``en_tot``
        - Lost markers: ``n_lost_particles``"""

    @classmethod
    def doc_discretization(cls):
        r"""Time integration is performed by the following propagators (in sequence). The coupling step is the one of
        :class:`~struphy.models.DriftKineticMaxwell` in its electrostatic version (no magnetic perturbation): the
        Crank-Nicolson Schur system (``algo="implicit"``, also for ``lam = alpha_par = 0``, the standard model) or the
        Störmer-Verlet step (``algo="explicit"``, needs ``alpha_par > 0`` or ``lam > 0``) for the potential in
        :math:`V^0_h`, with :math:`\mathbf e = -\mathbb G \boldsymbol \phi`. Each term of the drift-kinetic equation is
        applied by exactly one propagator: the parallel electric force by the coupling step, the mirror force and the
        streaming by ``push_parallel``, the :math:`E \times B` and grad-:math:`B` drifts by ``push_bxe`` (the
        currents of streaming and :math:`E \times B` drift enter Ampère's law in the coupling step)."""
        return cls.propagators_doc()

    @classmethod
    def doc_long_description(cls):
        r"""DriftKineticAmpere is the electrostatic member of the drift-kinetic Maxwell family: the field formulation
        (:math:`\mathbf E`, Ampère's law) of electrostatic drift kinetics, whose potential formulation (the
        quasi-neutrality equation solved at every instant) is :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies`.
        The field and the parallel acceleration are advanced together in one implicit, energy conserving step,
        :math:`\mathbf E = -\nabla \phi` is kept exactly by solving for the potential (Ampère's law tested with
        gradients). It is the electrostatic counterpart of the field formulation of
        :class:`~struphy.models.DriftKineticMaxwell`, which adds the magnetic perturbation."""

    @classmethod
    def doc_examples(cls):
        r"""Create the model in the quasi-neutral limit with the regularized polarization:

        .. code-block:: python

            from struphy.models import DriftKineticAmpere

            model = DriftKineticAmpere()
            prop = model.propagators.coupling
            prop.options = prop.Options(lam=0.0, alpha_par=1.0)
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - electrostatic drift-kinetic simulations in the field formulation (Ampère's law), the counterpart of the
          quasi-neutrality formulation
        - the comparison of the standard (``alpha_par=0``) and the regularized quasi-neutral limit, with implicit and
          explicit time stepping"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - electromagnetic effects (see :class:`~struphy.models.DriftKineticMaxwell`)
        - finite Larmor radius effects beyond the linearized long-wavelength polarization
        - exact energy conservation in inhomogeneous :math:`|B_0|` (the grad-:math:`B` drift current is missing)"""
