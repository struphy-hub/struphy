from struphy import BaseUnits
from struphy.models.drift_kinetic_maxwell import DriftKineticMaxwell
from struphy.models.guiding_center import GuidingCenter
from struphy.models.scalars import LostMarkersPIC
from struphy.propagators.push_guiding_center_bx_estar import PushGuidingCenterBxEstar
from struphy.propagators.push_guiding_center_parallel import PushGuidingCenterParallel


class DriftKineticMaxwellTwoSpecies(DriftKineticMaxwell):
    """Electromagnetic drift-kinetic equations for two guiding-center species (ions and electrons) coupled to
    Maxwell's equations, in the thermal normalization of the ions, with an implicit (or explicit), energy conserving
    field-particle coupling that also holds in the quasi-neutral limit.

    Extends :class:`~struphy.models.DriftKineticMaxwell` by a second drift-kinetic species (kinetic electrons): its
    current and polarization enter Ampère's law, and its parallel velocity is accelerated by the coupling step.

    Parameters
    ----------
    base_units: BaseUnits
        Base units for normalization (default: ``BaseUnits(kBT=1.0)``; the thermal energy and the ion mass define the
        velocity unit).
    charge_number: int
        Charge number (in units of the positive elementary charge) of the ions (default: 1)
    mass_number: float
        Mass number (in units of Proton mass) of the ions (default: 1.0)
    epsilon: float, optional
        Normalized cyclotron period of the ions: 1 / (cyclotron frequency × time unit). If None, computed from units
        and charge/mass numbers.
    lam: float, optional
        Cyclotron frequency of the ions × length unit / speed of light. If None, computed from units and charge/mass
        numbers.
    kappa: float, optional
        Plasma frequency of the ions × length unit / speed of light. If None, computed from units and charge/mass
        numbers.
    charge_number_e: int
        Charge number of the second species (default: -1, electrons).
    mass_number_e: float
        Mass number of the second species in units of the proton mass (default: the electron mass,
        :math:`1/1836.15`). A larger value gives a reduced mass ratio.
    epsilon_e, lam_e, kappa_e: float, optional
        Equation parameters of the second species (as ``epsilon``, ``lam``, ``kappa`` of the ions; ``epsilon_e`` with
        the sign of the charge). If None, computed from units and charge/mass numbers. ``lam_e`` is not used: the
        displacement current has the coefficient :math:`\\varepsilon \\lambda = \\hat v/c` of the ions (the same for
        both species, :math:`\\lambda_e = -M \\lambda` for the mass ratio :math:`M`).
    """

    ## additional species

    class KineticElectrons(GuidingCenter.KineticIons):
        """Second guiding-center species (kinetic electrons by default)."""

    ## additional propagators

    class Propagators(DriftKineticMaxwell.Propagators):
        """Propagators of :class:`~struphy.models.DriftKineticMaxwell` (``coupling`` advances both species) plus the
        guiding-center pushers ``push_bxe_e`` and ``push_parallel_e`` of the electrons.

        Parameters
        ----------
        **kwargs
            Passed to :class:`DriftKineticMaxwell.Propagators <struphy.models.DriftKineticMaxwell.Propagators>` and
            to the electron pushers (``phi``, ``b_tilde``, ``e_field``; ``e_field`` only to ``push_bxe_e``).
        """

        splitting_order = ("coupling", "push_parallel", "push_parallel_e", "push_bxe", "push_bxe_e")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            phi = kwargs.get("phi")
            b_tilde = kwargs.get("b_tilde")
            e_field = kwargs.get("e_field")
            self.push_bxe_e = PushGuidingCenterBxEstar(phi=phi, b_tilde=b_tilde, e_field=e_field)
            self.push_parallel_e = PushGuidingCenterParallel(phi=phi, b_tilde=b_tilde)

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    kinetic_electrons: KineticElectrons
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
        charge_number_e: int = -1,
        mass_number_e: float = 1.0 / 1836.15267343,
        epsilon_e: float = None,
        lam_e: float = None,
        kappa_e: float = None,
    ):
        # 0. store input parameters
        self._store_params(locals())

        # 1.-5. see DriftKineticMaxwell
        super().__init__(base_units, charge_number, mass_number, epsilon, lam, kappa)

    def _create_species(self):
        """:meta private:"""
        super()._create_species()
        self.kinetic_electrons = self.KineticElectrons(
            charge_number=self.params["charge_number_e"],
            mass_number=self.params["mass_number_e"],
            epsilon=self.params["epsilon_e"],
            lam=self.params["lam_e"],
            kappa=self.params["kappa_e"],
        )

    def _link_propagator_variables(self):
        """:meta private:"""
        super()._link_propagator_variables()
        self.propagators.push_bxe_e.variables.ions = self.kinetic_electrons.var
        self.propagators.push_parallel_e.variables.ions = self.kinetic_electrons.var
        self.propagators.coupling.variables.electrons = self.kinetic_electrons.var

    def _create_scalars(self):
        """The parts of the energy conserved by the coupling step (``en_f`` of both species) and the lost markers of
        both species.

        :meta private:
        """
        scalars = super()._create_scalars()
        scalars["n_lost_particles_e"] = LostMarkersPIC(self.kinetic_electrons.var)
        return scalars

    def post_allocate(self):
        """Check that the parallel electric force is applied only once (by the coupling step) for both species.

        :meta private:
        """
        super().post_allocate()
        push_parallel_e = self.propagators.push_parallel_e
        assert push_parallel_e.e_field is None and push_parallel_e._allocate_phi, (
            "DriftKineticMaxwellTwoSpecies: the parallel electric force b* . E is applied by the coupling step; "
            "push_parallel_e must not get an electric field or a potential (it would be applied twice)."
        )

    ## default parameters

    def generate_default_parameter_file(self, path=None, prompt=True):
        r"""As for :class:`~struphy.models.DriftKineticMaxwell`, with

        - the time step ``dt=1e-4``: with the real mass ratio, the electron parallel response
          :math:`\frac{\Delta t^2}{4} c_{2,e} c_{3,e} \mathbb A_{\parallel,e}` (:math:`c_{2,e} c_{3,e} = \kappa_e^2`,
          about 3.5e6 for the default units) dominates the Schur system of the coupling step; it is a noisy particle
          matrix, and for ``dt=1e-2`` the Krylov solver does not converge;
        - three time steps (``Tend=3e-4``), as for the other models;
        - the solver tolerance ``tol=1e-12`` of the coupling step (about 50 iterations): :math:`\mathbf E` is
          small compared with :math:`\tilde{\mathbf B}` and the Schur system is ill conditioned
          (:math:`E_\parallel` is almost a constraint for ``alpha_par=0``), so the relative error of
          :math:`\mathbf E` is far above the solver tolerance. With ``tol=1e-8`` it is about 1e-2 after three steps,
          and round-off differences between machines are amplified to a few percent of ``en_E`` over longer runs.

        :meta private:
        """
        params_path = super().generate_default_parameter_file(path=path, prompt=prompt)
        with open(params_path, "r") as f:
            lines = f.readlines()
        with open(params_path, "w") as f:
            for line in lines:
                if line.startswith("time_opts = Time("):
                    f.write("time_opts = Time(dt=1e-4, Tend=3e-4)\n")
                elif line.startswith("model.propagators.coupling.options = "):
                    f.write("from struphy.linear_algebra.solver import SolverParameters\n\n")
                    f.write(
                        "model.propagators.coupling.options = model.propagators.coupling.Options(\n"
                        "    solver_params=SolverParameters(tol=1e-12),\n"
                        ")\n"
                    )
                else:
                    f.write(line)
        return params_path

    ## documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        Drift-kinetic equations for the ions and electrons, :math:`f_s(\mathbf X, v_\parallel, \mu, t)`,
        :math:`s \in \{i, e\}`:

        .. math::

            \frac{\partial f_s}{\partial t} + \frac{v_\parallel \mathbf B^*_s + \mathbf E^*_s \times \mathbf b_0}
            {B^*_{\parallel,s}} \cdot \nabla f_s + \frac{1}{\varepsilon_s}
            \frac{\mathbf B^*_s \cdot \mathbf E^*_s}{B^*_{\parallel,s}} \frac{\partial f_s}{\partial v_\parallel} = 0\,,

        with

        .. math::

            \mathbf E^*_s = \mathbf E - \varepsilon_s \mu \nabla |\mathbf B|\,,\qquad
            \mathbf B^*_s = \mathbf B_0 + \tilde{\mathbf B} + \varepsilon_s v_\parallel \nabla \times \mathbf b_0\,,
            \qquad B^*_{\parallel,s} = \mathbf b_0 \cdot \mathbf B^*_s\,,

        where :math:`|\mathbf B| = \mathbf b_0 \cdot (\mathbf B_0 + \tilde{\mathbf B})`.

        Ampère's law, with the displacement current and the (linearized) polarization currents of both species:

        .. math::

            \varepsilon_i^2 \lambda_i^2 \frac{\partial \mathbf E}{\partial t}
            + \chi \frac{n_0}{|\mathbf B_0|^2} \left( \frac{\partial \mathbf E_\perp}{\partial t}
            + \alpha_\parallel \frac{\partial E_\parallel}{\partial t} \mathbf b_0 \right)
            = \nabla \times \tilde{\mathbf B} - \sum_s \varepsilon_s \kappa_s^2 \iint f_s B^*_{\parallel,s}
            \left( v_\parallel \frac{\mathbf B^*_s}{B^*_{\parallel,s}}
            + \frac{\mathbf E \times \mathbf b_0}{B^*_{\parallel,s}} \right) \textrm d v_\parallel \textrm d \mu\,,
            \qquad \chi = \sum_s \varepsilon_s^2 \kappa_s^2\,,

        Faraday's law:

        .. math::

            \frac{\partial \tilde{\mathbf B}}{\partial t} + \nabla \times \mathbf E = 0\,.

        :math:`\mathbf B_0` is a static equilibrium field, :math:`n_0` the equilibrium density (the same for both
        species), :math:`\mathbf E_\perp = \mathbf E - (\mathbf b_0 \cdot \mathbf E) \mathbf b_0` and
        :math:`E_\parallel = \mathbf b_0 \cdot \mathbf E`. :math:`\varepsilon_s` has the sign of the charge. The
        parallel polarization :math:`\alpha_\parallel \geq 0` (option ``alpha_par``, default 0) is a regularization of
        the quasi-neutral limit :math:`\lambda = 0`, see :class:`~struphy.models.DriftKineticMaxwell`.

        **Conserved quantities** (for :math:`\nabla |B_0| = 0` and either :math:`\mu = 0` or
        :math:`\mathbf b_0 \cdot \tilde{\mathbf B} = 0`, periodic or perfectly conducting boundaries): the energy

        .. math::

            \frac{\varepsilon_i^2 \lambda_i^2}{2} \int |\mathbf E|^2 \,\textrm d \mathbf x
            + \frac{\chi}{2} \int \frac{n_0}{|\mathbf B_0|^2} \left( |\mathbf E_\perp|^2
            + \alpha_\parallel E_\parallel^2 \right) \textrm d \mathbf x
            + \frac{1}{2} \int |\tilde{\mathbf B}|^2 \,\textrm d \mathbf x
            + \sum_s \varepsilon_s^2 \kappa_s^2 \iiint f_s B^*_{\parallel,s} \left( \frac{v_\parallel^2}{2}
            + \mu |B_0| \right) \textrm d v_\parallel \textrm d \mu \,\textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The model uses the thermal velocity of the ions (the bulk species) as reference velocity:

        .. math::

            \hat v = \sqrt{\frac{k_\textrm{B} \hat T}{m_i}}\,,\qquad \hat t = \frac{\hat x}{\hat v}\,,
            \qquad \hat E = \hat v \hat B\,,\qquad \hat \mu = \frac{m_i \hat v^2}{\hat B}\,.

        The electron velocities are measured in the same unit, so the electron thermal speed is
        :math:`\sqrt{(m_i/m_e)(T_e/T_i)}` in units of :math:`\hat v`. Each species has its own parameters (see
        :ref:`equation_params`)

        .. math::

            \varepsilon_s = \frac{1}{\hat\Omega_{cs} \hat t}\,,\qquad \lambda_s = \frac{\hat\Omega_{cs} \hat x}{c}\,,
            \qquad \kappa_s = \frac{\hat\Omega_{ps} \hat x}{c}\,,

        with the signed cyclotron frequency :math:`\hat\Omega_{cs} = q_s \hat B/m_s`. The coefficients of Ampère's law
        are as in :class:`~struphy.models.DriftKineticMaxwell`, per species: :math:`\varepsilon_s \kappa_s^2` for the
        current and :math:`\varepsilon_s^2 \kappa_s^2 = \mu_0 \hat n m_s \hat v^2/\hat B^2` for the polarization
        (proportional to the mass of the species); the displacement coefficient
        :math:`\varepsilon_s \lambda_s = \hat v/c` does not depend on the species."""

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation** (the parts of the energy conserved by the coupling
        step, with the coefficients of
        :class:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling`, here the defaults):

        - Electric field energy (displacement and polarization)
          :math:`\frac{\varepsilon_i^2 \lambda_i^2}{2} \| \mathbf E \|^2 + \frac{\chi}{2}
          \left( \| \mathbf E_\perp \|^2_{n_0/|B_0|^2} + \alpha_\parallel \| E_\parallel \|^2_{n_0/|B_0|^2}
          \right)`: ``en_E``
        - Magnetic field energy :math:`\frac{1}{2} \| \tilde{\mathbf B} \|^2`: ``en_B``
        - Particle energy of both species :math:`\sum_s \varepsilon_s^2 \kappa_s^2 \sum_{p \in s} w_{p0}
          (v_{\parallel,p}^2/2 + \mu_p |B_0|)`: ``en_f``
        - Total energy: ``en_tot`` (conserved by the coupling step up to the solver tolerance; ``en_f`` uses the
          initial full-f weights :math:`w_{p0}`, so with the control variate it contains the background energy and
          ``en_tot`` is conserved up to the noise of the background current)
        - Lost markers of the ions and electrons: ``n_lost_particles``, ``n_lost_particles_e``"""

    @classmethod
    def doc_discretization(cls):
        r"""Time integration is performed by the following propagators (in sequence). As in
        :class:`~struphy.models.DriftKineticMaxwell`, the parallel electric force of both species is applied only by
        the coupling step; ``push_parallel_e`` and ``push_bxe_e`` are the guiding-center pushers of the electrons."""
        return cls.propagators_doc()

    @classmethod
    def doc_long_description(cls):
        r"""DriftKineticMaxwellTwoSpecies couples drift-kinetic ions and electrons to Maxwell's equations, in the
        gauge-invariant :math:`v_\parallel` formulation and the thermal normalization of the ions. With kinetic
        electrons the parallel response is that of the kinetic (or inertial) Alfvén wave, including electron Landau
        damping. Both species are accelerated in one implicit (or explicit), energy conserving coupling step. In the
        quasi-neutral limit ``lam=0`` without regularization (``alpha_par=0``), :math:`E_\parallel` is fixed by a
        constraint and the implicit Schur system becomes ill conditioned for small time steps; the parallel
        polarization ``alpha_par > 0`` regularizes it and allows explicit time stepping."""

    @classmethod
    def doc_examples(cls):
        r"""Create the two-species model in the regularized quasi-neutral limit, with the mass ratio 200:

        .. code-block:: python

            from struphy.models import DriftKineticMaxwellTwoSpecies

            model = DriftKineticMaxwellTwoSpecies(mass_number=2.0, mass_number_e=2.0 / 200)
            prop = model.propagators.coupling
            prop.options = prop.Options(lam=0.0, alpha_par=1.0)
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - shear, kinetic and inertial Alfvén waves with kinetic electrons (electron Landau damping)
        - the quasi-neutral limit (``lam=0.0``) and its regularization (``alpha_par > 0``), with full-f or
          control-variate weights, the regularization also with explicit time stepping (``algo="explicit"``)"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - the quasi-neutral limit with vacuum regions
        - finite Larmor radius effects beyond the linearized long-wavelength polarization
        - exact energy conservation in inhomogeneous :math:`|B_0|` (the grad-:math:`B` drift current is missing)
        - species with different equilibrium densities (the polarization uses the MHD equilibrium density :math:`n_0`)"""
