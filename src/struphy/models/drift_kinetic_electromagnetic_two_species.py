from struphy import BaseUnits
from struphy.models.guiding_center import GuidingCenter
from struphy.models.scalars import FunctionScalarFEEC, FunctionScalarPIC, KineticEnergyPIC, LostMarkersPIC
from struphy.models.species import FieldSpecies
from struphy.models.variables import FEECVariable
from struphy.pic.accumulation.kernels.gc_current_0form import gc_current_0form
from struphy.pic.accumulation.kernels.gc_density_0form import gc_density_0form
from struphy.pic.accumulation.particles_to_grid import ParticlesToGrid
from struphy.propagators.drift_kinetic_pullback_rk4 import DriftKineticPullbackRK4


class DriftKineticElectromagneticTwoSpecies(GuidingCenter):
    r"""Electromagnetic drift-kinetic model for ions and kinetic electrons in terms of the potentials
    :math:`\phi` and :math:`A_\parallel` (quasi-neutrality and parallel Ampère law), in the thermal normalization of
    the ions, solved in the mixed-variable formulation with pullback and explicit Runge-Kutta time stepping (as in
    standard gyrokinetic particle-in-cell codes).

    Extends :class:`~struphy.models.GuidingCenter` by a second guiding-center species (kinetic electrons), the
    electrostatic potential and the parallel vector potential (no compressional magnetic perturbation,
    :math:`\delta B_\parallel = 0`). Unlike :class:`~struphy.models.DriftKineticMaxwellTwoSpecies`, the parallel
    electric field is not an unknown: :math:`E_\parallel = -\mathbf b_0 \cdot \nabla \phi - \partial_t A_\parallel`
    follows from the potentials, which solve elliptic equations at every instant.

    Parameters
    ----------
    base_units : BaseUnits
        Base units for normalization (default: ``BaseUnits(kBT=1.0)``; the thermal energy and the ion mass define
        the velocity unit).
    charge_number : int
        Charge number of the ions (default: 1).
    mass_number : float
        Mass number of the ions in units of the proton mass (default: 1.0).
    epsilon : float, optional
        Normalized cyclotron period of the ions :math:`1 / (\hat{\Omega}_\mathrm{c} \hat{t})`. If ``None``, computed
        from ``base_units`` and the charge/mass numbers.
    kappa : float, optional
        Normalized plasma frequency of the ions :math:`\hat\Omega_\mathrm{p} \hat x / c`; :math:`\varepsilon^2
        \kappa^2 = \hat v^2 / \hat v_A^2 = \beta_i / 2` for :math:`n_0 = |B_0| = T = 1`. If ``None``, computed from
        ``base_units``.
    charge_number_e : int
        Charge number of the second species (default: -1, electrons).
    mass_number_e : float
        Mass number of the second species in units of the proton mass (default: the electron mass,
        :math:`1/1836.15`); a larger value gives a reduced mass ratio.
    epsilon_e : float, optional
        Normalized cyclotron period of the second species (with the sign of its charge). If ``None``, computed from
        ``base_units`` and the charge/mass numbers.
    """

    ## species

    class KineticElectrons(GuidingCenter.KineticIons):
        """Second guiding-center species (kinetic electrons by default)."""

    class EMFields(FieldSpecies):
        def __init__(self):
            self.phi = FEECVariable(space="H1")
            self.a_par = FEECVariable(space="H1")
            self.init_variables()

    ## propagators

    class Propagators:
        """One propagator ``pullback``: the guiding centers of both species and the potentials, integrated together
        with an explicit Runge-Kutta method (the potentials are solved at every stage, which couples all unknowns;
        the propagators of :class:`~struphy.models.GuidingCenter` are not used).

        Parameters
        ----------
        **kwargs
            Passed to :class:`~struphy.propagators.drift_kinetic_pullback_rk4.DriftKineticPullbackRK4`.
        """

        def __init__(self, **kwargs):
            self.pullback = DriftKineticPullbackRK4(**kwargs)

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    kinetic_electrons: KineticElectrons
    em_fields: EMFields
    propagators: Propagators

    ## abstract methods

    def __init__(
        self,
        base_units: BaseUnits = BaseUnits(kBT=1.0),
        charge_number: int = 1,
        mass_number: float = 1.0,
        epsilon: float = None,
        kappa: float = None,
        charge_number_e: int = -1,
        mass_number_e: float = 1.0 / 1836.15267343,
        epsilon_e: float = None,
    ):
        # 0. store input parameters
        self._store_params(locals())

        # 1.-5. see GuidingCenter
        super().__init__(base_units, charge_number, mass_number, epsilon)

    def _create_species(self):
        """:meta private:"""
        self.em_fields = self.EMFields()
        super()._create_species()
        self.kinetic_electrons = self.KineticElectrons(
            charge_number=self.params["charge_number_e"],
            mass_number=self.params["mass_number_e"],
            epsilon=self.params["epsilon_e"],
        )

    @property
    def mass_ratio(self) -> float:
        """Mass of the electrons over the mass of the ions."""
        return self.params["mass_number_e"] / self.params["mass_number"]

    @property
    def polarization_factor(self) -> float:
        r"""Polarization of both species over that of the ions, :math:`P = 1 + \frac{m_e n_e}{m_i n_i}` with the
        quasi-neutral equilibrium :math:`n_e = Z_i n_i / |Z_e|`."""
        Z_i, Z_e = self.params["charge_number"], self.params["charge_number_e"]
        return 1.0 + self.mass_ratio * Z_i / abs(Z_e)

    @property
    def skin_factor(self) -> float:
        r"""Skin term of both species over that of the ions, :math:`\sum_s \frac{Z_s}{Z_i}
        \frac{\varepsilon_i}{\varepsilon_s} \frac{n_s}{n_i}` with the quasi-neutral equilibrium
        :math:`n_e = Z_i n_i / |Z_e|`; :math:`1 + \frac{|Z_e|}{Z_i} \frac{m_i}{m_e}` for consistent
        :math:`\varepsilon_s`. It is computed from the :math:`\varepsilon_s` of the species (those of the pushers),
        such that the skin term cancels the part :math:`-n_s A^h_\parallel/\varepsilon_s` of the marker current in
        the mixed variables exactly."""
        Z_i, Z_e = self.params["charge_number"], self.params["charge_number_e"]
        eps_i = self.kinetic_ions.equation_params.epsilon
        eps_e = self.kinetic_electrons.equation_params.epsilon
        return 1.0 + (Z_e / Z_i) * (eps_i / eps_e) * (Z_i / abs(Z_e))

    def _propagator_args(self):
        """:meta private:"""
        rho = [
            ParticlesToGrid(self.kinetic_ions.var, "H1", gc_density_0form),
            ParticlesToGrid(self.kinetic_electrons.var, "H1", gc_density_0form),
        ]
        j_par = [
            ParticlesToGrid(self.kinetic_ions.var, "H1", gc_current_0form),
            ParticlesToGrid(self.kinetic_electrons.var, "H1", gc_current_0form),
        ]
        Z_i, Z_e = self.params["charge_number"], self.params["charge_number_e"]
        pol = self.polarization_factor
        eps = self.kinetic_ions.equation_params.epsilon
        kappa = self.kinetic_ions.equation_params.kappa
        return {
            "rho": rho,
            "rho_coeffs": [1.0 / pol, Z_e / Z_i / pol],
            "j_par": j_par,
            "j_coeffs": [1.0, Z_e / Z_i],
            "epsilon": eps,
            "Z": Z_i,
            "skin": kappa**2 * self.skin_factor,
            "sigma": eps * kappa**2,
        }

    def _link_propagator_variables(self):
        """:meta private:"""
        self.propagators.pullback.variables.ions = self.kinetic_ions.var
        self.propagators.pullback.variables.electrons = self.kinetic_electrons.var
        self.propagators.pullback.variables.phi = self.em_fields.phi
        self.propagators.pullback.variables.a_par = self.em_fields.a_par

    def _create_scalars(self):
        """:meta private:"""
        scalars = super()._create_scalars()
        en_phi = FunctionScalarFEEC(self._compute_en_phi)
        en_A = FunctionScalarFEEC(self._compute_en_A)
        en_f_e = KineticEnergyPIC(self.kinetic_electrons.var, normalization=self.mass_ratio)
        en_mu_e = FunctionScalarPIC(self._compute_en_mu_e, self.kinetic_electrons.var)
        en_tot = scalars.pop("en_tot") + en_f_e + en_mu_e + en_phi + en_A
        return {
            "en_phi": en_phi,
            "en_A": en_A,
            **scalars,
            "en_f_e": en_f_e,
            "en_mu_e": en_mu_e,
            "en_tot": en_tot,
            "n_lost_particles_e": LostMarkersPIC(self.kinetic_electrons.var),
        }

    @property
    def velocity_scale(self):
        return "thermal"

    def post_allocate(self):
        """Initial solve of the potentials and pullback: the loaded parallel velocities are taken as the mixed
        variable relative to the initial ``a_par`` (:math:`A^s_\\parallel`); the pullback makes the state consistent
        with the parallel Ampère law (velocities shifted by :math:`-A^h_\\parallel/\\varepsilon_s`, negligible for
        :math:`A_\\parallel(0) = 0` and no initial current) and :math:`A^s_\\parallel` the total
        :math:`A_\\parallel`.

        :meta private:
        """
        self.propagators.pullback.solve_potentials()
        self.propagators.pullback.pullback()

    def _compute_en_phi(self):
        # (P/2) phi^T (G^T M_pol G) phi: the polarization factor is in the source coefficients of the solve
        pullback = self.propagators.pullback
        return 0.5 * self.polarization_factor * pullback.poisson.quadratic_form(self.em_fields.phi.spline.vector)

    def _compute_en_A(self):
        # |grad_perp A_par|^2 / (2 eps^2 kappa^2) with A_par = A^s (after the pullback)
        eps = self.kinetic_ions.equation_params.epsilon
        kappa = self.kinetic_ions.equation_params.kappa
        a_par = self.em_fields.a_par.spline.vector
        return 0.5 * self.propagators.pullback.perp_quadratic_form(a_par) / (eps * kappa) ** 2

    def _compute_en_mu_e(self):
        particles = self.kinetic_electrons.var.particles
        particles.save_magnetic_background_energy()
        valid = particles.valid_mks
        return self.mass_ratio * particles.markers[5, valid].dot(particles.markers[8, valid])

    ## default parameters

    def generate_default_parameter_file(self, path=None, prompt=True):
        r"""The thermal velocity scale needs the thermal energy unit: ``BaseUnits(kBT=1.0)``. The quasi-neutrality
        operator is regularized (``alpha_par=1.0``): with ``alpha_par=0`` it is singular for a magnetic field along
        a periodic direction with several elements. The initial :math:`A_\parallel` is zero (the background and
        perturbation lines are commented out): it is fixed by the currents, and an initial :math:`A_\parallel` needs
        the electron current that carries it (velocities of order :math:`A_\parallel/\varepsilon_e`). The scheme is
        explicit: with the real mass ratio, choose dt below the electron transit time of a cell and the inverse
        :math:`\omega_H` frequency.

        :meta private:
        """
        params_path = super().generate_default_parameter_file(path=path, prompt=prompt)
        with open(params_path, "r") as f:
            lines = f.readlines()
        with open(params_path, "w") as f:
            for line in lines:
                if "BaseUnits(" in line:
                    line = "base_units = BaseUnits(kBT=1.0)\n"
                elif "model.propagators.pullback.options = " in line:
                    line = "model.propagators.pullback.options = model.propagators.pullback.Options(alpha_par=1.0)\n"
                elif line.startswith("model.em_fields.a_par.add_"):
                    # A_par is fixed by the currents (Ampere's law is a constraint): an initial A_par needs the
                    # electron current that carries it, i.e. velocities A_par/epsilon_e, hence zero by default
                    line = "# " + line
                f.write(line)
        return params_path

    ## documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        Drift-kinetic equations for the ions and electrons, :math:`f_s(\mathbf X, v_\parallel, \mu, t)`,
        :math:`s \in \{i, e\}`:

        .. math::

            \frac{\partial f_s}{\partial t} + \left[ v_\parallel \frac{\mathbf B^*_s}{B^*_{\parallel,s}}
            + \frac{\mathbf E^*_s \times \mathbf b_0}{B^*_{\parallel,s}} \right] \cdot \frac{\partial f_s}{\partial \mathbf X}
            + \frac{1}{\varepsilon_s} \frac{\mathbf B^*_s \cdot \mathbf E^*_s}{B^*_{\parallel,s}}
            \frac{\partial f_s}{\partial v_\parallel} = 0\,,

        with the electric and magnetic fields of the potentials :math:`\phi` and :math:`A_\parallel`,

        .. math::

            \mathbf E^*_s = -\nabla \phi - \frac{\partial A_\parallel}{\partial t} \mathbf b_0
            - \varepsilon_s \mu \nabla |B_0|\,,\qquad
            \mathbf B^*_s = \mathbf B_0 + \nabla A_\parallel \times \mathbf b_0
            + \varepsilon_s v_\parallel \nabla \times \mathbf b_0\,,\qquad
            B^*_{\parallel,s} = \mathbf b_0 \cdot \mathbf B^*_s\,.

        Quasi-neutrality equation with the polarization of both species:

        .. math::

            -\nabla \cdot \left( P \frac{n_0}{|\mathbf B_0|^2} \left( \nabla_\perp \phi
            + \alpha_\parallel \nabla_\parallel \phi \right) \right)
            = \frac{1}{\varepsilon_i} \sum_s \frac{Z_s}{Z_i} \iint f_s B^*_{\parallel,s} \,\textrm d v_\parallel
            \textrm d \mu\,,\qquad P = 1 + \frac{m_e n_e}{m_i n_i}\,.

        Parallel Ampère law:

        .. math::

            -\nabla \cdot \nabla_\perp A_\parallel = \varepsilon_i \kappa_i^2 \sum_s \frac{Z_s}{Z_i}
            \iint v_\parallel f_s B^*_{\parallel,s} \,\textrm d v_\parallel \textrm d \mu\,.

        :math:`\mathbf B_0` is a static equilibrium field, :math:`\mathbf b_0 = \mathbf B_0/|\mathbf B_0|`,
        :math:`n_0` the equilibrium (ion) density, :math:`\nabla_\perp = \nabla - \mathbf b_0 (\mathbf b_0 \cdot
        \nabla)`, :math:`\nabla_\parallel \phi = \mathbf b_0 (\mathbf b_0 \cdot \nabla \phi)`, and
        :math:`\varepsilon_s = 1/(\hat\Omega_{cs} \hat t)` has the sign of the charge. The parallel polarization
        :math:`\alpha_\parallel \geq 0` (option ``alpha_par``, 0 in ``Options()``, 1 in the default parameter file)
        regularizes the quasi-neutrality operator, which is degenerate along :math:`\mathbf b_0` for
        :math:`\alpha_\parallel = 0`. The magnetic perturbation is :math:`\delta \mathbf B_\perp = \nabla
        A_\parallel \times \mathbf b_0` (no :math:`\delta B_\parallel`).

        **Conserved quantities** (static, uniform :math:`\mathbf B_0`, periodic boundaries): the energy

        .. math::

            \sum_s \frac{m_s}{m_i} \iiint f_s B^*_{\parallel,s} \left( \frac{v_\parallel^2}{2} + \mu |B_0| \right)
            \textrm d v_\parallel \textrm d \mu \,\textrm d \mathbf x
            + \frac{1}{2} \int P \frac{n_0}{|\mathbf B_0|^2} \left( |\nabla_\perp \phi|^2
            + \alpha_\parallel |\nabla_\parallel \phi|^2 \right) \textrm d \mathbf x
            + \frac{1}{2 \varepsilon_i^2 \kappa_i^2} \int |\nabla_\perp A_\parallel|^2 \,\textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The reference speed is the ion thermal speed, for both species:

        .. math::

            \hat v = \sqrt{\frac{k_\textrm{B} \hat T}{m_i}}\,,\qquad \hat t = \frac{\hat x}{\hat v}\,,\qquad
            \hat E = \hat v \hat B\,,\qquad \hat \phi = \hat E \hat x\,,\qquad \hat A = \hat B \hat x\,.

        Each species has :math:`\varepsilon_s = 1/(\hat\Omega_{cs} \hat t)` with the signed cyclotron frequency
        :math:`\hat\Omega_{cs} = q_s \hat B / m_s`; the ions have :math:`\kappa_i = \hat\Omega_{pi} \hat x / c`.
        Ampère's law :math:`-\nabla_\perp^2 A_\parallel = \mu_0 \sum_s q_s n_s u_s`, multiplied by
        :math:`\hat x / \hat B`, has the coefficient :math:`\mu_0 q_i \hat n \hat v \hat x / \hat B =
        \varepsilon_i \kappa_i^2`, and :math:`\varepsilon_i^2 \kappa_i^2 = \hat v^2 / \hat v_A^2`. The electron
        thermal speed is :math:`\sqrt{(m_i/m_e)(T_e/T_i)}` in units of :math:`\hat v`."""

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Field (polarization) energy: ``en_phi``, :math:`\frac{P}{2}` times the quadratic form of the
          quasi-neutrality operator
        - Magnetic energy: ``en_A``, :math:`\frac{1}{2 \varepsilon_i^2 \kappa_i^2} \int |\nabla_\perp
          A_\parallel|^2 \textrm d \mathbf x`
        - Parallel kinetic and magnetic-moment energy of the ions: ``en_f``, ``en_mu``
        - The same for the electrons, times :math:`m_e/m_i`: ``en_f_e``, ``en_mu_e`` (after the pullback the marker
          velocities are the physical ones, up to the rest of :math:`A^h_\parallel`)
        - Total energy: ``en_tot``
        - Lost markers: ``n_lost_particles``, ``n_lost_particles_e``"""

    @classmethod
    def doc_discretization(cls):
        r"""Time integration is performed by a single propagator, which integrates the markers of both species and
        the symplectic part of :math:`A_\parallel` with an explicit Runge-Kutta method in the mixed variables
        :math:`u_\parallel = v_\parallel + A^h_\parallel/\varepsilon_s` and applies the pullback after each step."""
        return cls.propagators_doc()

    @classmethod
    def doc_long_description(cls):
        r"""Electromagnetic drift kinetics with kinetic electrons in the potential formulation of standard
        gyrokinetic particle-in-cell codes (EUTERPE, ORB5): the quasi-neutrality equation for :math:`\phi` and the
        parallel Ampère law for :math:`A_\parallel` are solved at every Runge-Kutta stage. The parallel Ampère law is
        a constraint (the quasi-neutral limit has no evolution equation for :math:`E_\parallel`); it is solved in the
        mixed-variable formulation with pullback (Mishchenko et al. 2014, Kleiber et al. 2016): the symplectic part
        :math:`A^s_\parallel` evolves by the ideal Ohm's law :math:`\partial_t A^s_\parallel = -\mathbf b_0 \cdot
        \nabla \phi`, the Hamiltonian part :math:`A^h_\parallel` solves an Ampère law with the skin term and is
        moved into :math:`A^s_\parallel` after each step, which mitigates the cancellation problem of the
        :math:`p_\parallel` formulation. It is the reference for the field formulations
        :class:`~struphy.models.DriftKineticMaxwellTwoSpecies` (constrained or regularized). The time step of this
        explicit scheme is limited by the :math:`\omega_H` mode and the electron transit."""

    @classmethod
    def doc_examples(cls):
        r"""Create the model with the mass ratio 100 and :math:`\beta_i = 2 \varepsilon^2 \kappa^2 = 0.02`:

        .. code-block:: python

            from struphy.models import DriftKineticElectromagneticTwoSpecies

            model = DriftKineticElectromagneticTwoSpecies(
                epsilon=0.1, kappa=1.0, mass_number=1.0, mass_number_e=0.01, epsilon_e=-0.001
            )
            prop = model.propagators.pullback
            prop.options = prop.Options(alpha_par=0.0)
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - shear and kinetic Alfvén waves with kinetic electrons (electron Landau damping, finite :math:`\beta`)
        - electromagnetic drift waves and ion-temperature-gradient modes with kinetic electrons
        - the comparison of the potential formulation with the field formulations of
          :class:`~struphy.models.DriftKineticMaxwellTwoSpecies`"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - compressional magnetic perturbations (:math:`\delta B_\parallel = 0`) and the fast magnetosonic wave
        - finite Larmor radius effects beyond the linearized long-wavelength polarization
        - large time steps: the scheme is explicit (:math:`\omega_H` mode, electron transit)
        - ``alpha_par=0`` with a magnetic field along a periodic grid direction (singular quasi-neutrality operator)"""
