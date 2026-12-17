from struphy import BaseUnits
from struphy.models.guiding_center import GuidingCenter
from struphy.models.scalars import FunctionScalarFEEC, FunctionScalarPIC, KineticEnergyPIC, LostMarkersPIC
from struphy.models.species import FieldSpecies
from struphy.models.variables import FEECVariable
from struphy.pic.accumulation.kernels.gc_density_0form import gc_density_0form
from struphy.pic.accumulation.particles_to_grid import ParticlesToGrid
from struphy.propagators.drift_kinetic_parallel_implicit import DriftKineticParallelImplicit
from struphy.propagators.drift_kinetic_pullback_rk4 import DriftKineticPullbackRK4
from struphy.propagators.gyrokinetic_poisson_solve import GyrokineticPoissonSolve
from struphy.propagators.push_guiding_center_bx_estar import PushGuidingCenterBxEstar
from struphy.propagators.push_guiding_center_parallel import PushGuidingCenterParallel


class DriftKineticElectrostaticTwoSpecies(GuidingCenter):
    r"""Electrostatic drift-kinetic model for ions and kinetic electrons, coupled by the quasi-neutrality equation
    with the (linearized) polarization, in the thermal normalization of the ions.

    Extends :class:`~struphy.models.GuidingCenter` by a second guiding-center species (kinetic electrons) and the
    electrostatic potential. Unlike :class:`~struphy.models.DriftKineticElectrostaticAdiabatic`, the electron charge
    is a kinetic source of the quasi-neutrality equation (no adiabatic term). The quasi-neutrality operator is then
    degenerate along :math:`\mathbf b_0`; the parallel polarization ``alpha_par`` of the solve regularizes it.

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
    charge_number_e : int
        Charge number of the second species (default: -1, electrons).
    mass_number_e : float
        Mass number of the second species in units of the proton mass (default: the electron mass,
        :math:`1/1836.15`); a larger value gives a reduced mass ratio.
    epsilon_e : float, optional
        Normalized cyclotron period of the second species (with the sign of its charge). If ``None``, computed from
        ``base_units`` and the charge/mass numbers.
    time_stepping : {"frozen", "split", "rk4"}
        Time discretization (default: ``"frozen"``). ``"frozen"``: the explicit pushers of both species with the
        potential frozen between quasi-neutrality solves (Lie-Trotter or Strang splitting). ``"split"``:
        energy-conserving Poisson splitting, the :math:`E \times B` and magnetic drifts with the potential and the
        parallel motion of both species coupled implicitly to the quasi-neutrality equation (implicit mid-point rule,
        stable for any time step, also for ``alpha_par = 0``). ``"rk4"``: one propagator, explicit Runge-Kutta for the
        markers of both species with the quasi-neutrality equation solved at every stage. These are the electrostatic
        versions of the schemes of :class:`~struphy.models.DriftKineticElectromagneticTwoSpecies`.
    """

    OptsTimeStepping = ("frozen", "split", "rk4")

    ## additional species

    class KineticElectrons(GuidingCenter.KineticIons):
        """Second guiding-center species (kinetic electrons by default)."""

    class EMFields(FieldSpecies):
        def __init__(self):
            self.phi = FEECVariable(space="H1")
            self.init_variables()

    ## additional propagators

    class Propagators(GuidingCenter.Propagators):
        """Propagators of :class:`~struphy.models.GuidingCenter` for the ions (with the potential ``phi``), the same
        pushers ``push_bxe_e`` and ``push_parallel_e`` for the electrons, and ``gc_poisson`` (quasi-neutrality with
        the charge of both species, without adiabatic term).

        Parameters
        ----------
        phi : FEECVariable, optional
            Electric potential, solved by ``gc_poisson`` and used by all pushers.
        rho : list of ParticlesToGrid, optional
            Guiding-center density deposition of the ions and the electrons.
        rho_coeffs : list of float, optional
            Coefficients of the two densities (charge numbers relative to the ions, divided by the polarization
            factor).
        epsilon : float
            Normalized cyclotron period of the ions.
        Z : int
            Charge number of the ions.
        time_stepping : {"frozen", "split", "rk4"}
            Time discretization, see the model. ``"split"``: ``push_bxe``, ``push_bxe_e`` and ``parallel`` (the
            parallel motion of both species coupled implicitly to the quasi-neutrality equation); ``"rk4"``: the single
            propagator ``rk4``.
        **kwargs
            Passed to :class:`GuidingCenter.Propagators <struphy.models.GuidingCenter.Propagators>`.
        """

        # as in DriftKineticElectrostaticAdiabatic: the quasi-neutrality solve between the E* x b and the parallel
        # pushes (of both species)
        splitting_order = ("push_bxe", "push_bxe_e", "gc_poisson", "push_parallel", "push_parallel_e")

        def __init__(
            self,
            phi: FEECVariable = None,
            rho: list = None,
            rho_coeffs: list = None,
            epsilon: float = 1.0,
            Z: int = 1,
            time_stepping: str = "frozen",
            **kwargs,
        ):
            if time_stepping == "rk4":
                self.rk4 = DriftKineticPullbackRK4(rho=rho, rho_coeffs=rho_coeffs, epsilon=epsilon, Z=Z)
                self.splitting_order = ("rk4",)
                return
            super().__init__(phi=phi, **kwargs)
            # the electrons get the same fields as the ions (b_tilde and e_field are used by child models)
            b_tilde = kwargs.get("b_tilde")
            self.push_bxe_e = PushGuidingCenterBxEstar(phi=phi, b_tilde=b_tilde, e_field=kwargs.get("e_field"))
            self.push_parallel_e = PushGuidingCenterParallel(phi=phi, b_tilde=b_tilde)
            self.gc_poisson = GyrokineticPoissonSolve(
                rho=rho, rho_coeffs=rho_coeffs, epsilon=epsilon, Z=Z, adiabatic_electrons=False
            )
            if time_stepping == "split":
                # the parallel motion of both species and the potential in one implicit (energy-conserving) step
                del self.push_parallel, self.push_parallel_e, self.gc_poisson
                self.parallel = DriftKineticParallelImplicit(rho=rho, rho_coeffs=rho_coeffs, epsilon=epsilon, Z=Z)
                self.splitting_order = ("push_bxe", "push_bxe_e", "parallel")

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
        charge_number_e: int = -1,
        mass_number_e: float = 1.0 / 1836.15267343,
        epsilon_e: float = None,
        time_stepping: str = "frozen",
    ):
        # 0. store input parameters
        assert time_stepping in self.OptsTimeStepping, (
            f"time_stepping must be one of {self.OptsTimeStepping}, got {time_stepping!r}."
        )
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
    def time_stepping(self) -> str:
        """Time discretization, ``"frozen"``, ``"split"`` or ``"rk4"``."""
        return self.params["time_stepping"]

    @property
    def poisson(self) -> GyrokineticPoissonSolve:
        """The quasi-neutrality solve of the time discretization."""
        props = self.propagators
        # rk4 (pullback in the electromagnetic child), split, frozen
        for name in ("rk4", "pullback", "parallel"):
            if hasattr(props, name):
                return getattr(props, name).poisson
        return props.gc_poisson

    @property
    def mass_ratio(self) -> float:
        """Mass of the electrons over the mass of the ions."""
        return self.params["mass_number_e"] / self.params["mass_number"]

    @property
    def polarization_factor(self) -> float:
        r"""Polarization of both species over that of the ions, :math:`1 + \frac{m_e n_e}{m_i n_i}` with the
        quasi-neutral equilibrium :math:`n_e = Z_i n_i / |Z_e|` and the masses of ``mass_number`` and
        ``mass_number_e`` (independent of ``epsilon_e`` and of the electron background density)."""
        Z_i, Z_e = self.params["charge_number"], self.params["charge_number_e"]
        return 1.0 + self.mass_ratio * Z_i / abs(Z_e)

    def _propagator_args(self):
        """:meta private:"""
        rho = [
            ParticlesToGrid(self.kinetic_ions.var, "H1", gc_density_0form),
            ParticlesToGrid(self.kinetic_electrons.var, "H1", gc_density_0form),
        ]
        Z_i, Z_e = self.params["charge_number"], self.params["charge_number_e"]
        pol = self.polarization_factor
        return {
            **super()._propagator_args(),
            "phi": self.em_fields.phi,
            "rho": rho,
            "rho_coeffs": [1.0 / pol, Z_e / Z_i / pol],
            "epsilon": self.kinetic_ions.equation_params.epsilon,
            "Z": Z_i,
            "time_stepping": self.time_stepping,
        }

    def _link_propagator_variables(self):
        """:meta private:"""
        props = self.propagators
        if self.time_stepping == "rk4":
            props.rk4.variables.ions = self.kinetic_ions.var
            props.rk4.variables.electrons = self.kinetic_electrons.var
            props.rk4.variables.phi = self.em_fields.phi
            return
        props.push_bxe.variables.ions = self.kinetic_ions.var
        props.push_bxe_e.variables.ions = self.kinetic_electrons.var
        if self.time_stepping == "split":
            props.parallel.variables.ions = self.kinetic_ions.var
            props.parallel.variables.electrons = self.kinetic_electrons.var
            props.parallel.variables.phi = self.em_fields.phi
            return
        props.push_parallel.variables.ions = self.kinetic_ions.var
        props.push_parallel_e.variables.ions = self.kinetic_electrons.var
        props.gc_poisson.variables.phi = self.em_fields.phi

    def _create_scalars(self):
        """:meta private:"""
        scalars = super()._create_scalars()
        en_phi = FunctionScalarFEEC(self._compute_en_phi)
        en_f_e = KineticEnergyPIC(self.kinetic_electrons.var, normalization=self.mass_ratio)
        en_mu_e = FunctionScalarPIC(self._compute_en_mu_e, self.kinetic_electrons.var)
        en_tot = scalars.pop("en_tot") + en_f_e + en_mu_e + en_phi
        return {
            "en_phi": en_phi,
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
        """Initial quasi-neutrality solve.

        :meta private:
        """
        self.poisson(1.0)

    def _compute_en_phi(self):
        # (pol/2) phi^T (G^T M_pol G) phi: the polarization factor is in the source coefficients of the solve
        return 0.5 * self.polarization_factor * self.poisson.quadratic_form(self.em_fields.phi.spline.vector)

    def _compute_en_mu_e(self):
        particles = self.kinetic_electrons.var.particles
        particles.save_magnetic_background_energy()
        valid = particles.valid_mks
        return self.mass_ratio * particles.markers[5, valid].dot(particles.markers[8, valid])

    ## default parameters

    _pushers = ("push_bxe", "push_bxe_e", "push_parallel", "push_parallel_e")

    def generate_default_parameter_file(self, path=None, prompt=True):
        r"""The thermal velocity scale needs the thermal energy unit: ``BaseUnits(kBT=1.0)``. The quasi-neutrality
        solve is regularized (``alpha_par=1.0``, no flux-surface average): with ``alpha_par=0`` the operator is
        singular for a magnetic field along a periodic direction with several elements (the default grid has one
        element along ``B0``, so only :math:`k_\parallel = 0` is resolved there). With the real mass ratio the
        explicit pushers are stable only for :math:`\Delta t\, \omega_\textnormal{max} \lesssim 1`,
        :math:`\omega_\textnormal{max}^2 = (1 + m_i/m_e) / (\varepsilon_i^2 P \alpha_\parallel)`, once
        :math:`k_\parallel \neq 0` is resolved: choose dt accordingly. The pushers evaluate the
        electric field (``evaluate_e_field=True``, explicit), as in the examples of
        :class:`~struphy.models.DriftKineticElectrostaticAdiabatic`.

        :meta private:
        """
        params_path = super().generate_default_parameter_file(path=path, prompt=prompt)
        with open(params_path, "r") as f:
            lines = f.readlines()
        with open(params_path, "w") as f:
            for line in lines:
                if "BaseUnits(" in line:
                    line = "base_units = BaseUnits(kBT=1.0)\n"
                elif any(f"model.propagators.{push}.options = " in line for push in self._pushers):
                    push = line.split("model.propagators.")[1].split(".options")[0]
                    line = (
                        f"model.propagators.{push}.options = model.propagators.{push}.Options("
                        'algo="explicit", evaluate_e_field=True)\n'
                    )
                elif "model.propagators.gc_poisson.options = " in line:
                    line = (
                        "model.propagators.gc_poisson.options = model.propagators.gc_poisson.Options("
                        "which_geometry=None, alpha_par=1.0)\n"
                    )
                elif any(f"model.propagators.{name}.options = " in line for name in ("parallel", "rk4")):
                    name = line.split("model.propagators.")[1].split(".options")[0]
                    line = f"model.propagators.{name}.options = model.propagators.{name}.Options(alpha_par=1.0)\n"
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

        with

        .. math::

            \mathbf E^*_s = -\nabla \phi - \varepsilon_s \mu \nabla |B_0|\,,\qquad
            \mathbf B^*_s = \mathbf B_0 + \varepsilon_s v_\parallel \nabla \times \mathbf b_0\,,\qquad
            B^*_{\parallel,s} = \mathbf b_0 \cdot \mathbf B^*_s\,.

        Quasi-neutrality equation with the polarization of both species:

        .. math::

            -\nabla \cdot \left( P \frac{n_0}{|\mathbf B_0|^2} \left( \nabla_\perp \phi
            + \alpha_\parallel \nabla_\parallel \phi \right) \right)
            = \frac{1}{\varepsilon_i} \sum_s \frac{Z_s}{Z_i} \iint f_s B^*_{\parallel,s} \,\textrm d v_\parallel
            \textrm d \mu\,,\qquad P = 1 + \frac{m_e n_e}{m_i n_i}\,,

        where :math:`n_0` is the equilibrium (ion) density, :math:`\varepsilon_s = 1/(\hat\Omega_{cs} \hat t)` has the
        sign of the charge, and :math:`\nabla_\parallel \phi = \mathbf b_0 (\mathbf b_0 \cdot \nabla \phi)`. The
        parallel polarization :math:`\alpha_\parallel \geq 0` (option ``alpha_par`` of ``gc_poisson``; 0 in its
        ``Options()``, 1 in the default parameter file of the model) is
        a regularization: for :math:`\alpha_\parallel = 0` the operator is degenerate along :math:`\mathbf b_0`,
        which makes the :math:`\omega_H` mode unbounded as :math:`k_\perp \to 0`; for :math:`\alpha_\parallel > 0` it
        is bounded by :math:`\omega_\textnormal{LH}/\sqrt{\alpha_\parallel}`.

        **Conserved quantities** (static, uniform :math:`|B_0|`, periodic boundaries): the energy

        .. math::

            \sum_s \frac{m_s}{m_i} \iiint f_s B^*_{\parallel,s} \left( \frac{v_\parallel^2}{2} + \mu |B_0| \right)
            \textrm d v_\parallel \textrm d \mu \,\textrm d \mathbf x
            + \frac{1}{2} \int P \frac{n_0}{|\mathbf B_0|^2} \left( |\nabla_\perp \phi|^2
            + \alpha_\parallel |\nabla_\parallel \phi|^2 \right) \textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The reference speed is the ion thermal speed, for both species:

        .. math::

            \hat v = \sqrt{\frac{k_\textrm{B} \hat T}{m_i}}\,,\qquad \hat t = \frac{\hat x}{\hat v}\,,\qquad
            \hat E = \hat v \hat B\,,\qquad \hat \phi = \hat E \hat x\,.

        The electron thermal speed is :math:`\sqrt{(m_i/m_e)(T_e/T_i)}` in units of :math:`\hat v`. Each species has
        :math:`\varepsilon_s = 1/(\hat\Omega_{cs} \hat t)` with the signed cyclotron frequency
        :math:`\hat\Omega_{cs} = q_s \hat B / m_s`."""

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Field (polarization) energy: ``en_phi``, :math:`\frac{P}{2}` times the quadratic form of the
          quasi-neutrality operator
        - Parallel kinetic and magnetic-moment energy of the ions: ``en_f``, ``en_mu``
        - The same for the electrons, times :math:`m_e/m_i`: ``en_f_e``, ``en_mu_e``
        - Total energy: ``en_tot``
        - Lost markers: ``n_lost_particles``, ``n_lost_particles_e``"""

    @classmethod
    def doc_discretization(cls):
        r"""Three time discretizations, selected by the model argument ``time_stepping``.

        ``"frozen"`` (default): the propagators below act in sequence. As in
        :class:`~struphy.models.DriftKineticElectrostaticAdiabatic`, the quasi-neutrality solve sits between the
        E* x b pushes and the parallel pushes (of both species); each push uses the potential of the last solve. The
        parallel pushes are explicit: with kinetic electrons the time step is limited by the :math:`\omega_H` mode
        (unbounded for :math:`\alpha_\parallel = 0` as :math:`k_\perp \to 0`).

        ``"split"``: energy-conserving Poisson splitting, the drift pushers ``push_bxe`` and ``push_bxe_e`` (with the
        potential) and ``parallel``, the parallel motion of both species coupled implicitly to the quasi-neutrality
        equation (implicit mid-point rule, stable for any time step, also for ``alpha_par = 0``).

        ``"rk4"``: a single propagator integrates the markers of both species with an explicit Runge-Kutta method,
        with the quasi-neutrality equation solved at every stage."""
        doc = cls.propagators_doc()
        for ts in ("split", "rk4"):
            doc += f'**With** ``time_stepping="{ts}"``:\n\n'
            split = cls.propagators_in_splitting_order(time_stepping=ts)
            for n, (name, prop) in enumerate(split.items(), start=1):
                prop_cls = type(prop)
                doc += f"**{n}. {name}** (:class:`~{prop_cls.__module__}.{prop_cls.__name__}`):\n\n"
                doc += f"{prop_cls.__doc__}\n\n"
        return doc

    @classmethod
    def propagators_links(cls, **kwargs) -> str:
        """Numbered reST lists of the propagators of the three time discretizations (listed by the Sphinx docs below
        :meth:`doc_discretization`), or of the one selected by ``kwargs``."""
        if kwargs:
            return super().propagators_links(**kwargs)
        return "\n\n".join(
            f'``time_stepping="{ts}"``{" (default)" if ts == "frozen" else ""}:\n\n'
            + super(DriftKineticElectrostaticTwoSpecies, cls).propagators_links(time_stepping=ts)
            for ts in cls.OptsTimeStepping
        )

    @classmethod
    def doc_long_description(cls):
        r"""Electrostatic drift kinetics with kinetic electrons. Without the adiabatic electron response, the
        parallel electron dynamics enters through the electron charge, and the quasi-neutrality equation alone fixes
        the potential. Its polarization operator acts only across :math:`\mathbf b_0` (the parallel constraint of the
        quasi-neutral limit in electrostatic form): potentials that vary only along :math:`\mathbf b_0` are not
        determined, and the :math:`\omega_H` mode :math:`\omega_\textnormal{LH} k_\parallel/k_\perp` limits explicit
        time steps. The parallel polarization ``alpha_par`` of the solve regularizes both, with an error of order
        :math:`\alpha_\parallel k_\parallel^2 \rho_s^2`. Use a magnetic field that is not aligned with a periodic
        grid direction for ``alpha_par=0``."""

    @classmethod
    def doc_examples(cls):
        r"""Create the model with the mass ratio 200 and the isotropic (regularized) quasi-neutrality operator:

        .. code-block:: python

            from struphy.models import DriftKineticElectrostaticTwoSpecies

            model = DriftKineticElectrostaticTwoSpecies(mass_number=2.0, mass_number_e=2.0 / 200)
            prop = model.propagators.gc_poisson
            prop.options = prop.Options(which_geometry=None, alpha_par=1.0)

        The same with the implicit parallel step (large time steps, also for ``alpha_par=0``):

        .. code-block:: python

            model = DriftKineticElectrostaticTwoSpecies(
                mass_number=2.0, mass_number_e=2.0 / 200, time_stepping="split"
            )
            prop = model.propagators.parallel
            prop.options = prop.Options(alpha_par=0.0)
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - ion-temperature-gradient and drift waves with kinetic electrons (electron Landau damping, trapped
          electrons in curved fields)
        - the comparison of the standard (``alpha_par=0``) and the regularized (``alpha_par > 0``) quasi-neutrality
          operator"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - electromagnetic effects (no :math:`A_\parallel`, see :class:`~struphy.models.DriftKineticMaxwellTwoSpecies`)
        - finite Larmor radius effects beyond the linearized long-wavelength polarization
        - ``alpha_par=0`` with a magnetic field along a periodic grid direction (singular operator)"""
