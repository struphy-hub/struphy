from struphy import BaseUnits
from struphy.models.drift_kinetic_electrostatic_two_species import DriftKineticElectrostaticTwoSpecies
from struphy.models.scalars import FunctionScalarFEEC
from struphy.models.variables import FEECVariable
from struphy.pic.accumulation.kernels.gc_current_0form import gc_current_0form
from struphy.pic.accumulation.particles_to_grid import ParticlesToGrid
from struphy.propagators.drift_kinetic_pullback_rk4 import DriftKineticPullbackRK4
from struphy.propagators.ideal_ohm_apar import IdealOhmApar
from struphy.propagators.parallel_ampere_pullback import ParallelAmperePullback


class DriftKineticElectromagneticTwoSpecies(DriftKineticElectrostaticTwoSpecies):
    r"""Electromagnetic drift-kinetic model for ions and kinetic electrons in terms of the potentials
    :math:`\phi` and :math:`A_\parallel` (quasi-neutrality and parallel Ampère law), in the thermal normalization of
    the ions, solved in the mixed-variable formulation with pullback (as in standard gyrokinetic particle-in-cell
    codes).

    Extends :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies` by the parallel vector potential: the
    magnetic perturbation :math:`\delta \mathbf B = \nabla A_\parallel \times \mathbf b_0` in the guiding-center
    motion, the inductive parallel electric field :math:`-\partial_t A_\parallel` and the parallel Ampère law (no
    compressional magnetic perturbation, :math:`\delta B_\parallel = 0`). Unlike
    :class:`~struphy.models.DriftKineticMaxwellTwoSpecies`, the parallel electric field is not an unknown:
    :math:`E_\parallel = -\mathbf b_0 \cdot \nabla \phi - \partial_t A_\parallel` follows from the potentials, which
    solve elliptic equations at every instant.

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
    time_stepping : {"rk4", "split"}
        Time discretization (default: ``"rk4"``). ``"rk4"``: one propagator, explicit Runge-Kutta for all unknowns
        with the potentials solved at every stage (as in EUTERPE/ORB5). ``"split"``: the propagators of
        :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies` (with the magnetic perturbation in the pushers),
        the ideal Ohm's law for the symplectic part of :math:`A_\parallel` and the parallel Ampère law with the
        pullback, in operator splitting (first order in time, cheaper per step). The split scheme needs the
        regularized quasi-neutrality operator, ``alpha_par > 0`` in ``gc_poisson``: with the standard operator
        (``alpha_par = 0``) it is unstable in tests where ``"rk4"`` is not.
    """

    OptsTimeStepping = ("rk4", "split")

    ## additional species

    class EMFields(DriftKineticElectrostaticTwoSpecies.EMFields):
        def __init__(self):
            self.a_par = FEECVariable(space="H1")
            self.b_field = FEECVariable(space="Hdiv")
            self.e_field = FEECVariable(space="Hcurl")
            super().__init__()

    ## propagators

    class Propagators(DriftKineticElectrostaticTwoSpecies.Propagators):
        """Propagators for ``time_stepping="split"``: those of
        :class:`DriftKineticElectrostaticTwoSpecies.Propagators <struphy.models.DriftKineticElectrostaticTwoSpecies.Propagators>`,
        with the perpendicular electric field ``e_field`` and the magnetic perturbation ``b_tilde`` in the pushers
        (instead of the potential), ``ohm`` after the quasi-neutrality solve (ideal Ohm's law for the symplectic part
        of :math:`A_\\parallel`, and the fields read by the pushers) and ``ampere`` last in the step (parallel Ampère
        law for the Hamiltonian part and the pullback, which applies the parallel electric field), so that the
        pushers see :math:`A^h_\\parallel = 0` and the output velocities are the physical ones. For
        ``time_stepping="rk4"`` the single propagator ``pullback``.

        Parameters
        ----------
        time_stepping : {"rk4", "split"}
            Time discretization, see the model.
        j_par : list of ParticlesToGrid, optional
            Parallel current deposits of the ions and the electrons.
        j_coeffs : list of float, optional
            Coefficients of the currents (charge numbers relative to the ions).
        skin : float
            Skin coefficient of the parallel Ampère law.
        sigma : float
            Current coefficient of the parallel Ampère law.
        potential : FEECVariable, optional
            Electric potential, read by ``ohm`` (the pushers get ``e_field`` and ``e_field_parallel``).
        **kwargs
            Passed to :class:`DriftKineticElectrostaticTwoSpecies.Propagators
            <struphy.models.DriftKineticElectrostaticTwoSpecies.Propagators>` (``phi``, ``rho``, ``rho_coeffs``,
            ``epsilon``, ``Z``, ``b_tilde``, ``e_field``, ``e_field_parallel``).
        """

        def __init__(
            self,
            time_stepping: str = "rk4",
            j_par: list = None,
            j_coeffs: list = None,
            skin: float = 1.0,
            sigma: float = 1.0,
            potential: FEECVariable = None,
            **kwargs,
        ):
            if time_stepping == "rk4":
                self.pullback = DriftKineticPullbackRK4(
                    rho=kwargs.get("rho"),
                    rho_coeffs=kwargs.get("rho_coeffs"),
                    j_par=j_par,
                    j_coeffs=j_coeffs,
                    epsilon=kwargs.get("epsilon", 1.0),
                    Z=kwargs.get("Z", 1),
                    skin=skin,
                    sigma=sigma,
                )
                self.splitting_order = ("pullback",)
                return
            super().__init__(**kwargs)
            self.ohm = IdealOhmApar(phi=potential)
            self.ampere = ParallelAmperePullback(j_par=j_par, j_coeffs=j_coeffs, skin=skin, sigma=sigma)
            # the markers move first (with the fields of the last step), then the potentials and A^s from the new
            # positions, then the parallel velocities by the pullback: symplectic Euler for the Alfven oscillation
            # (with the potential solve between the pushes, as in DriftKineticElectrostaticTwoSpecies, the scheme is
            # forward Euler for it and the energy grows like (1 + omega^2 dt^2)^n)
            self.splitting_order = (
                "push_bxe",
                "push_bxe_e",
                "push_parallel",
                "push_parallel_e",
                "gc_poisson",
                "ohm",
                "ampere",
            )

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
        kappa: float = None,
        charge_number_e: int = -1,
        mass_number_e: float = 1.0 / 1836.15267343,
        epsilon_e: float = None,
        time_stepping: str = "rk4",
    ):
        # 0. store input parameters
        assert time_stepping in self.OptsTimeStepping, (
            f"time_stepping must be one of {self.OptsTimeStepping}, got {time_stepping!r}."
        )
        self._store_params(locals())

        # 1.-5. see DriftKineticElectrostaticTwoSpecies
        super().__init__(base_units, charge_number, mass_number, epsilon, charge_number_e, mass_number_e, epsilon_e)

    @property
    def time_stepping(self) -> str:
        """Time discretization, ``"rk4"`` or ``"split"``."""
        return self.params["time_stepping"]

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
        j_par = [
            ParticlesToGrid(self.kinetic_ions.var, "H1", gc_current_0form),
            ParticlesToGrid(self.kinetic_electrons.var, "H1", gc_current_0form),
        ]
        Z_i, Z_e = self.params["charge_number"], self.params["charge_number_e"]
        eps = self.kinetic_ions.equation_params.epsilon
        kappa = self.kinetic_ions.equation_params.kappa
        return {
            **super()._propagator_args(),
            # the pushers get the perpendicular electric field, ohm the potential
            "phi": None,
            "potential": self.em_fields.phi,
            "e_field": self.em_fields.e_field,
            "e_field_parallel": self.em_fields.e_field,
            "time_stepping": self.time_stepping,
            "b_tilde": self.em_fields.b_field,
            "j_par": j_par,
            "j_coeffs": [1.0, Z_e / Z_i],
            "skin": kappa**2 * self.skin_factor,
            "sigma": eps * kappa**2,
        }

    def _link_propagator_variables(self):
        """:meta private:"""
        props = self.propagators
        if self.time_stepping == "rk4":
            props.pullback.variables.ions = self.kinetic_ions.var
            props.pullback.variables.electrons = self.kinetic_electrons.var
            props.pullback.variables.phi = self.em_fields.phi
            props.pullback.variables.a_par = self.em_fields.a_par
            props.pullback.variables.b_field = self.em_fields.b_field
            return
        super()._link_propagator_variables()
        props.ohm.variables.a_par = self.em_fields.a_par
        props.ohm.variables.b_field = self.em_fields.b_field
        props.ohm.variables.e_field = self.em_fields.e_field
        props.ohm.variables.ions = self.kinetic_ions.var
        props.ohm.variables.electrons = self.kinetic_electrons.var
        props.ampere.variables.a_par = self.em_fields.a_par
        props.ampere.variables.b_field = self.em_fields.b_field
        props.ampere.variables.ions = self.kinetic_ions.var
        props.ampere.variables.electrons = self.kinetic_electrons.var

    def _create_scalars(self):
        """:meta private:"""
        scalars = super()._create_scalars()
        en_A = FunctionScalarFEEC(self._compute_en_A)
        en_tot = scalars.pop("en_tot") + en_A
        return {
            "en_phi": scalars.pop("en_phi"),
            "en_A": en_A,
            **scalars,
            "en_tot": en_tot,
        }

    def post_allocate(self):
        """Initial solve of the potentials and pullback: the loaded parallel velocities are taken as the mixed
        variable relative to the initial ``a_par`` (:math:`A^s_\\parallel`); the pullback makes the state consistent
        with the parallel Ampère law (velocities shifted by :math:`-A^h_\\parallel/\\varepsilon_s`, negligible for
        :math:`A_\\parallel(0) = 0` and no initial current) and :math:`A^s_\\parallel` the total
        :math:`A_\\parallel`.

        :meta private:
        """
        if self.time_stepping == "rk4":
            self.propagators.pullback.solve_potentials()
            self.propagators.pullback.pullback()
        else:
            self.propagators.gc_poisson(1.0)
            self.propagators.ampere(0.0)
            self.propagators.ohm.update_fields()

    def _compute_en_phi(self):
        # (P/2) phi^T (G^T M_pol G) phi: the polarization factor is in the source coefficients of the solve
        props = self.propagators
        poisson = props.pullback.poisson if self.time_stepping == "rk4" else props.gc_poisson
        return 0.5 * self.polarization_factor * poisson.quadratic_form(self.em_fields.phi.spline.vector)

    def _compute_en_A(self):
        # |grad_perp A_par|^2 / (2 eps^2 kappa^2) with A_par = A^s (after the pullback)
        eps = self.kinetic_ions.equation_params.epsilon
        kappa = self.kinetic_ions.equation_params.kappa
        props = self.propagators
        ampere = props.pullback if self.time_stepping == "rk4" else props.ampere
        return 0.5 * ampere.perp_quadratic_form(self.em_fields.a_par.spline.vector) / (eps * kappa) ** 2

    ## default parameters

    def generate_default_parameter_file(self, path=None, prompt=True):
        r"""As :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies` (``BaseUnits(kBT=1.0)``, explicit pushers
        with the electric field, regularized quasi-neutrality ``alpha_par=1.0``, also in ``pullback`` for
        ``time_stepping="rk4"``). The initial :math:`A_\parallel` is zero (the background and perturbation lines of
        the fields are commented out): it is fixed by the currents, and an initial :math:`A_\parallel` needs the
        electron current that carries it (velocities of order :math:`A_\parallel/\varepsilon_e`). The schemes are
        explicit: with the real mass ratio, choose dt below the electron transit time of a cell and the inverse
        :math:`\omega_H` frequency.

        :meta private:
        """
        params_path = super().generate_default_parameter_file(path=path, prompt=prompt)
        with open(params_path, "r") as f:
            lines = f.readlines()
        with open(params_path, "w") as f:
            for line in lines:
                if "model.propagators.pullback.options = " in line:
                    line = "model.propagators.pullback.options = model.propagators.pullback.Options(alpha_par=1.0)\n"
                elif line.startswith(("model.em_fields.a_par.add_", "model.em_fields.b_field.add_")):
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
        :math:`s \in \{i, e\}`, in the physical parallel velocity :math:`v_\parallel`:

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

        **Field-theoretic Lagrangian.** The system follows from :math:`\delta \int L \,\textrm d t = 0` with

        .. math::

            L = &\sum_s \frac{m_s}{m_i} \int f_s \left[ \frac{1}{\varepsilon_s} \left( \mathbf A_0
            + (A_\parallel + \varepsilon_s v_\parallel)\, \mathbf b_0 \right) \cdot \dot{\mathbf X}
            - \frac{v_\parallel^2}{2} - \mu |B_0| - \frac{\phi}{\varepsilon_s} \right] \textrm d \Omega_s
            \\
            &+ \frac{1}{2} \int P \frac{n_0}{|\mathbf B_0|^2} \left( |\nabla_\perp \phi|^2
            + \alpha_\parallel |\nabla_\parallel \phi|^2 \right) \textrm d \mathbf x
            - \frac{1}{2 \varepsilon_i^2 \kappa_i^2} \int |\nabla_\perp A_\parallel|^2 \,\textrm d \mathbf x\,,

        where :math:`\nabla \times \mathbf A_0 = \mathbf B_0`, :math:`\textrm d \Omega_s = B^*_{\parallel,s}
        \,\textrm d \mathbf X \textrm d v_\parallel \textrm d \mu`, and the particle part is evaluated along the
        phase-space trajectories :math:`(\mathbf X, v_\parallel)(t)`, which conserve :math:`f_s \,\textrm d
        \Omega_s`. The factors :math:`\frac{m_s}{m_i \varepsilon_s} = \frac{Z_s}{Z_i \varepsilon_i}` are the charges.
        The variations with respect to the trajectories give the guiding-center equations of motion above (with
        :math:`\nabla \times (A_\parallel \mathbf b_0) \approx \nabla A_\parallel \times \mathbf b_0` in
        :math:`\mathbf B^*_s`), with respect to :math:`\phi` the quasi-neutrality equation and with respect to
        :math:`A_\parallel` the parallel Ampère law. The polarization term is linearized (long wavelengths,
        equilibrium density).

        **Mixed variables (the equations solved).** The parallel vector potential is split into a symplectic and a
        Hamiltonian part, :math:`A_\parallel = A^s_\parallel + A^h_\parallel`, and the parallel velocity is replaced by
        the mixed variable

        .. math::

            p_\parallel = v_\parallel + \frac{A^h_\parallel}{\varepsilon_s}\,.

        In the Lagrangian, :math:`(A_\parallel + \varepsilon_s v_\parallel)\, \mathbf b_0 = (A^s_\parallel +
        \varepsilon_s p_\parallel)\, \mathbf b_0` (only :math:`A^s_\parallel` in the symplectic part) and
        :math:`\frac{v_\parallel^2}{2} = \frac{p_\parallel^2}{2} - \frac{p_\parallel A^h_\parallel}{\varepsilon_s}
        + \frac{(A^h_\parallel)^2}{2 \varepsilon_s^2}`, where the last term is taken with the equilibrium density,
        like the polarization term: :math:`\sum_s \frac{m_s}{m_i} \int n_{0,s} \frac{(A^h_\parallel)^2}{2
        \varepsilon_s^2} \textrm d \mathbf x`. The model solves the drift-kinetic equations for
        :math:`f_s(\mathbf X, p_\parallel, \mu, t)`,

        .. math::

            \frac{\partial f_s}{\partial t} + \left[ \left( p_\parallel - \frac{A^h_\parallel}{\varepsilon_s} \right)
            \frac{\mathbf B^*_s}{B^*_{\parallel,s}} + \frac{\mathbf E^*_s \times \mathbf b_0}{B^*_{\parallel,s}}
            \right] \cdot \frac{\partial f_s}{\partial \mathbf X}
            + \frac{1}{\varepsilon_s} \frac{\mathbf B^*_s \cdot \mathbf E^*_s}{B^*_{\parallel,s}}
            \frac{\partial f_s}{\partial p_\parallel} = 0\,,

        with

        .. math::

            \mathbf E^*_s = -\nabla \phi - \frac{\partial A^s_\parallel}{\partial t} \mathbf b_0
            - \varepsilon_s \mu \nabla |B_0| + p_\parallel \nabla A^h_\parallel\,,\qquad
            \mathbf B^*_s = \mathbf B_0 + \nabla A^s_\parallel \times \mathbf b_0
            + \varepsilon_s p_\parallel \nabla \times \mathbf b_0\,,

        the ideal Ohm's law for the symplectic part,

        .. math::

            \frac{\partial A^s_\parallel}{\partial t} = -\mathbf b_0 \cdot \nabla \phi\,,

        the quasi-neutrality equation above (integrated over :math:`p_\parallel`), and the parallel Ampère law with
        the skin term for the Hamiltonian part,

        .. math::

            -\nabla \cdot \nabla_\perp \left( A^s_\parallel + A^h_\parallel \right)
            + \varepsilon_i \kappa_i^2 \sum_s \frac{Z_s}{Z_i} \frac{n_{0,s}}{\varepsilon_s} A^h_\parallel
            = \varepsilon_i \kappa_i^2 \sum_s \frac{Z_s}{Z_i} \iint p_\parallel f_s B^*_{\parallel,s}
            \,\textrm d p_\parallel \textrm d \mu\,,

        with the equilibrium densities :math:`n_{0,i} = n_0` and :math:`n_{0,e} = Z_i n_0 / |Z_e|`. The current in
        :math:`p_\parallel` exceeds the one in :math:`v_\parallel` by :math:`n_s A^h_\parallel / \varepsilon_s`; the
        skin term cancels this excess up to :math:`(n_s - n_{0,s}) A^h_\parallel / \varepsilon_s`, which gives back
        the Ampère law in :math:`v_\parallel`. Up to terms quadratic in :math:`A^h_\parallel` and terms of order
        :math:`A^h_\parallel \nabla \times \mathbf b_0` (of the size of the neglected :math:`A_\parallel \nabla
        \times \mathbf b_0` in :math:`\mathbf B^*_s`), the mixed system is the one in the physical variables, for any
        split of :math:`A_\parallel`: :math:`A^h_\parallel = 0` is the :math:`v_\parallel` (symplectic) formulation
        and :math:`A^s_\parallel = 0` the :math:`p_\parallel` (Hamiltonian) formulation, whose skin term and current
        nearly cancel (cancellation problem). The ideal Ohm's law fixes the split; it is imposed and does not follow
        from :math:`L`. With it, the parallel force of :math:`\phi` and the inductive force of :math:`A^s_\parallel` cancel in
        :math:`\mathbf b_0 \cdot \mathbf E^*_s`, :math:`A^s_\parallel` carries the part of :math:`A_\parallel`
        without parallel electric field, and :math:`A^h_\parallel` stays small.

        **Pullback.** The split of :math:`A_\parallel` can be changed at any time at fixed :math:`v_\parallel`
        (fixed distribution functions):

        .. math::

            p_\parallel \leftarrow p_\parallel - \frac{A^h_\parallel}{\varepsilon_s}\,,\qquad
            A^s_\parallel \leftarrow A^s_\parallel + A^h_\parallel\,,\qquad A^h_\parallel \leftarrow 0\,.

        The model applies it after every time step: then :math:`A^s_\parallel` is the total :math:`A_\parallel` and
        :math:`p_\parallel = v_\parallel` (up to the small :math:`A^h_\parallel` of the next Ampère solve).

        **Conserved quantities** (static, uniform :math:`\mathbf B_0`, periodic boundaries): the energy, in the
        physical variables (:math:`v_\parallel = p_\parallel` after the pullback),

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
        r"""Mixed variables :math:`p_\parallel = v_\parallel + A^h_\parallel/\varepsilon_s` with
        :math:`A_\parallel = A^s_\parallel + A^h_\parallel`. With ``time_stepping="rk4"`` (default) a single
        propagator integrates the markers of both species and :math:`A^s_\parallel` with an explicit Runge-Kutta
        method, the potentials solved at every stage, and applies the pullback after each step. With
        ``time_stepping="split"`` the propagators below act in sequence (Lie-Trotter, first order): the
        guiding-center pushers of both species (with the perpendicular electric field and the magnetic perturbation
        :math:`\nabla A^s_\parallel \times \mathbf b_0`), the quasi-neutrality solve at the new positions, the ideal
        Ohm's law for :math:`A^s_\parallel` (with a kick of the markers by the projection residual of
        :math:`\mathbf b_0 \cdot \nabla \phi`) and, last, the parallel Ampère law for :math:`A^h_\parallel` with the
        pullback, so that the pushers see :math:`A^h_\parallel = 0`. Markers move before the potentials are updated
        and the parallel velocities after (symplectic Euler for the Alfvén oscillation). The split scheme needs
        ``alpha_par > 0``."""
        doc = cls.propagators_doc()
        # the default Propagators() are those of time_stepping="rk4": add the propagators of the split scheme
        doc += '**With** ``time_stepping="split"``:\n\n'
        split = cls.propagators_in_splitting_order(time_stepping="split")
        for n, (name, prop) in enumerate(split.items(), start=1):
            prop_cls = type(prop)
            doc += f"**{n}. {name}** (:class:`~{prop_cls.__module__}.{prop_cls.__name__}`):\n\n"
            doc += f"{prop_cls.__doc__}\n\n"
        return doc

    @classmethod
    def propagators_links(cls, **kwargs) -> str:
        """Numbered reST lists of the propagators of both time discretizations, ``time_stepping="rk4"`` and
        ``"split"`` (listed by the Sphinx docs below :meth:`doc_discretization`), or of the one selected by
        ``kwargs``."""
        if kwargs:
            return super().propagators_links(**kwargs)
        return (
            '``time_stepping="rk4"`` (default):\n\n'
            + super().propagators_links(time_stepping="rk4")
            + '\n\n``time_stepping="split"``:\n\n'
            + super().propagators_links(time_stepping="split")
        )

    @classmethod
    def doc_long_description(cls):
        r"""Electromagnetic drift kinetics with kinetic electrons in the potential formulation of standard
        gyrokinetic particle-in-cell codes (EUTERPE, ORB5): the quasi-neutrality equation for :math:`\phi` and the
        parallel Ampère law for :math:`A_\parallel` are solved at every time step (``time_stepping="split"``) or at
        every Runge-Kutta stage (``time_stepping="rk4"``, as in these codes). The parallel Ampère law is
        a constraint (the quasi-neutral limit has no evolution equation for :math:`E_\parallel`); it is solved in the
        mixed-variable formulation with pullback (Mishchenko et al. 2014, Kleiber et al. 2016): the symplectic part
        :math:`A^s_\parallel` evolves by the ideal Ohm's law :math:`\partial_t A^s_\parallel = -\mathbf b_0 \cdot
        \nabla \phi`, the Hamiltonian part :math:`A^h_\parallel` solves an Ampère law with the skin term and is
        moved into :math:`A^s_\parallel` after each step, which mitigates the cancellation problem of the
        Hamiltonian formulation (:math:`A^s_\parallel = 0`). It is the reference for the field formulations
        :class:`~struphy.models.DriftKineticMaxwellTwoSpecies` (constrained or regularized). The time step of both
        explicit schemes is limited by the :math:`\omega_H` mode and the electron transit."""

    @classmethod
    def doc_examples(cls):
        r"""Create the model with the mass ratio 100 and :math:`\beta_i = 2 \varepsilon^2 \kappa^2 = 0.02`:

        .. code-block:: python

            from struphy.models import DriftKineticElectromagneticTwoSpecies

            model = DriftKineticElectromagneticTwoSpecies(
                epsilon=0.1, kappa=1.0, mass_number=1.0, mass_number_e=0.01, epsilon_e=-0.001
            )
            prop = model.propagators.pullback
            prop.options = prop.Options(alpha_par=1.0)

        The same with operator splitting (first order in time, needs ``alpha_par > 0``):

        .. code-block:: python

            model = DriftKineticElectromagneticTwoSpecies(
                epsilon=0.1, kappa=1.0, mass_number_e=0.01, epsilon_e=-0.001, time_stepping="split"
            )
            props = model.propagators
            props.gc_poisson.options = props.gc_poisson.Options(which_geometry=None, alpha_par=1.0)
            for push in (props.push_bxe, props.push_bxe_e, props.push_parallel, props.push_parallel_e):
                push.options = push.Options(algo="explicit")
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
