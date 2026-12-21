from struphy import BaseUnits
from struphy.models.drift_kinetic_ampere import DriftKineticAmpere
from struphy.models.guiding_center import GuidingCenter
from struphy.models.scalars import LostMarkersPIC
from struphy.pic.accumulation.kernels.gc_density_0form import gc_density_0form
from struphy.pic.accumulation.particles_to_grid import ParticlesToGrid
from struphy.propagators.push_guiding_center_bx_estar import PushGuidingCenterBxEstar
from struphy.propagators.push_guiding_center_parallel import PushGuidingCenterParallel


class DriftKineticAmpereTwoSpecies(DriftKineticAmpere):
    r"""Electrostatic drift-kinetic equations for two guiding-center species (ions and electrons) coupled to Ampère's
    law in weak gradient form, in the thermal normalization of the ions, with an implicit (or explicit), energy
    conserving field-particle coupling that also holds in the quasi-neutral limit.

    Extends :class:`~struphy.models.DriftKineticAmpere` by a second drift-kinetic species (kinetic electrons): its
    current and polarization enter Ampère's law, its charge the initial quasi-neutrality equation, and its parallel
    velocity is accelerated by the coupling step. It is the field formulation of
    :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies` and the electrostatic counterpart of
    :class:`~struphy.models.DriftKineticMaxwellTwoSpecies`.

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
        Normalized cyclotron period of the ions. If None, computed from units and charge/mass numbers.
    lam: float, optional
        Cyclotron frequency of the ions × length unit / speed of light. If None, computed from units.
    kappa: float, optional
        Plasma frequency of the ions × length unit / speed of light. If None, computed from units.
    charge_number_e: int
        Charge number of the second species (default: -1, electrons).
    mass_number_e: float
        Mass number of the second species in units of the proton mass (default: the electron mass,
        :math:`1/1836.15`). A larger value gives a reduced mass ratio.
    epsilon_e, lam_e, kappa_e: float, optional
        Equation parameters of the second species (as ``epsilon``, ``lam``, ``kappa`` of the ions; ``epsilon_e`` with
        the sign of the charge). If None, computed from units and charge/mass numbers. ``lam_e`` is not used.
    """

    ## additional species

    class KineticElectrons(GuidingCenter.KineticIons):
        """Second guiding-center species (kinetic electrons by default)."""

    ## additional propagators

    class Propagators(DriftKineticAmpere.Propagators):
        """Propagators of :class:`~struphy.models.DriftKineticAmpere` (``coupling`` advances both species) plus the
        guiding-center pushers ``push_bxe_e`` and ``push_parallel_e`` of the electrons.

        Parameters
        ----------
        **kwargs
            Passed to :class:`DriftKineticAmpere.Propagators <struphy.models.DriftKineticAmpere.Propagators>` and to the
            electron pushers (``e_field`` only to ``push_bxe_e``).
        """

        splitting_order = ("coupling", "push_parallel", "push_parallel_e", "push_bxe", "push_bxe_e")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.push_bxe_e = PushGuidingCenterBxEstar(phi=kwargs.get("phi"), e_field=kwargs.get("e_field"))
            self.push_parallel_e = PushGuidingCenterParallel(phi=kwargs.get("phi"))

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

        # 1.-5. see DriftKineticAmpere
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

    @property
    def polarization_factor(self) -> float:
        r"""Polarization of both species over that of the ions, :math:`1 + \frac{m_e n_e}{m_i n_i}` with the
        quasi-neutral equilibrium :math:`n_e = Z_i n_i / |Z_e|`."""
        Z_i, Z_e = self.params["charge_number"], self.params["charge_number_e"]
        return 1.0 + self.params["mass_number_e"] / self.params["mass_number"] * Z_i / abs(Z_e)

    def _initial_qn_sources(self):
        """:meta private:"""
        Z_i, Z_e = self.params["charge_number"], self.params["charge_number_e"]
        pol = self.polarization_factor
        rho = [
            ParticlesToGrid(self.kinetic_ions.var, "H1", gc_density_0form),
            ParticlesToGrid(self.kinetic_electrons.var, "H1", gc_density_0form),
        ]
        return rho, [1.0 / pol, Z_e / Z_i / pol]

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
        """Check that the parallel electric force is applied only once (by the coupling step) for both species, then
        the initial potential (see :class:`~struphy.models.DriftKineticAmpere`).

        :meta private:
        """
        push_parallel_e = self.propagators.push_parallel_e
        assert push_parallel_e.e_field is None and push_parallel_e._allocate_phi, (
            "DriftKineticAmpereTwoSpecies: the parallel electric force b* . E is applied by the coupling step; "
            "push_parallel_e must not get an electric field or a potential (it would be applied twice)."
        )
        super().post_allocate()

    ## documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        Drift-kinetic equations for the ions and electrons, :math:`f_s(\mathbf X, v_\parallel, \mu, t)`,
        :math:`s \in \{i, e\}`:

        .. math::

            \frac{\partial f_s}{\partial t} + \frac{v_\parallel \mathbf B^*_s + \mathbf E^*_s \times
            \mathbf b_0}{B^*_{\parallel,s}} \cdot \nabla f_s + \frac{1}{\varepsilon_s} \frac{\mathbf B^*_s \cdot
            \mathbf E^*_s}{B^*_{\parallel,s}} \frac{\partial f_s}{\partial v_\parallel} = 0\,,

        with :math:`\mathbf E = -\nabla \phi`, :math:`\mathbf E^*_s = \mathbf E - \varepsilon_s \mu \nabla
        |\mathbf B_0|`, :math:`\mathbf B^*_s = \mathbf B_0 + \varepsilon_s v_\parallel \nabla \times \mathbf b_0`,
        :math:`B^*_{\parallel,s} = \mathbf b_0 \cdot \mathbf B^*_s`. Ampère's law in weak gradient form with the
        polarization and the guiding-center currents of both species:

        .. math::

            \nabla \cdot \left[ \varepsilon_i^2 \lambda_i^2 \frac{\partial \mathbf E}{\partial t}
            + \chi \frac{n_0}{|\mathbf B_0|^2} \left( \frac{\partial \mathbf E_\perp}{\partial t}
            + \alpha_\parallel \frac{\partial E_\parallel}{\partial t} \mathbf b_0 \right)
            + \sum_s \varepsilon_s \kappa_s^2 \iint f_s B^*_{\parallel,s} \left( v_\parallel
            \frac{\mathbf B^*_s}{B^*_{\parallel,s}} + \frac{\mathbf E \times \mathbf b_0}{B^*_{\parallel,s}} \right)
            \textrm d v_\parallel \textrm d \mu \right] = 0\,,\qquad \chi = \sum_s \varepsilon_s^2 \kappa_s^2\,,

        and at :math:`t = 0` the quasi-neutrality equation

        .. math::

            -\nabla \cdot \left( P \frac{n_0}{|\mathbf B_0|^2} \left( \nabla_\perp \phi + \alpha_\parallel
            \nabla_\parallel \phi \right) \right) = \frac{1}{\varepsilon_i} \sum_s \frac{Z_s}{Z_i} \iint
            (f_s - f_{0,s}) B^*_{\parallel,s} \,\textrm d v_\parallel \textrm d \mu\,,\qquad P = 1 + \frac{m_e
            n_{0,e}}{m_i n_{0,i}}\,.

        The notation is that of :class:`~struphy.models.DriftKineticAmpere`. With charge continuity the model has the
        dynamics of :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies`; for :math:`\lambda = 0` and
        :math:`\alpha_\parallel = 0` (the standard model) :math:`E_\parallel` has no evolution equation (a
        constraint), :math:`\alpha_\parallel > 0` regularizes it.

        **Conserved quantities** (for :math:`\nabla |B_0| = 0`, periodic boundaries or :math:`\phi = 0` at the
        boundary): the energy

        .. math::

            \frac{\varepsilon_i^2 \lambda_i^2}{2} \int |\mathbf E|^2 \,\textrm d \mathbf x
            + \frac{\chi}{2} \int \frac{n_0}{|\mathbf B_0|^2} \left( |\mathbf E_\perp|^2
            + \alpha_\parallel E_\parallel^2 \right) \textrm d \mathbf x
            + \sum_s \varepsilon_s^2 \kappa_s^2 \iiint f_s B^*_{\parallel,s} \left( \frac{v_\parallel^2}{2}
            + \mu |B_0| \right) \textrm d v_\parallel \textrm d \mu \,\textrm d \mathbf x\,.
        """

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:** those of
        :class:`~struphy.models.DriftKineticAmpere` (``en_f`` summed over both species) and the lost markers of the
        electrons, ``n_lost_particles_e``."""

    @classmethod
    def doc_long_description(cls):
        r"""Electrostatic drift kinetics with kinetic electrons in the field formulation: the potential is evolved by
        Ampère's law (tested with gradients) in one implicit, energy-conserving step with the parallel motion of both
        species, instead of being solved from the charge at every instant as in
        :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies`. In the quasi-neutral limit without
        regularization (``lam = alpha_par = 0``) the parallel field is a constraint (a DAE), fixed by the parallel
        particle response in the Schur system; with ``alpha_par > 0`` it has an evolution equation and can be
        stepped explicitly (``algo="explicit"``), limited by the regularization mode
        :math:`\omega_\textnormal{LH}/\sqrt{\alpha_\parallel}` instead of the unbounded :math:`\omega_H` mode."""

    @classmethod
    def doc_examples(cls):
        r"""Create the model with the mass ratio 200, standard model (constraint) and the regularized one with
        explicit time stepping:

        .. code-block:: python

            from struphy.models import DriftKineticAmpereTwoSpecies

            model = DriftKineticAmpereTwoSpecies(mass_number=2.0, mass_number_e=2.0 / 200)
            prop = model.propagators.coupling
            prop.options = prop.Options(lam=0.0, alpha_par=0.0)

            model = DriftKineticAmpereTwoSpecies(mass_number=2.0, mass_number_e=2.0 / 200)
            prop = model.propagators.coupling
            prop.options = prop.Options(lam=0.0, alpha_par=1.0, algo="explicit", matrix_free=True)
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - electrostatic drift waves and ion-temperature-gradient modes with kinetic electrons in the field formulation
        - the comparison with the quasi-neutrality formulation
          (:class:`~struphy.models.DriftKineticElectrostaticTwoSpecies`) and of the standard and regularized model"""
