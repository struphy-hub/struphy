from struphy import BaseUnits
from struphy.models.drift_kinetic_ampere import DriftKineticAmpere


class DriftKineticAmpereAdiabatic(DriftKineticAmpere):
    r"""Electrostatic drift-kinetic equation for one ion species with adiabatic electrons, coupled to Ampère's law in
    weak gradient form, in the thermal normalization, with an implicit (or explicit), energy conserving field-particle
    coupling.

    Extends :class:`~struphy.models.DriftKineticAmpere` by the adiabatic electron response
    :math:`\frac{1}{Z \varepsilon^2} \frac{n_0}{T_0} \phi` (no flux-surface average) in the quasi-neutrality equation,
    i.e. its time derivative in Ampère's law. It is the field formulation of
    :class:`~struphy.models.DriftKineticElectrostaticAdiabatic` (with ``which_geometry=None``).

    Parameters
    ----------
    base_units: BaseUnits
        Base units for normalization (default: ``BaseUnits(kBT=1.0)``).
    charge_number: int
        Charge number of the ions (default: 1)
    mass_number: float
        Mass number of the ions (default: 1.0)
    epsilon: float, optional
        Normalized cyclotron period. If None, computed from units and charge/mass numbers.
    lam: float, optional
        Cyclotron frequency × length unit / speed of light. If None, computed from units.
    kappa: float, optional
        Plasma frequency × length unit / speed of light. If None, computed from units.
    """

    ## additional propagators

    class Propagators(DriftKineticAmpere.Propagators):
        """Propagators of :class:`~struphy.models.DriftKineticAmpere` with the adiabatic electron response in the
        coupling step (constructor argument ``adiabatic_electrons=True`` of
        :class:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling`).

        Parameters
        ----------
        **kwargs
            Passed to :class:`DriftKineticAmpere.Propagators <struphy.models.DriftKineticAmpere.Propagators>`.
        """

        def __init__(self, **kwargs):
            kwargs["adiabatic_electrons"] = True
            super().__init__(**kwargs)

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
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

        # 1.-5. see DriftKineticAmpere
        super().__init__(base_units, charge_number, mass_number, epsilon, lam, kappa)

    @property
    def adiabatic_electrons(self) -> bool:
        """Adiabatic electron response (in Ampère's law and in the initial quasi-neutrality solve)."""
        return True

    ## documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The drift-kinetic equation of :class:`~struphy.models.DriftKineticAmpere` with :math:`\mathbf E = -\nabla
        \phi`, and Ampère's law in weak gradient form with the adiabatic electron response:

        .. math::

            \frac{\kappa^2}{Z} \frac{n_0}{T_0} \frac{\partial \phi}{\partial t}
            - \nabla \cdot \left[ \varepsilon^2 \lambda^2 \frac{\partial \mathbf E}{\partial t}
            + \varepsilon^2 \kappa^2 \frac{n_0}{|\mathbf B_0|^2} \left( \frac{\partial \mathbf E_\perp}{\partial t}
            + \alpha_\parallel \frac{\partial E_\parallel}{\partial t} \mathbf b_0 \right)
            + \varepsilon \kappa^2 \iint f B^*_\parallel \left( v_\parallel \frac{\mathbf B^*}{B^*_\parallel}
            + \frac{\mathbf E \times \mathbf b_0}{B^*_\parallel} \right) \textrm d v_\parallel \textrm d \mu
            \right] = 0\,,

        the time derivative of the quasi-neutrality equation with adiabatic electrons (times :math:`\varepsilon^2
        \kappa^2`), which holds at :math:`t = 0`:

        .. math::

            \frac{1}{Z \varepsilon^2} \frac{n_0}{T_0} \phi - \nabla \cdot \left( \frac{n_0}{|\mathbf B_0|^2} \left(
            \nabla_\perp \phi + \alpha_\parallel \nabla_\parallel \phi \right) \right) = \frac{1}{\varepsilon} \iint
            (f - f_0) B^*_\parallel \,\textrm d v_\parallel \textrm d \mu\,.

        :math:`T_0` is the electron temperature (pressure over density of the MHD equilibrium). Notation as in
        :class:`~struphy.models.DriftKineticAmpere`.

        **Conserved quantities** (for :math:`\nabla |B_0| = 0`, periodic boundaries or :math:`\phi = 0` at the
        boundary): the energy of :class:`~struphy.models.DriftKineticAmpere` plus the adiabatic energy
        :math:`\frac{\kappa^2}{2 Z} \int \frac{n_0}{T_0} \phi^2 \,\textrm d \mathbf x`.
        """

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:** those of
        :class:`~struphy.models.DriftKineticAmpere`; ``en_E`` contains the adiabatic energy
        :math:`\frac{\kappa^2}{2 Z} \int \frac{n_0}{T_0} \phi^2`."""

    @classmethod
    def doc_long_description(cls):
        r"""Electrostatic drift kinetics of the ions with adiabatic electrons in the field formulation: the potential
        is evolved by Ampère's law (tested with gradients, with the time derivative of the adiabatic response) in one
        implicit, energy-conserving step with the parallel ion motion, instead of being solved from the charge as in
        :class:`~struphy.models.DriftKineticElectrostaticAdiabatic`. The adiabatic term makes the operator regular
        also for ``lam = alpha_par = 0`` (no constraint)."""

    @classmethod
    def doc_examples(cls):
        r"""Create the model in the quasi-neutral limit:

        .. code-block:: python

            from struphy.models import DriftKineticAmpereAdiabatic

            model = DriftKineticAmpereAdiabatic()
            prop = model.propagators.coupling
            prop.options = prop.Options(lam=0.0, alpha_par=0.0)
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - ion-temperature-gradient modes and drift waves with adiabatic electrons in the field formulation
        - the comparison with the quasi-neutrality formulation
          (:class:`~struphy.models.DriftKineticElectrostaticAdiabatic`)"""
