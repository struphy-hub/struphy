from struphy.io.options import BaseUnits
from struphy.models.mhd import MHD
from struphy.models.variables import FEECVariable
from struphy.propagators.variational_resistivity import VariationalResistivity
from struphy.propagators.variational_viscosity import VariationalViscosity


class ViscoResistiveMHD(MHD):
    r"""Visco-resistive (non-linear) MHD with the entropy, discretized with a variational method.

    :class:`~struphy.models.MHD` plus viscosity and resistivity, whose heat goes into the entropy. Formerly
    ``VariationalMHD`` (with its default ``with_viscosity=True, with_resistivity=True``).

    Parameters
    ----------
    base_units : BaseUnits
        Base units for normalization (default: BaseUnits()).
    mass_number : float
        Mass number (in units of the proton mass) of the fluid species (default: 1.0).
    divdiv_alpha : float
        Coefficient alpha >= 0 of the div-div regularization of the kinetic energy (default: 0.0), see
        :class:`~struphy.models.CompressibleFluid`.
    """

    ## propagators

    class Propagators(MHD.Propagators):
        """The propagators of :class:`~struphy.models.MHD` plus the viscosity and resistivity steps.

        Parameters
        ----------
        rho : FEECVariable, optional
            The mass density.
        divdiv_alpha : float
            Coefficient of the div-div regularization of the kinetic energy.
        **kwargs
            Passed to :class:`MHD.Propagators <struphy.models.MHD.Propagators>`.
        """

        def __init__(self, rho: FEECVariable = None, divdiv_alpha: float = 0.0, **kwargs):
            super().__init__(rho=rho, divdiv_alpha=divdiv_alpha, **kwargs)
            self.variat_viscous = VariationalViscosity(rho=rho, divdiv_alpha=divdiv_alpha)
            self.variat_resist = VariationalResistivity(rho=rho)

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    propagators: Propagators

    ## abstract methods

    def __init__(self, base_units: BaseUnits = BaseUnits(), mass_number: float = 1.0, divdiv_alpha: float = 0.0):
        # 0. store input parameters (before super().__init__, the first call wins)
        self._store_params(locals())
        super().__init__(base_units=base_units, mass_number=mass_number, divdiv_alpha=divdiv_alpha)

    def _link_propagator_variables(self):
        """:meta private:"""
        super()._link_propagator_variables()
        props = self.propagators
        props.variat_viscous.variables.s = self.fluid.entropy
        props.variat_viscous.variables.u = self.fluid.velocity
        props.variat_resist.variables.s = self.fluid.entropy
        props.variat_resist.variables.b = self.em_fields.b_field

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The equations of :class:`~struphy.models.MHD` with viscosity and resistivity, whose heat goes into the entropy:

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u})
            + \rho \nabla \frac{\partial (\rho\, \mathcal{U})}{\partial \rho}
            + s \nabla \frac{\partial (\rho\, \mathcal{U})}{\partial s}
            + \mathbf{B} \times \nabla \times \mathbf{B}
            - \nabla \cdot \left( (\mu + \mu_a(\mathbf{x})) \nabla \mathbf{u} \right) &= 0\,,

            \partial_t s + \nabla \cdot (s \mathbf{u}) &= \frac{1}{T} \left( (\mu + \mu_a(\mathbf{x}))
            |\nabla \mathbf{u}|^2 + (\eta + \eta_a(\mathbf{x})) |\nabla \times \mathbf{B}|^2 \right),

            \partial_t \mathbf{B} + \nabla \times (\mathbf{B} \times \mathbf{u})
            + \nabla \times (\eta + \eta_a(\mathbf{x})) \nabla \times \mathbf{B} &= 0\,,

        with the ideal gas :math:`\rho\, \mathcal U(\rho, s) = \rho^\gamma \exp(s / \rho)`, the temperature
        :math:`T = \partial (\rho\, \mathcal U) / \partial s`, the viscosity :math:`\mu`, the resistivity :math:`\eta`
        and the artificial coefficients :math:`\mu_a(\mathbf{x})`, :math:`\eta_a(\mathbf{x})`.

        **Conserved quantities** (periodic boundary conditions, or :math:`\mathbf u = 0` and
        :math:`\mathbf B \times \mathbf n = 0` on the boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            H = \int_\Omega \left( \rho \frac{|\mathbf u|^2}{2} + \rho\, \mathcal U(\rho, s)
            + \frac{|\mathbf B|^2}{2} \right) \textrm d \mathbf x \ (+ \text{the div-div energy})\,;

        the total entropy :math:`\int_\Omega s \,\textrm d \mathbf x` grows.
        """

    @classmethod
    def doc_normalization(cls):
        r"""As :class:`~struphy.models.MHD`: Alfvén-speed normalization with the entropy-based thermodynamic units."""

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Kinetic energy: ``en_U``
        - Internal energy: ``en_thermo``
        - Magnetic energy: ``en_B`` (formerly ``en_mag``)
        - Div-div part of the kinetic energy (only for ``divdiv_alpha > 0``): ``en_divdiv``
        - Total energy: ``en_tot`` (conserved)
        - Total mass: ``dens_tot`` (conserved); total entropy: ``entr_tot`` (grows)
        - Divergence diagnostic: ``tot_div_B``"""

    @classmethod
    def doc_long_description(cls):
        r"""Nonlinear dissipative MHD in the entropy formulation: the viscous and resistive heating keeps the total
        energy constant."""

    @classmethod
    def doc_examples(cls):
        r"""Create the visco-resistive MHD model:

        .. code-block:: python

            from struphy.models import ViscoResistiveMHD

            model = ViscoResistiveMHD()
            model.fluid.entropy
            model.em_fields.b_field
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - nonlinear dissipative MHD simulations
        - studies where viscosity and resistivity matter (for one of them only, set the other coefficient to zero)"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - ideal MHD (use :class:`~struphy.models.MHD`)
        - kinetic or hybrid particle effects"""
