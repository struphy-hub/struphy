from struphy.io.options import BaseUnits
from struphy.models.mhd_with_p import MHDWithP
from struphy.models.variables import FEECVariable
from struphy.propagators.variational_resistivity import VariationalResistivity
from struphy.propagators.variational_viscosity import VariationalViscosity


class ViscoResistiveMHDWithP(MHDWithP):
    r"""Visco-resistive (non-linear) MHD with the pressure, discretized with a variational method.

    :class:`~struphy.models.MHDWithP` plus viscosity and resistivity, whose heat goes into the pressure. Formerly
    ``VariationalMHD_with_p`` (with its default ``with_viscosity=True, with_resistivity=True``).

    Parameters
    ----------
    base_units : BaseUnits
        Base units for normalization (default: BaseUnits()).
    mass_number : float
        Mass number (in units of the proton mass) of the fluid species (default: 1.0).
    """

    ## propagators

    class Propagators(MHDWithP.Propagators):
        """The propagators of :class:`~struphy.models.MHDWithP` plus the viscosity and resistivity steps (pressure
        variants).

        Parameters
        ----------
        rho : FEECVariable, optional
            The mass density.
        **kwargs
            Passed to :class:`MHDWithP.Propagators <struphy.models.MHDWithP.Propagators>`.
        """

        def __init__(self, rho: FEECVariable = None, **kwargs):
            super().__init__(**kwargs)
            self.variat_viscous = VariationalViscosity(rho=rho, model="full_p")
            self.variat_resist = VariationalResistivity(rho=rho, model="full_p")

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    propagators: Propagators

    ## abstract methods

    def __init__(self, base_units: BaseUnits = BaseUnits(), mass_number: float = 1.0):
        # 0. store input parameters (before super().__init__, the first call wins)
        self._store_params(locals())
        super().__init__(base_units=base_units, mass_number=mass_number)

    def _propagator_args(self) -> dict:
        """:meta private:"""
        return {**super()._propagator_args(), "rho": self.fluid.density}

    def _link_propagator_variables(self):
        """:meta private:"""
        super()._link_propagator_variables()
        props = self.propagators
        props.variat_viscous.variables.s = self.fluid.pressure
        props.variat_viscous.variables.u = self.fluid.velocity
        props.variat_resist.variables.s = self.fluid.pressure
        props.variat_resist.variables.b = self.em_fields.b_field

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The equations of :class:`~struphy.models.MHDWithP` with viscosity and resistivity, whose heat goes into the
        pressure:

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u})
            + \frac{1}{\gamma - 1} \nabla p + \mathbf{B} \times \nabla \times \mathbf{B}
            - \nabla \cdot \left( (\mu + \mu_a(\mathbf{x})) \nabla \mathbf{u} \right) &= 0\,,

            \partial_t p + \mathbf u \cdot \nabla p + \gamma p \nabla \cdot \mathbf u &= \frac{1}{\gamma - 1}
            \left( (\mu + \mu_a(\mathbf{x})) |\nabla \mathbf{u}|^2 + (\eta + \eta_a(\mathbf{x}))
            |\nabla \times \mathbf{B}|^2 \right),

            \partial_t \mathbf{B} + \nabla \times (\mathbf{B} \times \mathbf{u})
            + \nabla \times (\eta + \eta_a(\mathbf{x})) \nabla \times \mathbf{B} &= 0\,,

        with the viscosity :math:`\mu`, the resistivity :math:`\eta` and the artificial coefficients
        :math:`\mu_a(\mathbf{x})`, :math:`\eta_a(\mathbf{x})`.

        **Conserved quantities** (periodic boundary conditions, or :math:`\mathbf u = 0` and
        :math:`\mathbf B \times \mathbf n = 0` on the boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            H = \int_\Omega \left( \rho \frac{|\mathbf u|^2}{2} + \frac{p}{\gamma - 1}
            + \frac{|\mathbf B|^2}{2} \right) \textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""As :class:`~struphy.models.MHDWithP`: the characteristic flow speed is the Alfvén speed."""

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Kinetic energy: ``en_U``
        - Internal energy: ``en_thermo``
        - Magnetic energy: ``en_B`` (formerly ``en_mag``)
        - Total energy: ``en_tot`` (conserved)
        - Total mass: ``dens_tot`` (conserved)
        - Divergence diagnostic: ``tot_div_B``"""

    @classmethod
    def doc_long_description(cls):
        r"""Nonlinear dissipative MHD in the pressure formulation; the viscous and resistive heating keeps the total
        energy constant."""

    @classmethod
    def doc_examples(cls):
        r"""Create the visco-resistive MHD model with the pressure:

        .. code-block:: python

            from struphy.models import ViscoResistiveMHDWithP

            model = ViscoResistiveMHDWithP()
            model.fluid.pressure
            model.em_fields.b_field
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - nonlinear dissipative MHD in the pressure formulation
        - comparison with the entropy- and q-based dissipative models"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - ideal MHD (use :class:`~struphy.models.MHDWithP`)
        - kinetic plasma physics"""
