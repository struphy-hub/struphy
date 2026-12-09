from struphy.io.options import BaseUnits
from struphy.models.mhd_with_q import MHDWithQ
from struphy.models.variables import FEECVariable
from struphy.propagators.variational_resistivity import VariationalResistivity
from struphy.propagators.variational_viscosity import VariationalViscosity


class ViscoResistiveMHDWithQ(MHDWithQ):
    r"""Visco-resistive (non-linear) MHD with :math:`q = \sqrt{p}`, discretized with a variational method.

    :class:`~struphy.models.MHDWithQ` plus viscosity and resistivity, whose heat goes into :math:`q`. Formerly
    ``VariationalMHD_with_q`` (with its default ``with_viscosity=True, with_resistivity=True``).

    Parameters
    ----------
    base_units : BaseUnits
        Base units for normalization (default: BaseUnits()).
    mass_number : float
        Mass number (in units of the proton mass) of the fluid species (default: 1.0).
    """

    ## propagators

    class Propagators(MHDWithQ.Propagators):
        """The propagators of :class:`~struphy.models.MHDWithQ` plus the viscosity and resistivity steps (q variants).

        Parameters
        ----------
        rho : FEECVariable, optional
            The mass density.
        **kwargs
            Passed to :class:`MHDWithQ.Propagators <struphy.models.MHDWithQ.Propagators>`.
        """

        def __init__(self, rho: FEECVariable = None, **kwargs):
            super().__init__(**kwargs)
            self.variat_viscous = VariationalViscosity(rho=rho, model="full_q")
            self.variat_resist = VariationalResistivity(rho=rho, model="full_q")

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
        props.variat_viscous.variables.s = self.fluid.sqrt_p
        props.variat_viscous.variables.u = self.fluid.velocity
        props.variat_resist.variables.s = self.fluid.sqrt_p
        props.variat_resist.variables.b = self.em_fields.b_field

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The equations of :class:`~struphy.models.MHDWithQ` with viscosity and resistivity, whose heat goes into
        :math:`q`:

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u})
            + \frac{2 q}{\gamma - 1} \nabla q + \mathbf{B} \times \nabla \times \mathbf{B}
            - \nabla \cdot \left( (\mu + \mu_a(\mathbf{x})) \nabla \mathbf{u} \right) &= 0\,,

            \partial_t q + \nabla \cdot (q \mathbf{u}) + \left( \frac{\gamma}{2} - 1 \right) q \nabla \cdot \mathbf{u}
            &= \frac{2 q}{\gamma - 1} \left( (\mu + \mu_a(\mathbf{x})) |\nabla \mathbf{u}|^2
            + (\eta + \eta_a(\mathbf{x})) |\nabla \times \mathbf{B}|^2 \right),

            \partial_t \mathbf{B} + \nabla \times (\mathbf{B} \times \mathbf{u})
            + \nabla \times (\eta + \eta_a(\mathbf{x})) \nabla \times \mathbf{B} &= 0\,,

        with the viscosity :math:`\mu`, the resistivity :math:`\eta` and the artificial coefficients
        :math:`\mu_a(\mathbf{x})`, :math:`\eta_a(\mathbf{x})`.

        **Conserved quantities** (periodic boundary conditions, or :math:`\mathbf u = 0` and
        :math:`\mathbf B \times \mathbf n = 0` on the boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            H = \int_\Omega \left( \rho \frac{|\mathbf u|^2}{2} + \frac{q^2}{\gamma - 1}
            + \frac{|\mathbf B|^2}{2} \right) \textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""As :class:`~struphy.models.MHDWithQ`: the flow variables are normalized with the Alfvén speed."""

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
        r"""Nonlinear dissipative MHD in the q formulation; the viscous and resistive heating keeps the total energy
        constant."""

    @classmethod
    def doc_examples(cls):
        r"""Create the visco-resistive MHD model with q:

        .. code-block:: python

            from struphy.models import ViscoResistiveMHDWithQ

            model = ViscoResistiveMHDWithQ()
            model.fluid.sqrt_p
            model.em_fields.b_field
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - nonlinear dissipative MHD in the q formulation
        - comparison with the p- and entropy-based dissipative models"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - ideal MHD (use :class:`~struphy.models.MHDWithQ`)
        - kinetic or hybrid particle physics"""
