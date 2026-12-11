from struphy.io.options import BaseUnits
from struphy.models.compressible_fluid import CompressibleFluid
from struphy.models.variables import FEECVariable
from struphy.propagators.variational_viscosity import VariationalViscosity


class ViscousFluid(CompressibleFluid):
    r"""Viscous compressible fluid (Navier-Stokes equations with an entropy equation), discretized with a variational
    method.

    :class:`~struphy.models.CompressibleFluid` plus viscosity, whose heat goes into the entropy.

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

    class Propagators(CompressibleFluid.Propagators):
        """The propagators of :class:`~struphy.models.CompressibleFluid` plus the viscosity step.

        Parameters
        ----------
        rho : FEECVariable, optional
            The mass density.
        divdiv_alpha : float
            Coefficient of the div-div regularization of the kinetic energy.
        **kwargs
            Passed to :class:`CompressibleFluid.Propagators <struphy.models.CompressibleFluid.Propagators>`.
        """

        def __init__(self, rho: FEECVariable = None, divdiv_alpha: float = 0.0, **kwargs):
            super().__init__(rho=rho, divdiv_alpha=divdiv_alpha, **kwargs)
            self.variat_viscous = VariationalViscosity(rho=rho, divdiv_alpha=divdiv_alpha)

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

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The equations of :class:`~struphy.models.CompressibleFluid` with viscosity, whose heat goes into the entropy:

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u})
            + \rho \nabla \frac{\partial (\rho\, \mathcal{U})}{\partial \rho}
            + s \nabla \frac{\partial (\rho\, \mathcal{U})}{\partial s}
            - \nabla \cdot \left( (\mu + \mu_a(\mathbf{x})) \nabla \mathbf{u} \right) &= 0\,,

            \partial_t s + \nabla \cdot (s \mathbf{u})
            &= \frac{1}{T} (\mu + \mu_a(\mathbf{x})) |\nabla \mathbf{u}|^2\,,

        with the ideal gas :math:`\rho\, \mathcal U(\rho, s) = \rho^\gamma \exp(s / \rho)`, the temperature
        :math:`T = \partial (\rho\, \mathcal U) / \partial s`, the viscosity :math:`\mu` and an artificial viscosity
        :math:`\mu_a(\mathbf{x})`.

        **Conserved quantities** (periodic boundary conditions or :math:`\mathbf u = 0` on the boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            H = \int_\Omega \left( \rho \frac{|\mathbf u|^2}{2} + \rho\, \mathcal U(\rho, s) \right) \textrm d \mathbf x
            \ (+ \text{the div-div energy})\,;

        the total entropy :math:`\int_\Omega s \,\textrm d \mathbf x` grows.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The model uses Alfvén-speed scaling for the velocity and entropy-based thermodynamic units for the
        internal-energy closure, as :class:`~struphy.models.CompressibleFluid`."""

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Kinetic energy: ``en_U``
        - Internal energy: ``en_thermo``
        - Div-div part of the kinetic energy (only for ``divdiv_alpha > 0``): ``en_divdiv``
        - Total energy: ``en_tot`` (conserved)
        - Total mass: ``dens_tot`` (conserved); total entropy: ``entr_tot`` (grows)"""

    @classmethod
    def doc_long_description(cls):
        r"""The viscous member of the variational fluid family: compressible hydrodynamics with entropy transport and
        viscous heating, without magnetic field. The viscous heating keeps the total energy constant."""

    @classmethod
    def doc_examples(cls):
        r"""Create the viscous fluid model:

        .. code-block:: python

            from struphy.models import ViscousFluid

            model = ViscousFluid()
            model.fluid.density
            model.fluid.velocity
            model.fluid.entropy
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - nonlinear viscous compressible hydrodynamics
        - entropy-based Navier-Stokes benchmarks"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - magnetic or MHD dynamics (use :class:`~struphy.models.ViscoResistiveMHD`)
        - inviscid flow (use :class:`~struphy.models.CompressibleFluid`)"""
