from struphy.io.options import BaseUnits
from struphy.models.cold_fluid import ColdFluid
from struphy.models.scalars import BilinearEnergyFEEC, Scalar
from struphy.propagators.variational_density_evolve import VariationalDensityEvolve


class BarotropicFluid(ColdFluid):
    r"""Barotropic fluid (pressure a function of the density), discretized with a variational method.

    :class:`~struphy.models.ColdFluid` plus the force of the barotropic pressure :math:`p = \rho^2/2`. Formerly named
    ``VariationalBarotropicFluid``.

    Parameters
    ----------
    base_units : BaseUnits
        Base units for normalization (default: BaseUnits()).
    mass_number : float
        Mass number (in units of the proton mass) of the fluid species (default: 1.0).
    """

    ## propagators

    class Propagators(ColdFluid.Propagators):
        """The propagators of :class:`~struphy.models.ColdFluid`, with the barotropic variant of the density step (the
        pressure force is the variation of the internal energy with respect to the density)."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.variat_dens = VariationalDensityEvolve(model="barotropic")

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    propagators: Propagators

    ## abstract methods

    def __init__(self, base_units: BaseUnits = BaseUnits(), mass_number: float = 1.0):
        # 0. store input parameters (before super().__init__, the first call wins)
        self._store_params(locals())
        super().__init__(base_units=base_units, mass_number=mass_number)

    def _energies(self) -> dict[str, Scalar]:
        """:meta private:"""
        # internal energy int rho U(rho) = int rho^2 / 2
        return {**super()._energies(), "en_thermo": BilinearEnergyFEEC(self.fluid.density)}

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The equations of :class:`~struphy.models.ColdFluid` with the force of a barotropic pressure:

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u})
            + \rho \nabla \frac{\partial (\rho\, \mathcal{U}(\rho))}{\partial \rho} &= 0\,,

        with the internal energy per unit mass :math:`\mathcal U(\rho) = \rho/2`, i.e. the force
        :math:`-\rho \nabla \rho = -\nabla p` of the pressure :math:`p = \rho^2/2` (sound speed
        :math:`c_s = \sqrt{\rho}`).

        **Conserved quantities** (periodic boundary conditions or :math:`\mathbf u = 0` on the boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            H = \int_\Omega \left( \rho \frac{|\mathbf u|^2}{2} + \frac{\rho^2}{2} \right) \textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The flow speed is normalized with the Alfvén speed and the internal energy with the density:

        .. math::

            \hat u = \hat v_A,\qquad \hat{\mathcal U}=\hat\rho/2.
        """

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Kinetic energy: ``en_U`` :math:`= \int \rho |\mathbf u|^2/2`
        - Internal energy: ``en_thermo`` :math:`= \int \rho^2/2`
        - Total energy: ``en_tot`` (conserved)
        - Total mass: ``dens_tot`` :math:`= \int \rho` (conserved)"""

    @classmethod
    def doc_long_description(cls):
        r"""The simplest compressible model of the variational fluid family: density and velocity only, with a
        barotropic closure instead of an equation for the entropy or the pressure."""

    @classmethod
    def doc_examples(cls):
        r"""Create the barotropic fluid model:

        .. code-block:: python

            from struphy.models import BarotropicFluid

            model = BarotropicFluid()
            model.fluid.density
            model.fluid.velocity
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - barotropic compressible flow, sound waves (:math:`\omega = k \sqrt{\rho_0}`)
        - testing the variational density and momentum steps with a pressure force"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - non-barotropic thermodynamics (use :class:`~struphy.models.CompressibleFluid`)
        - magnetic-field dynamics
        - viscous or resistive effects"""
