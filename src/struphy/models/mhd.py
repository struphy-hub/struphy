from struphy.io.options import BaseUnits
from struphy.models.compressible_fluid import CompressibleFluid
from struphy.models.scalars import BilinearEnergyFEEC, FunctionScalarFEEC, Scalar
from struphy.models.species import FieldSpecies
from struphy.models.variables import FEECVariable
from struphy.propagators.base import Propagator
from struphy.propagators.variational_mag_field_evolve import VariationalMagFieldEvolve


class MHD(CompressibleFluid):
    r"""Ideal (non-linear) MHD with the entropy, discretized with a variational method.

    :class:`~struphy.models.CompressibleFluid` plus the magnetic field (induction equation and Lorentz force). Parent of
    :class:`~struphy.models.ViscoResistiveMHD`. Formerly ``VariationalMHD(with_viscosity=False,
    with_resistivity=False)``.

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

    # the species of the fluid was named "mhd" in VariationalMHD
    _renamed_species = {"mhd": "fluid"}

    ## species

    class EMFields(FieldSpecies):
        """The magnetic field (2-form)."""

        def __init__(self):
            self.b_field = FEECVariable(space="Hdiv")
            self.init_variables()

    ## propagators

    class Propagators(CompressibleFluid.Propagators):
        """The propagators of :class:`~struphy.models.CompressibleFluid` plus the magnetic field step (induction
        equation and Lorentz force).

        Parameters
        ----------
        divdiv_alpha : float
            Coefficient of the div-div regularization of the kinetic energy.
        **kwargs
            Passed to :class:`CompressibleFluid.Propagators <struphy.models.CompressibleFluid.Propagators>`.
        """

        def __init__(self, divdiv_alpha: float = 0.0, **kwargs):
            super().__init__(divdiv_alpha=divdiv_alpha, **kwargs)
            self.variat_mag = VariationalMagFieldEvolve(divdiv_alpha=divdiv_alpha)

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    em_fields: EMFields
    propagators: Propagators

    ## abstract methods

    def __init__(self, base_units: BaseUnits = BaseUnits(), mass_number: float = 1.0, divdiv_alpha: float = 0.0):
        # 0. store input parameters (before super().__init__, the first call wins)
        self._store_params(locals())
        super().__init__(base_units=base_units, mass_number=mass_number, divdiv_alpha=divdiv_alpha)

    def _create_species(self):
        """:meta private:"""
        super()._create_species()
        self.em_fields = self.EMFields()

    def _link_propagator_variables(self):
        """:meta private:"""
        super()._link_propagator_variables()
        props = self.propagators
        props.variat_mag.variables.u = self.fluid.velocity
        props.variat_mag.variables.b = self.em_fields.b_field

    def _energies(self) -> dict[str, Scalar]:
        """:meta private:"""
        return {**super()._energies(), "en_B": BilinearEnergyFEEC(self.em_fields.b_field)}

    def _create_scalars(self) -> dict[str, Scalar]:
        """:meta private:"""
        return {**super()._create_scalars(), "tot_div_B": FunctionScalarFEEC(self._compute_tot_div_B)}

    def post_allocate(self):
        """:meta private:"""
        super().post_allocate()
        self._tmp_div_B = Propagator.derham.V3pol.zeros()

    def _compute_tot_div_B(self):
        """The squared L2 norm of div B.

        :meta private:"""
        div_B = Propagator.derham.div.dot(self.em_fields.b_field.spline.vector, out=self._tmp_div_B)
        return Propagator.mass_ops.M3.dot_inner(div_B, div_B)

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The equations of :class:`~struphy.models.CompressibleFluid` with the magnetic field :math:`\mathbf B`:

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u})
            + \rho \nabla \frac{\partial (\rho\, \mathcal{U})}{\partial \rho}
            + s \nabla \frac{\partial (\rho\, \mathcal{U})}{\partial s}
            + \mathbf{B} \times \nabla \times \mathbf{B} &= 0\,,

            \partial_t s + \nabla \cdot (s \mathbf{u}) &= 0\,,

            \partial_t \mathbf{B} + \nabla \times (\mathbf{B} \times \mathbf{u}) &= 0\,,

        with the ideal gas :math:`\rho\, \mathcal U(\rho, s) = \rho^\gamma \exp(s / \rho)`. The div-div regularization
        (``divdiv_alpha``) is that of :class:`~struphy.models.CompressibleFluid`.

        **Conserved quantities** (periodic boundary conditions, or :math:`\mathbf u = 0` and
        :math:`\mathbf B \cdot \mathbf n = 0` on the boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            S = \int_\Omega s \,\textrm d \mathbf x\,, \qquad
            H = \int_\Omega \left( \rho \frac{|\mathbf u|^2}{2} + \rho\, \mathcal U(\rho, s)
            + \frac{|\mathbf B|^2}{2} \right) \textrm d \mathbf x \ (+ \text{the div-div energy})\,,

        and :math:`\nabla \cdot \mathbf B = 0` if it holds initially.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The model uses Alfvén-speed normalization together with the entropy-based thermodynamic units of
        :class:`~struphy.models.CompressibleFluid`."""

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Kinetic energy: ``en_U``
        - Internal energy: ``en_thermo``
        - Magnetic energy: ``en_B`` :math:`= \int |\mathbf B|^2/2` (formerly ``en_mag``)
        - Div-div part of the kinetic energy (only for ``divdiv_alpha > 0``): ``en_divdiv``
        - Total energy: ``en_tot`` (conserved)
        - Total mass and entropy: ``dens_tot``, ``entr_tot`` (conserved)
        - Divergence diagnostic: ``tot_div_B`` :math:`= \| \nabla \cdot \mathbf B \|^2_{L^2}`"""

    @classmethod
    def doc_long_description(cls):
        r"""Ideal MHD in the entropy formulation, discretized variationally: the Lorentz force is the variation of the
        magnetic energy, and the discrete energy is conserved. :class:`~struphy.models.ViscoResistiveMHD` adds
        viscosity and resistivity."""

    @classmethod
    def doc_examples(cls):
        r"""Create the ideal MHD model:

        .. code-block:: python

            from struphy.models import MHD

            model = MHD()
            model.fluid.density
            model.fluid.velocity
            model.fluid.entropy
            model.em_fields.b_field
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - nonlinear ideal MHD (e.g. the Orszag-Tang vortex, MHD waves)
        - entropy-based variational MHD benchmarks with exact energy conservation"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - dissipative MHD (use :class:`~struphy.models.ViscoResistiveMHD`)
        - kinetic or hybrid particle effects
        - linear perturbation studies around an equilibrium (use the variational linear MHD models)"""
