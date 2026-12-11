from struphy.feec.mass import L2Projector
from struphy.io.options import BaseUnits
from struphy.models.cold_fluid import ColdFluid
from struphy.models.scalars import BilinearEnergyFEEC, FunctionScalarFEEC, Scalar
from struphy.models.species import DiagnosticSpecies, FieldSpecies
from struphy.models.utils import div_b_squared
from struphy.models.variables import FEECVariable
from struphy.propagators.base import Propagator
from struphy.propagators.variational_density_evolve import VariationalDensityEvolve
from struphy.propagators.variational_pb_evolve import VariationalPBEvolve


class MHDWithP(ColdFluid):
    r"""Ideal (non-linear) MHD with the pressure, discretized with a variational method.

    :class:`~struphy.models.ColdFluid` plus the pressure and the magnetic field (one coupled step for the pressure
    force, the Lorentz force and the transport of the pressure and the field). Parent of
    :class:`~struphy.models.ViscoResistiveMHDWithP`. Formerly ``VariationalMHD_with_p(with_viscosity=False,
    with_resistivity=False)``.

    Parameters
    ----------
    base_units : BaseUnits
        Base units for normalization (default: BaseUnits()).
    mass_number : float
        Mass number (in units of the proton mass) of the fluid species (default: 1.0).
    """

    # the species of the fluid was named "mhd" in VariationalMHD_with_p
    _renamed_species = {"mhd": "fluid"}

    ## species

    class Fluid(ColdFluid.Fluid):
        """The fluid of :class:`~struphy.models.ColdFluid` plus the pressure (3-form)."""

        def __init__(self, mass_number: float = 1.0):
            super().__init__(mass_number=mass_number)
            self.pressure = FEECVariable(space="L2")
            self.init_variables(mass_number=mass_number)

    class EMFields(FieldSpecies):
        """The magnetic field (2-form)."""

        def __init__(self):
            self.b_field = FEECVariable(space="Hdiv")
            self.init_variables()

    class Diagnostics(DiagnosticSpecies):
        """The divergence and the 2-form of the velocity, computed by the pressure step."""

        def __init__(self):
            self.div_u = FEECVariable(space="L2")
            self.u2 = FEECVariable(space="Hdiv")
            self.init_variables()

    ## propagators

    class Propagators(ColdFluid.Propagators):
        """The propagators of :class:`~struphy.models.ColdFluid`, with the pressure variant of the density step, plus
        the coupled step of the velocity, the pressure and the magnetic field.

        Parameters
        ----------
        div_u, u2 : FEECVariable, optional
            Diagnostics: the divergence and the 2-form of the velocity.
        **kwargs
            Passed to :class:`ColdFluid.Propagators <struphy.models.ColdFluid.Propagators>`.
        """

        def __init__(self, div_u: FEECVariable = None, u2: FEECVariable = None, **kwargs):
            super().__init__(**kwargs)
            self.variat_dens = VariationalDensityEvolve(model="full_p")
            self.variat_pb = VariationalPBEvolve(div_u=div_u, u2=u2, model="full_p")

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    fluid: Fluid
    em_fields: EMFields
    diagnostics: Diagnostics
    propagators: Propagators

    _newton_momentum_advection = False

    ## abstract methods

    def __init__(self, base_units: BaseUnits = BaseUnits(), mass_number: float = 1.0):
        # 0. store input parameters (before super().__init__, the first call wins)
        self._store_params(locals())
        super().__init__(base_units=base_units, mass_number=mass_number)

    def _create_species(self):
        """:meta private:"""
        super()._create_species()
        self.em_fields = self.EMFields()
        self.diagnostics = self.Diagnostics()

    def _propagator_args(self) -> dict:
        """:meta private:"""
        return {**super()._propagator_args(), "div_u": self.diagnostics.div_u, "u2": self.diagnostics.u2}

    def _link_propagator_variables(self):
        """:meta private:"""
        super()._link_propagator_variables()
        props = self.propagators
        props.variat_pb.variables.u = self.fluid.velocity
        props.variat_pb.variables.p = self.fluid.pressure
        props.variat_pb.variables.b = self.em_fields.b_field

    def _energies(self) -> dict[str, Scalar]:
        """:meta private:"""
        return {
            **super()._energies(),
            "en_thermo": FunctionScalarFEEC(self._compute_en_thermo),
            "en_B": BilinearEnergyFEEC(self.em_fields.b_field),
        }

    def _create_scalars(self) -> dict[str, Scalar]:
        """:meta private:"""
        return {**super()._create_scalars(), "tot_div_B": FunctionScalarFEEC(self._compute_tot_div_B)}

    def post_allocate(self):
        """:meta private:"""
        super().post_allocate()
        # L2 dofs of sqrt(g), the linear form of the integral over the domain of a 3-form:
        # p . vol_dofs = int p^3 d eta = int p dx (the pressure linear form of VariationalPBEvolve, up to -1/(gamma-1))
        self._vol_dofs = L2Projector("L2", Propagator.mass_ops).get_dofs(Propagator.domain.jacobian_det)
        self._tmp_div_B = Propagator.derham.V3pol.zeros()

    def _compute_en_thermo(self):
        """The internal energy int p/(gamma - 1) dx.

        :meta private:"""
        p = self.fluid.pressure.spline.vector
        return p.inner(self._vol_dofs) / (self.propagators.variat_pb.options.gamma - 1.0)

    def _compute_tot_div_B(self):
        """:meta private:"""
        return div_b_squared(self.em_fields.b_field, self._tmp_div_B)

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The equations of :class:`~struphy.models.ColdFluid` with the pressure :math:`p` and the magnetic field
        :math:`\mathbf B`:

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u})
            + \nabla p + \mathbf{B} \times \nabla \times \mathbf{B} &= 0\,,

            \partial_t p + \mathbf u \cdot \nabla p + \gamma p \nabla \cdot \mathbf u &= 0\,,

            \partial_t \mathbf{B} + \nabla \times (\mathbf{B} \times \mathbf{u}) &= 0\,,

        with the adiabatic index :math:`\gamma` (the pressure force is the variation of the internal energy
        :math:`\int p/(\gamma - 1)` under the transport of :math:`p`).

        **Conserved quantities** (periodic boundary conditions, or :math:`\mathbf u = 0` and
        :math:`\mathbf B \cdot \mathbf n = 0` on the boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            H = \int_\Omega \left( \rho \frac{|\mathbf u|^2}{2} + \frac{p}{\gamma - 1}
            + \frac{|\mathbf B|^2}{2} \right) \textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The characteristic flow speed is the Alfvén speed,

        .. math::

            \hat u = \hat v_A.
        """

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Kinetic energy: ``en_U``
        - Internal energy: ``en_thermo`` :math:`= \int p/(\gamma - 1)`
        - Magnetic energy: ``en_B`` (formerly ``en_mag``)
        - Total energy: ``en_tot`` (conserved)
        - Total mass: ``dens_tot`` (conserved)
        - Divergence diagnostic: ``tot_div_B``"""

    @classmethod
    def doc_long_description(cls):
        r"""Ideal MHD in the pressure formulation. It is the counterpart of the entropy (:class:`~struphy.models.MHD`)
        and :math:`q = \sqrt{p}` (:class:`~struphy.models.MHDWithQ`) formulations when the pressure is preferred as the
        thermodynamic variable. :class:`~struphy.models.ViscoResistiveMHDWithP` adds viscosity and resistivity."""

    @classmethod
    def doc_examples(cls):
        r"""Create the ideal MHD model with the pressure:

        .. code-block:: python

            from struphy.models import MHDWithP

            model = MHDWithP()
            model.fluid.pressure
            model.em_fields.b_field
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - nonlinear ideal MHD in the pressure formulation
        - comparison with the entropy- and q-based models"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - dissipative MHD (use :class:`~struphy.models.ViscoResistiveMHDWithP`)
        - kinetic plasma physics
        - linear perturbation studies (use the variational linear MHD models)"""
