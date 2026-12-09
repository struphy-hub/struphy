from struphy.io.options import BaseUnits, LiteralOptions
from struphy.models.base import StruphyModel
from struphy.models.scalars import BilinearEnergyFEEC, Scalar, SumOfScalars, VolumeFormEnergyFEEC
from struphy.models.species import FluidSpecies
from struphy.models.variables import FEECVariable
from struphy.propagators.variational_density_evolve import VariationalDensityEvolve
from struphy.propagators.variational_momentum_advection import VariationalMomentumAdvection


class ColdFluid(StruphyModel):
    r"""Cold (pressureless) fluid: free flow without forces, discretized with a variational method.

    Root of the fluid family of nonlinear variational models (:class:`~struphy.models.BarotropicFluid`,
    :class:`~struphy.models.CompressibleFluid`, :class:`~struphy.models.ViscousFluid`, :class:`~struphy.models.MHD`,
    ...), which add forces (propagators) to the free flow. Formerly named ``VariationalPressurelessFluid``.

    Parameters
    ----------
    base_units : BaseUnits
        Base units for normalization (default: BaseUnits()).
    mass_number : float
        Mass number (in units of the proton mass) of the fluid species (default: 1.0).
    """

    @classmethod
    def model_type(cls) -> LiteralOptions.ModelTypes:
        return "Fluid"

    ## species

    class Fluid(FluidSpecies):
        """The fluid: mass density (3-form) and velocity (vector field). Children add their thermodynamic variable
        after calling ``super().__init__()``, which keeps the order of the variables."""

        def __init__(self, mass_number: float = 1.0):
            self.density = FEECVariable(space="L2")
            self.velocity = FEECVariable(space="H1vec")
            self.init_variables(mass_number=mass_number)

    ## propagators

    class Propagators:
        """The density step (pressureless variant, the transport of the density by the velocity) and the advection of
        the momentum."""

        def __init__(self):
            self.variat_dens = VariationalDensityEvolve(model="pressureless")
            self.variat_mom = VariationalMomentumAdvection()

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    fluid: Fluid
    propagators: Propagators

    # the default parameter file uses the Newton iteration of the momentum advection (the Picard iteration diverges
    # for the default time step with the default background flow, a CFL-like convergence limit)
    _newton_momentum_advection = True

    ## abstract methods

    def __init__(self, base_units: BaseUnits = BaseUnits(), mass_number: float = 1.0):
        # 0. store input parameters (a model inheriting from this one stores its own before calling super().__init__)
        self._store_params(locals())

        # 1.-5. species, units, propagators, variable links and scalars, see StruphyModel._setup
        self._setup(base_units)

    def _create_species(self):
        """:meta private:"""
        self.fluid = self.Fluid(mass_number=self.params["mass_number"])

    def _propagator_args(self) -> dict:
        """:meta private:"""
        return {}

    def _link_propagator_variables(self):
        """:meta private:"""
        props = self.propagators
        props.variat_dens.variables.rho = self.fluid.density
        props.variat_dens.variables.u = self.fluid.velocity
        props.variat_mom.variables.u = self.fluid.velocity

    def _energies(self) -> dict[str, Scalar]:
        """The parts of the total energy ``en_tot``; children add theirs (``super()._energies()``).

        :meta private:"""
        return {"en_U": BilinearEnergyFEEC(self.fluid.velocity, bilinear_form_name="WMMnew")}

    def _create_scalars(self) -> dict[str, Scalar]:
        """:meta private:"""
        energies = self._energies()
        return {
            **energies,
            "en_tot": SumOfScalars(*energies.values()),
            "dens_tot": VolumeFormEnergyFEEC(self.fluid.density),
        }

    @property
    def bulk_species(self):
        return self.fluid

    @property
    def velocity_scale(self):
        return "alfvén"

    def post_allocate(self):
        """:meta private:"""
        pass

    # default parameters
    def generate_default_parameter_file(self, path=None, prompt=True):
        params_path = super().generate_default_parameter_file(path=path, prompt=prompt)
        with open(params_path, "r") as f:
            lines = f.readlines()
        with open(params_path, "w") as f:
            for line in self._edit_default_parameter_lines(lines):
                f.write(line)
        return params_path

    def _edit_default_parameter_lines(self, lines: list) -> list:
        """A density background (added before the background of the last variable of the fluid, the only variable
        that the generic parameter file initializes), and the Newton iteration of the momentum advection if
        ``_newton_momentum_advection``.

        :meta private:"""
        last = list(self.fluid.variables)[-1]
        new_lines = []
        for line in lines:
            if self._newton_momentum_advection and "variat_mom.Options" in line:
                new_lines += [
                    "model.propagators.variat_mom.options = model.propagators.variat_mom.Options(\n",
                    "    nonlin_solver=NonlinearSolverParameters(type='Newton')\n",
                    ")\n",
                ]
            elif self._newton_momentum_advection and line.startswith("from struphy.models import"):
                new_lines += [line, "from struphy.linear_algebra.solver import NonlinearSolverParameters\n"]
            elif f"model.fluid.{last}.add_background" in line:
                new_lines += ["model.fluid.density.add_background(FieldsBackground())\n", line]
            else:
                new_lines += [line]
        return new_lines

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The mass density :math:`\rho` and the velocity :math:`\mathbf u` of a fluid without forces (free flow):

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u}) &= 0\,.

        For smooth solutions the momentum equation is :math:`\partial_t \mathbf u + (\mathbf u \cdot \nabla)
        \mathbf u = 0` (inviscid Burgers equation): each fluid element moves on a straight line with its initial
        velocity, until trajectories cross.

        **Conserved quantities** (smooth solutions, periodic boundary conditions or :math:`\mathbf u = 0` on the
        boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            \mathbf P = \int_\Omega \rho \mathbf u \,\textrm d \mathbf x \ \text{(periodic, Cartesian)}\,, \qquad
            H = \int_\Omega \rho \frac{|\mathbf u|^2}{2} \,\textrm d \mathbf x\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The flow speed is normalized with the Alfvén speed:

        .. math::

            \hat u = \hat v_A.
        """

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Kinetic energy: ``en_U`` :math:`= \int \rho |\mathbf u|^2/2`
        - Total energy: ``en_tot`` (here the kinetic energy; conserved)
        - Total mass: ``dens_tot`` :math:`= \int \rho` (conserved)"""

    @classmethod
    def doc_long_description(cls):
        r"""The pressureless (cold) limit of the variational fluid models, and the root of their family: the children
        add the forces of a barotropic pressure (:class:`~struphy.models.BarotropicFluid`), of an entropy-dependent
        internal energy (:class:`~struphy.models.CompressibleFluid` and its children with viscosity and magnetic
        field) or of the pressure and the magnetic field (:class:`~struphy.models.MHDWithP`,
        :class:`~struphy.models.MHDWithQ`). The variational discretization (density and momentum steps from a
        discrete Lagrangian) conserves mass and energy."""

    @classmethod
    def doc_examples(cls):
        r"""Create the cold fluid model:

        .. code-block:: python

            from struphy.models import ColdFluid

            model = ColdFluid()
            model.fluid.density
            model.fluid.velocity
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - free (ballistic) flow, e.g. the inviscid Burgers equation before trajectories cross
        - testing the density and momentum steps that all models of the family share"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - flows driven by pressure, magnetic or other forces (use a child model)
        - solutions after the crossing of trajectories (shocks, delta shocks)"""
