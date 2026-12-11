import cunumpy as xp

from struphy.feec.mass import L2Projector
from struphy.feec.variational_utilities import InternalEnergyEvaluator
from struphy.io.options import BaseUnits
from struphy.models.cold_fluid import ColdFluid
from struphy.models.scalars import FunctionScalarFEEC, Scalar, VolumeFormEnergyFEEC
from struphy.models.variables import FEECVariable
from struphy.propagators.base import Propagator
from struphy.propagators.variational_density_evolve import VariationalDensityEvolve
from struphy.propagators.variational_entropy_evolve import VariationalEntropyEvolve
from struphy.propagators.variational_momentum_advection import VariationalMomentumAdvection


class CompressibleFluid(ColdFluid):
    r"""Compressible fluid with an entropy-dependent internal energy (Euler equations), discretized with a variational
    method.

    :class:`~struphy.models.ColdFluid` plus the entropy density and the pressure force. Parent of
    :class:`~struphy.models.ViscousFluid` and :class:`~struphy.models.MHD`. Formerly named
    ``VariationalCompressibleFluid``.

    Parameters
    ----------
    base_units : BaseUnits
        Base units for normalization (default: BaseUnits()).
    mass_number : float
        Mass number (in units of the proton mass) of the fluid species (default: 1.0).
    divdiv_alpha : float
        Coefficient alpha >= 0 of the div-div regularization alpha int rho (div u)^2 dx of the kinetic energy
        (Hamiltonian regularization, penalizes compressions; default: 0.0), see
        :func:`~struphy.feec.variational_utilities.kinetic_metric`.
    """

    ## species

    class Fluid(ColdFluid.Fluid):
        """The fluid of :class:`~struphy.models.ColdFluid` plus the entropy density (3-form)."""

        def __init__(self, mass_number: float = 1.0):
            super().__init__(mass_number=mass_number)
            self.entropy = FEECVariable(space="L2")
            self.init_variables(mass_number=mass_number)

    ## propagators

    class Propagators(ColdFluid.Propagators):
        """The propagators of :class:`~struphy.models.ColdFluid` with the full (entropy) variant of the density step,
        plus the entropy step; all with the div-div regularization of the kinetic energy.

        Parameters
        ----------
        s : FEECVariable, optional
            The entropy density (for the internal energy in the density step).
        rho : FEECVariable, optional
            The mass density (for the internal energy in the entropy step and the mass matrices of the children).
        divdiv_alpha : float
            Coefficient of the div-div regularization of the kinetic energy.
        **kwargs
            Passed to :class:`ColdFluid.Propagators <struphy.models.ColdFluid.Propagators>`.
        """

        def __init__(self, s: FEECVariable = None, rho: FEECVariable = None, divdiv_alpha: float = 0.0, **kwargs):
            super().__init__(**kwargs)
            self.variat_dens = VariationalDensityEvolve(s=s, divdiv_alpha=divdiv_alpha, model="full")
            self.variat_mom = VariationalMomentumAdvection(divdiv_alpha=divdiv_alpha)
            self.variat_ent = VariationalEntropyEvolve(rho=rho, divdiv_alpha=divdiv_alpha)

    # attribute types for IDEs and type checkers: the classes of this model, not those of the parent
    fluid: Fluid
    propagators: Propagators

    _newton_momentum_advection = False

    ## abstract methods

    def __init__(self, base_units: BaseUnits = BaseUnits(), mass_number: float = 1.0, divdiv_alpha: float = 0.0):
        assert divdiv_alpha >= 0.0, f"divdiv_alpha must be non-negative, got {divdiv_alpha}."
        # 0. store input parameters (before super().__init__, the first call wins)
        self._store_params(locals())
        super().__init__(base_units=base_units, mass_number=mass_number)

    def _propagator_args(self) -> dict:
        """:meta private:"""
        return {
            **super()._propagator_args(),
            "s": self.fluid.entropy,
            "rho": self.fluid.density,
            "divdiv_alpha": self.params["divdiv_alpha"],
        }

    def _link_propagator_variables(self):
        """:meta private:"""
        super()._link_propagator_variables()
        props = self.propagators
        props.variat_ent.variables.s = self.fluid.entropy
        props.variat_ent.variables.u = self.fluid.velocity

    def _energies(self) -> dict[str, Scalar]:
        """:meta private:"""
        energies = {**super()._energies(), "en_thermo": FunctionScalarFEEC(self._compute_en_thermo)}
        if self.params["divdiv_alpha"] > 0.0:
            energies["en_divdiv"] = FunctionScalarFEEC(self._compute_divdiv_energy)
        return energies

    def _create_scalars(self) -> dict[str, Scalar]:
        """:meta private:"""
        return {**super()._create_scalars(), "entr_tot": VolumeFormEnergyFEEC(self.fluid.entropy)}

    def post_allocate(self):
        """:meta private:"""
        super().post_allocate()
        # integral over the domain of a 3-form (L2 dofs of the constant function 1)
        projV3 = L2Projector("L2", Propagator.mass_ops)
        self._integrator = projV3(xp.vectorize(lambda e1, e2, e3: 1))

        # the internal energy uses the gamma of both steps (the metric term of variat_dens, the evaluator of variat_ent)
        gammas = {name: getattr(self.propagators, name).options.gamma for name in ("variat_dens", "variat_ent")}
        if len(set(gammas.values())) > 1:
            raise ValueError(f"{type(self).__name__}: the adiabatic index gamma must be the same in {gammas}.")
        self._energy_evaluator = InternalEnergyEvaluator(Propagator.derham, gammas["variat_ent"])

        if self.params["divdiv_alpha"] > 0.0:
            self._divUv = Propagator.derham.div @ Propagator.basis_ops.Uv
            self._tmp_divu = self._divUv.codomain.zeros()

    def _compute_divdiv_energy(self):
        """alpha int rho (div u)^2 dx, the div-div part of the kinetic energy (see kinetic_metric).

        :meta private:
        """
        d = self._divUv.dot(self.fluid.velocity.spline.vector, out=self._tmp_divu)
        return self.params["divdiv_alpha"] * Propagator.mass_ops.WMM3new.dot_inner(d, d)

    def _compute_en_thermo(self):
        """The internal energy int rho U(rho, s) dx, with the temporaries of the density step.

        :meta private:
        """
        ev = self._energy_evaluator
        en_prop = self.propagators.variat_dens
        ev.sf.vector = self.fluid.entropy.spline.vector
        ev.rhof.vector = self.fluid.density.spline.vector
        sf_values = ev.sf.eval_tp_fixed_loc(ev.integration_grid_spans, ev.integration_grid_bd, out=ev._sf_values)
        rhof_values = ev.rhof.eval_tp_fixed_loc(ev.integration_grid_spans, ev.integration_grid_bd, out=ev._rhof_values)
        ener_values = en_prop._proj_rho2_metric_term * ev.ener(rhof_values, sf_values)
        en_prop._get_L2dofs_V3(ener_values, dofs=en_prop._linear_form_dl_drho)
        return self._integrator.inner(en_prop._linear_form_dl_drho)

    ## abstract methods for documentation

    @classmethod
    def doc_pde(cls):
        r"""**PDEs solved by model:**

        The equations of :class:`~struphy.models.ColdFluid` with the entropy density :math:`s` and the force of an
        internal energy :math:`\mathcal U(\rho, s)` per unit mass:

        .. math::

            \partial_t \rho + \nabla \cdot (\rho \mathbf{u}) &= 0\,,

            \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u})
            + \rho \nabla \frac{\partial (\rho\, \mathcal{U})}{\partial \rho}
            + s \nabla \frac{\partial (\rho\, \mathcal{U})}{\partial s} &= 0\,,

            \partial_t s + \nabla \cdot (s \mathbf{u}) &= 0\,,

        with the ideal gas :math:`\rho\, \mathcal U(\rho, s) = \rho^\gamma \exp(s / \rho)`. The pressure force is
        :math:`-\nabla p` with :math:`p = (\gamma - 1) \rho\, \mathcal U`.

        With ``divdiv_alpha`` :math:`=\alpha > 0`, the kinetic energy is
        :math:`\int \rho |\mathbf u|^2/2 + \alpha \rho (\nabla \cdot \mathbf u)^2 \,\textrm d \mathbf x`
        (Hamiltonian regularization of compressions). The equations follow from the same variational principle with
        the momentum :math:`\rho \mathbf u - 2 \alpha \nabla (\rho \nabla \cdot \mathbf u)` instead of
        :math:`\rho \mathbf u`, and the density derivative :math:`\alpha (\nabla \cdot \mathbf u)^2` of the kinetic
        energy enters the force like :math:`|\mathbf u|^2/2`.

        **Conserved quantities** (periodic boundary conditions or :math:`\mathbf u = 0` on the boundary):

        .. math::

            M = \int_\Omega \rho \,\textrm d \mathbf x\,, \qquad
            S = \int_\Omega s \,\textrm d \mathbf x\,, \qquad
            H = \int_\Omega \left( \rho \frac{|\mathbf u|^2}{2} + \rho\, \mathcal U(\rho, s) \right) \textrm d \mathbf x
            \ (+ \text{the div-div energy})\,.
        """

    @classmethod
    def doc_normalization(cls):
        r"""The model uses Alfvén-speed scaling for the flow variables together with separate units for internal
        energy and entropy:

        .. math::

            \hat u = \hat v_A,\qquad \hat{\mathcal U}=K,\qquad \hat s=\hat\rho C_v.
        """

    @classmethod
    def doc_scalar_quantities(cls):
        r"""**The following scalars are tracked during simulation:**

        - Kinetic energy: ``en_U`` :math:`= \int \rho |\mathbf u|^2/2`
        - Internal energy: ``en_thermo`` :math:`= \int \rho\, \mathcal U(\rho, s)`
        - Div-div part of the kinetic energy (only for ``divdiv_alpha > 0``): ``en_divdiv``
        - Total energy: ``en_tot`` (conserved)
        - Total mass and entropy: ``dens_tot``, ``entr_tot`` (conserved)"""

    @classmethod
    def doc_long_description(cls):
        r"""The entropy-based compressible fluid of the variational fluid family. Its children add viscosity
        (:class:`~struphy.models.ViscousFluid`) or the magnetic field (:class:`~struphy.models.MHD`)."""

    @classmethod
    def doc_examples(cls):
        r"""Create the compressible fluid model:

        .. code-block:: python

            from struphy.models import CompressibleFluid

            model = CompressibleFluid()
            model.fluid.density
            model.fluid.velocity
            model.fluid.entropy
        """

    @classmethod
    def doc_use_cases(cls):
        r"""This model is appropriate for:

        - compressible fluid benchmarks with entropy transport (Euler equations)
        - testing the variational fluid steps with a general internal energy"""

    @classmethod
    def doc_cannot_be_used_for(cls):
        r"""This model is not suitable for:

        - magnetic-field evolution (use :class:`~struphy.models.MHD`)
        - dissipative flow (use :class:`~struphy.models.ViscousFluid`)"""
