import copy
import inspect
import logging
import os
from abc import ABCMeta, abstractmethod
from dataclasses import fields, is_dataclass
from textwrap import indent

import cunumpy as xp
import numpy as np
from line_profiler import profile
from maybempi import MPI, SerialMPI
from scope_profiler import ProfileManager

from struphy import BaseUnits
from struphy.io.options import LiteralOptions
from struphy.models.scalars import Scalars
from struphy.models.species import DiagnosticSpecies, FieldSpecies, FluidSpecies, ParticleSpecies, Species
from struphy.models.variables import FEECVariable, PICVariable, SPHVariable
from struphy.physics.physics import Units
from struphy.pic.base import Particles
from struphy.propagators.base import Propagator
from struphy.utils.clone_config import CloneConfig
from struphy.utils.docstring_converter import rst_to_html, rst_to_latex, rst_to_markdown
from struphy.utils.ipython_compat import HTML, Markdown, display
from struphy.utils.utils import __class_with_params_repr_no_defaults__, all_class_params_are_default, all_subclasses

logger = logging.getLogger("struphy")


def apply_splitting_order(propagators) -> None:
    """Reorder the propagators of a ``Propagators`` instance in place, according to its ``splitting_order``.

    ``splitting_order`` is an optional tuple with the names of all propagator attributes, defined as class
    attribute of ``Propagators`` or in its ``__init__``. It allows a model that inherits ``Propagators`` from a parent
    model (and adds propagators to it) to change the order of the propagators in the time splitting. The instance
    ``__dict__`` is reordered, so that all code iterating over the propagators (time stepping, parameter files,
    serialization) uses the splitting order. Without ``splitting_order``, the order is the attribute order.

    Parameters
    ----------
    propagators : object
        Instance of the inner class ``Propagators`` of a model.
    """
    attrs = vars(propagators)
    order = attrs.pop("splitting_order", None)
    if order is None:
        order = getattr(propagators, "splitting_order", None)
    if order is None:
        # validate the groups of the symmetric splitting
        splitting_blocks(propagators)
        return

    order = tuple(order)
    names = tuple(attrs)
    if len(set(order)) != len(order) or set(order) != set(names):
        raise ValueError(
            f"splitting_order {order} of {type(propagators).__qualname__} must contain each propagator {names} once."
        )
    reordered = {name: attrs[name] for name in order}
    attrs.clear()
    attrs.update(reordered)
    splitting_blocks(propagators)


def splitting_blocks(propagators) -> list[tuple[str, ...]]:
    """The blocks of the time splitting of a ``Propagators`` instance (in splitting order), as tuples of propagator
    names.

    A block is a single propagator, or a group of consecutive propagators listed in the optional class attribute
    ``strang_groups`` of ``Propagators`` (a tuple of tuples of names). The model's splitting (Lie-Trotter or Strang)
    treats each block as one step; a group is integrated with symmetric Strang splitting over its members, the last
    member in the middle with the full step: for ``("a", "b", "c")`` and step ``h``,
    ``a(h/2) b(h/2) c(h) b(h/2) a(h/2)``. This makes the group second order in time, e.g. for steps that are
    exact in time but do not commute.

    Parameters
    ----------
    propagators : object
        Instance of the inner class ``Propagators`` of a model, in splitting order.
    """
    qualname = type(propagators).__qualname__
    if "strang_groups" in vars(propagators):
        raise ValueError(f"strang_groups of {qualname} must be a class attribute of Propagators, not set in __init__.")
    # all attributes, as StruphyModel.prop_list
    names = list(vars(propagators))
    groups = [tuple(group) for group in getattr(type(propagators), "strang_groups", ())]
    for group in groups:
        if len(group) < 2 or len(set(group)) != len(group) or not set(group) <= set(names):
            raise ValueError(
                f"strang_groups {group} of {qualname} must name at least two different propagators of {tuple(names)}."
            )
    blocks, i = [], 0
    while i < len(names):
        group = next((g for g in groups if g[0] == names[i]), None)
        if group is None:
            blocks.append((names[i],))
            i += 1
        else:
            if tuple(names[i : i + len(group)]) != group:
                raise ValueError(
                    f"strang_groups {group} of {qualname} must be consecutive propagators in the splitting order "
                    f"{tuple(names)}."
                )
            blocks.append(group)
            i += len(group)
    grouped = [name for block in blocks if len(block) > 1 for name in block]
    if sorted(grouped) != sorted(name for group in groups for name in group):
        raise ValueError(f"strang_groups {groups} of {qualname} must not overlap.")
    return blocks


def time_steps_of_blocks(blocks: list, dt: float, split_algo: str) -> list[tuple[str, float, int]]:
    """The calls of one time step: ``(propagator name, time step, block index)`` in the order of
    :meth:`StruphyModel.integrate`, for the blocks of :func:`splitting_blocks`."""

    def block_calls(b, h):
        block = blocks[b]
        if len(block) == 1:
            return [(block[0], h, b)]
        inner = [(name, h / 2, b) for name in block[:-1]]
        return inner + [(block[-1], h, b)] + inner[::-1]

    if split_algo not in ("LieTrotter", "Strang"):
        raise NotImplementedError(f"Splitting scheme {split_algo} not available.")
    if split_algo == "LieTrotter" or len(blocks) == 1:
        return [call for b in range(len(blocks)) for call in block_calls(b, dt)]
    first = [call for b in range(len(blocks) - 1) for call in block_calls(b, dt / 2)]
    return (
        first
        + block_calls(len(blocks) - 1, dt)
        + [call for b in reversed(range(len(blocks) - 1)) for call in block_calls(b, dt / 2)]
    )


# model flags that switched propagators (terms of the equations) on or off, removed in favour of models defined by
# their equations (see "Models are defined by their equations" in the developer guide), with a hint for old metadata
_REMOVED_MODEL_FLAGS = {
    "with_B0": "the Lorentz force of the equilibrium magnetic field is always included (none without equil)",
    "with_E0": "the background electric field force is always included (none without background field)",
    "with_poisson": "for VlasovPoissonAdiabaticPauli(with_poisson=False) use the model VlasovPauli",
    "split_sound": "LinearMHD always splits the magnetosonic step into the sound wave and background steps; a run "
    "with split_sound=False (the unsplit Magnetosonic step 'mag_sonic') continues with the split steps and their "
    "default options",
    "turn_off": "the hybrid models of the LinearEuler family always contain all their propagators (terms)",
    "with_p": "ViscousEulerSPH always contains the pressure force; for with_p=False set kappa=0.0 in the options of "
    "push_sph_p",
    "with_viscosity": "the SPH models with viscosity always contain it; for with_viscosity=False use EulerSPH instead "
    "of ViscousEulerSPH, or set mu=0.0 in the options of push_viscous of IncompressibleNavierStokesSPH",
}


def _drop_removed_model_flags(model_name: str, params: dict) -> None:
    """Remove the obsolete flags of :data:`_REMOVED_MODEL_FLAGS` from the model parameters of run metadata written
    before they were removed, with a warning. The propagators of ``with_B0`` and ``with_E0`` are now always included
    and do nothing without background field; ``with_poisson=False``, ``with_p=False``, ``with_viscosity=False`` and a
    ``turn_off`` that switched propagators off raise an error."""
    from struphy.models.utils import get_model_by_name

    accepted = inspect.signature(get_model_by_name(model_name).__init__).parameters
    for flag, hint in _REMOVED_MODEL_FLAGS.items():
        if flag not in params or flag in accepted:
            continue
        value = params.pop(flag)
        if flag in ("with_poisson", "with_p", "with_viscosity") and not value:
            raise ValueError(f"{model_name}({flag}={value}) has been removed: {hint}.")
        if flag == "turn_off" and any(name is not None for name in (value or ())):
            raise ValueError(f"{model_name}({flag}={value}) has been removed: {hint}.")
        logger.warning(f"Ignoring the removed parameter {flag}={value} of {model_name}: {hint}.")


class StruphyModelMeta(ABCMeta):
    def __iter__(cls):
        # struphy.models imports its models lazily: load them all so that every subclass is registered
        import struphy.models

        for name in struphy.models.__all__:
            getattr(struphy.models, name)
        return iter(all_subclasses(cls))


class StruphyModel(metaclass=StruphyModelMeta):
    """
    Abstract base class for all Struphy models.

    This class defines the interface for plasma simulation models in Struphy. Concrete implementations
    must specify the model type (Fluid, Kinetic, Hybrid, or Toy), define propagators for time integration,
    and configure species (field, fluid, particle, and diagnostic). The class provides core functionality
    for managing species, scalar quantities, time integration, and particle diagnostics.

    Attributes
    ----------
    species : dict
        Dictionary of all species (field, fluid, and particle) in the model.
    field_species : dict
        Dictionary of field species in the model.
    fluid_species : dict
        Dictionary of fluid species in the model.
    particle_species : dict
        Dictionary of particle species in the model.
    diagnostic_species : dict
        Dictionary of diagnostic species in the model.
    scalars : Scalars or None
        Scalar quantities to be tracked and saved during simulation.
    prop_list : list
        List of propagator objects controlling time integration.
    clone_config : CloneConfig or None
        Configuration for domain clones if used in parallelization.

    Abstract Methods (must be implemented by subclasses)
    ----------------------------------------------------
    model_type : classmethod
        Must return one of "Fluid", "Kinetic", "Hybrid", or "Toy".
    bulk_species : property
        Must specify the dominant plasma species.
    velocity_scale : property
        Must return velocity scale: "alfvén", "cyclotron", "light", or "thermal".
    post_allocate : method
        Must perform operations after main allocation and before time stepping.
    Propagators : class
        Must define the propagators used for time integration, as attributes created in its ``__init__``.
        The splitting order is the attribute order, unless ``Propagators`` defines a tuple
        ``splitting_order`` with the attribute names (as class attribute or in its ``__init__``), see
        :func:`apply_splitting_order`.
    __init__ : method
        Must perform a light-weight initialization of the model.

    Notes
    -----
    All Struphy models must be subclasses of ``StruphyModel``. Each model lives in its own module
    ``struphy/models/<model_name>.py`` (snake case of the class name). After adding a model, regenerate
    ``struphy/models/__init__.py`` with ``struphy build-init-files`` and add the model by hand to
    ``struphy/api/models/__init__.py``.

    Time integration is performed by calling the ``integrate()`` method with a time step and
    splitting algorithm (Lie-Trotter or Strang). The model manages the execution of all propagators
    in sequence to advance the simulation state.

    Species management is handled automatically through property caching. Species attributes are
    discovered at runtime and categorized by type.

    Examples
    --------
    Subclasses should implement:

    .. code-block:: python

        class MyFluidModel(StruphyModel):
            @classmethod
            def model_type(cls):
                return "Fluid"

            @property
            def bulk_species(self):
                return self.electrons

            @property
            def velocity_scale(self):
                return "thermal"

            def post_allocate(self):
                # Perform operations after main allocation and before time stepping
                pass

            class Propagators:
                # Define propagators
                pass
    """

    # Propagators renamed by the model (old name -> new name): from_dict restores the options of old run metadata
    # with the new names. A model that renames a propagator adds the old name here (inherited by subclasses).
    _renamed_propagators: dict[str, str] = {}
    # Constructor arguments and species renamed by the model (old name -> new name), restored by from_dict likewise.
    _renamed_params: dict[str, str] = {}
    _renamed_species: dict[str, str] = {}

    # ----------------
    # Abstract methods
    # ----------------

    @classmethod
    @abstractmethod
    def model_type(cls) -> LiteralOptions.ModelTypes:
        """Model type (Fluid, Kinetic, Hybrid, or Toy)"""
        pass

    @abstractmethod
    class Propagators:
        pass

    @abstractmethod
    def __init__(self):
        pass

    @property
    @abstractmethod
    def bulk_species() -> Species:
        """Bulk species of the plasma. Must be an attribute of species_static()."""

    @property
    @abstractmethod
    def velocity_scale() -> str:
        """Velocity unit scale of the model.
        Must be one of "alfvén", "cyclotron", "light" or "thermal"."""

    @abstractmethod
    def post_allocate(self):
        """Perform operations after main allocation and before time stepping."""

    # --------------
    # Common methods
    # --------------
    def __repr__(self):
        out = f"{self.__class__.__name__}(\n"
        for k, v in self.params.items():
            out += " " * 4
            out += f"{k}={v!r},\n"
        out += ")"
        return out

    def __repr_no_defaults__(self) -> str:
        return __class_with_params_repr_no_defaults__(self)

    @property
    def is_default(self):
        return all_class_params_are_default(self)

    # def __str__(self):
    #     for k, v in self.__dict__.items():
    #         logger.info(f"{k + ':':<20}{v}")
    #     return ""

    # def __str__(self):
    #     out = f"{self.__class__.__name__}\n"
    #     for k, v in self.species.items():
    #         out += f"    {k}:\n"
    #         out += f"{v}"
    #     return out

    forced_heading_level = 5

    @classmethod
    def _info_doc(cls) -> str:
        summary = (
            rst_to_html(cls.__doc__).split("Parameters")[0].split("<")[0]
            if cls.__doc__
            else """Description not available for this model."""
        )
        summary = " ".join(summary.split())
        doc = f"**{summary}**\n"
        doc += rf"""To see detailed information on the model, run the following methods:

.. code-block:: python

    {cls.name()}.pde()
    {cls.name()}.normalization()
    {cls.name()}.scalar_quantities()
    {cls.name()}.discretization()
    {cls.name()}.long_description()
    {cls.name()}.examples()
    {cls.name()}.use_cases()
    {cls.name()}.cannot_be_used_for()
"""
        return doc

    @classmethod
    def info_html(cls) -> str:
        return rst_to_html(cls._info_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def info_markdown(cls) -> str:
        return rst_to_markdown(cls._info_doc())

    @classmethod
    def info_latex(cls) -> str:
        return rst_to_latex(cls._info_doc())

    @classmethod
    def info(cls):
        return display(HTML(cls.info_html()))

    @classmethod
    def _pde_doc(cls) -> str:
        doc_pde = getattr(cls, "doc_pde", None)
        return doc_pde.__doc__ if doc_pde else """PDE description not available for this model."""

    @classmethod
    def pde_html(cls) -> str:
        return rst_to_html(cls._pde_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def pde_markdown(cls) -> str:
        return rst_to_markdown(cls._pde_doc())

    @classmethod
    def pde_latex(cls) -> str:
        return rst_to_latex(cls._pde_doc())

    @classmethod
    def pde(cls):
        return display(HTML(cls.pde_html()))

    @classmethod
    def _normalization_doc(cls) -> str:
        doc_normalization = getattr(cls, "doc_normalization", None)
        doc = "**Normalization:**\n"
        doc += (
            doc_normalization.__doc__
            if doc_normalization
            else """Description of normalization not available for this model."""
        )
        return doc

    @classmethod
    def normalization_html(cls) -> str:
        return rst_to_html(cls._normalization_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def normalization_markdown(cls) -> str:
        return rst_to_markdown(cls._normalization_doc())

    @classmethod
    def normalization_latex(cls) -> str:
        return rst_to_latex(cls._normalization_doc())

    @classmethod
    def normalization(cls):
        return display(HTML(cls.normalization_html()))

    @classmethod
    def _scalar_quantities_doc(cls) -> str:
        doc_scalar_quantities = getattr(cls, "doc_scalar_quantities", None)
        return (
            doc_scalar_quantities.__doc__
            if doc_scalar_quantities
            else """Description of scalar quantities not available for this model."""
        )

    @classmethod
    def scalar_quantities_html(cls) -> str:
        return rst_to_html(cls._scalar_quantities_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def scalar_quantities_markdown(cls) -> str:
        return rst_to_markdown(cls._scalar_quantities_doc())

    @classmethod
    def scalar_quantities_latex(cls) -> str:
        return rst_to_latex(cls._scalar_quantities_doc())

    @classmethod
    def scalar_quantities(cls):
        return display(HTML(cls.scalar_quantities_html()))

    @classmethod
    def doc_discretization(cls) -> str:
        """Time integration is performed by the following propagators (in sequence):"""
        return cls.propagators_doc()

    @classmethod
    def propagators_in_splitting_order(cls, **kwargs) -> dict[str, Propagator]:
        """The propagators of the model in splitting order, as ``{attribute name: propagator}``.

        ``Propagators`` is instantiated with its default arguments, or with ``kwargs`` (e.g. a model flag that changes
        the time stepping); this is light-weight, nothing is allocated.
        """
        propagators = cls.Propagators(**kwargs)
        apply_splitting_order(propagators)
        return dict(vars(propagators))

    @classmethod
    def propagators_links(cls, **kwargs) -> str:
        """Numbered reST list of the propagator classes of the model in splitting order (``kwargs`` are passed to
        ``Propagators``, see :meth:`propagators_in_splitting_order`)."""
        lines = []
        for n, (name, prop) in enumerate(cls.propagators_in_splitting_order(**kwargs).items(), start=1):
            prop_cls = type(prop)
            lines += [f"{n}. ``{name}``: :class:`~{prop_cls.__module__}.{prop_cls.__name__}`"]
        return "\n".join(lines)

    @classmethod
    def propagators_doc(cls) -> str:
        """Documentation of the propagators of the model in splitting order: the docstring of
        :meth:`doc_discretization` (a model overrides it to describe the time stepping), followed by the docstring
        of each propagator class."""
        intro = inspect.cleandoc(cls.doc_discretization.__doc__ or "")
        doc = intro + "\n\n"
        for group in getattr(cls.Propagators, "strang_groups", ()):
            # the calls of the group for a block step h = 1, from the same rule as the time stepping
            calls = time_steps_of_blocks([tuple(group)], 1.0, "LieTrotter")
            sequence = " ".join(f"``{name}({'h' if h == 1.0 else 'h/2'})``" for name, h, _ in calls)
            names = ", ".join(f"``{name}``" for name in group)
            doc += (
                f"The propagators {names} form one block of the splitting, integrated with symmetric Strang "
                f"splitting (second order in time): {sequence} for the block step ``h``.\n\n"
            )
        for n, (name, prop) in enumerate(cls.propagators_in_splitting_order().items(), start=1):
            prop_cls = type(prop)
            doc += f"**{n}. {name}** (:class:`~{prop_cls.__module__}.{prop_cls.__name__}`):\n\n"
            doc += f"{prop_cls.__doc__}\n\n"
        return doc

    @classmethod
    def _discretization_doc(cls) -> str:
        doc_discretization = getattr(cls, "doc_discretization", None)
        doc = "**Discretization (Propagators called in sequence):**\n"
        doc += (
            doc_discretization()
            if doc_discretization
            else """Description of discretization not available for this model."""
        )
        return doc

    @classmethod
    def discretization_html(cls) -> str:
        return rst_to_html(cls._discretization_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def discretization_markdown(cls) -> str:
        return rst_to_markdown(cls._discretization_doc())

    @classmethod
    def discretization_latex(cls) -> str:
        return rst_to_latex(cls._discretization_doc())

    @classmethod
    def discretization(cls):
        return display(HTML(cls.discretization_html()))

    @classmethod
    def _long_description_doc(cls) -> str:
        doc_long_description = getattr(cls, "doc_long_description", None)
        doc = "**Long description:**\n"
        doc += (
            doc_long_description.__doc__
            if doc_long_description
            else """Long description not available for this model."""
        )
        return doc

    @classmethod
    def long_description_html(cls) -> str:
        return rst_to_html(cls._long_description_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def long_description_markdown(cls) -> str:
        return rst_to_markdown(cls._long_description_doc())

    @classmethod
    def long_description_latex(cls) -> str:
        return rst_to_latex(cls._long_description_doc())

    @classmethod
    def long_description(cls):
        return display(HTML(cls.long_description_html()))

    @classmethod
    def _examples_doc(cls) -> str:
        doc_examples = getattr(cls, "doc_examples", None)
        doc = "**Examples:**\n"
        doc += doc_examples.__doc__ if doc_examples else """Examples not available for this model."""
        return doc

    @classmethod
    def examples_html(cls) -> str:
        return rst_to_html(cls._examples_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def examples_markdown(cls) -> str:
        return rst_to_markdown(cls._examples_doc())

    @classmethod
    def examples_latex(cls) -> str:
        return rst_to_latex(cls._examples_doc())

    @classmethod
    def examples(cls):
        return display(HTML(cls.examples_html()))

    @classmethod
    def _use_cases_doc(cls) -> str:
        doc_use_cases = getattr(cls, "doc_use_cases", None)
        doc = "**Use cases:**\n"
        doc += doc_use_cases.__doc__ if doc_use_cases else """Description of use cases not available for this model."""
        return doc

    @classmethod
    def use_cases_html(cls) -> str:
        return rst_to_html(cls._use_cases_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def use_cases_markdown(cls) -> str:
        return rst_to_markdown(cls._use_cases_doc())

    @classmethod
    def use_cases_latex(cls) -> str:
        return rst_to_latex(cls._use_cases_doc())

    @classmethod
    def use_cases(cls):
        return display(HTML(cls.use_cases_html()))

    @classmethod
    def _cannot_be_used_for_doc(cls) -> str:
        doc_cannot_be_used_for = getattr(cls, "doc_cannot_be_used_for", None)
        doc = "**Cannot be used for:**\n"
        doc += (
            doc_cannot_be_used_for.__doc__
            if doc_cannot_be_used_for
            else """Information on scenarios for which the model is not suitable is not available."""
        )
        return doc

    @classmethod
    def cannot_be_used_for_html(cls) -> str:
        return rst_to_html(cls._cannot_be_used_for_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def cannot_be_used_for_markdown(cls) -> str:
        return rst_to_markdown(cls._cannot_be_used_for_doc())

    @classmethod
    def cannot_be_used_for_latex(cls) -> str:
        return rst_to_latex(cls._cannot_be_used_for_doc())

    @classmethod
    def cannot_be_used_for(cls):
        return display(HTML(cls.cannot_be_used_for_html()))

    @classmethod
    def name(cls) -> str:
        return cls.__name__

    @classmethod
    def create_doc(cls) -> "Documentation":
        doc = Documentation(cls)
        return doc

    @property
    def scalars(self) -> Scalars | None:
        """Scalars to be updated and saved during the simulation."""
        return getattr(self, "_scalars", Scalars())

    @scalars.setter
    def scalars(self, value: Scalars):
        assert isinstance(value, Scalars)
        self._scalars = value

    @profile
    def update_scalar_quantities(self):
        """Update scalar quantities by calling their .update() method.
        This should be called at the end of each time step in the simulation loop."""
        if self.scalars is not None:
            self.scalars.update()

    def print_scalar_quantities(self):
        """
        Check if scalars are not "nan" and print to screen.
        """
        sq_str = ""
        for key in self.scalars.dct:
            # the host copy made by the last update: no device synchronization per scalar
            val = self.scalars.host_value(key)[0]
            assert not np.isnan(val), f"Scalar {key} is {val}."
            sq_str += f"{key}:".ljust(25) + "{:4.2e}\n".format(val).rjust(26)
        print(sq_str)

    # --------------------------------------------------------
    # Template of __init__ for models that inherit from others
    # --------------------------------------------------------

    def _store_params(self, params: dict):
        """Store the constructor arguments (step 0 of ``__init__``, called with ``locals()``).

        Only the first call stores them: a model that inherits from another model calls it before
        ``super().__init__()``, such that its own arguments are stored (and available to the hooks of
        :meth:`_setup`, e.g. ``alpha`` for the species), not those of the parent."""
        if not getattr(self, "_params_stored", False):
            self.params = copy.deepcopy(params)
            self._params_stored = True

    def _setup(self, base_units: BaseUnits):
        """Steps 1-5 of ``__init__``, through hooks that models override (calling ``super()`` to extend them):

        1. :meth:`_create_species`
        2. :meth:`setup_equation_params`
        3. ``self.propagators = self.Propagators(**self._propagator_args())``
        4. :meth:`_link_propagator_variables`
        5. ``self.scalars = Scalars(**self._create_scalars())``

        Parameters
        ----------
        base_units : BaseUnits
            Base units for normalization."""
        self._create_species()
        self.setup_equation_params(base_units=base_units)
        self.propagators = self.Propagators(**self._propagator_args())
        self._link_propagator_variables()
        self.scalars = Scalars(**self._create_scalars())

    def _create_species(self):
        """Instantiate the species as attributes (hook of :meth:`_setup`). The constructor arguments are in
        ``self.params``."""
        raise NotImplementedError(f"{type(self).__name__} must implement _create_species to use _setup.")

    def _particle_species_args(self) -> dict:
        """The constructor arguments of the model that are arguments of a particle species: charge and mass numbers
        and the equation parameters ``alpha``, ``epsilon``, ``lam``, ``kappa`` (those the model has)."""
        names = ("charge_number", "mass_number", "alpha", "epsilon", "lam", "kappa")
        return {name: value for name, value in self.params.items() if name in names}

    def _propagator_args(self) -> dict:
        """Keyword arguments of ``Propagators`` (hook of :meth:`_setup`, called after the equation parameters are
        set)."""
        return {}

    def _link_propagator_variables(self):
        """Assign the species variables to the propagators (hook of :meth:`_setup`)."""
        raise NotImplementedError(f"{type(self).__name__} must implement _link_propagator_variables to use _setup.")

    def _create_scalars(self) -> dict:
        """The scalars tracked during the simulation, as ``{name: scalar}`` (hook of :meth:`_setup`)."""
        return {}

    def setup_equation_params(self, base_units: BaseUnits):
        """Compute units and set equation parameters for each fluid and kinetic species."""
        self.base_units = base_units
        self.units = Units(base_units)

        if self.bulk_species is None:
            A_bulk = None
            Z_bulk = None
        else:
            A_bulk = self.bulk_species.mass_number
            Z_bulk = self.bulk_species.charge_number

        self.units.derive_units(
            velocity_scale=self.velocity_scale,
            A_bulk=A_bulk,
            Z_bulk=Z_bulk,
        )

        for _, species in self.fluid_species.items():
            assert isinstance(species, FluidSpecies)
            species.setup_equation_params(units=self.units)

        for _, species in self.particle_species.items():
            assert isinstance(species, ParticleSpecies)
            species.setup_equation_params(units=self.units)

    def show_equation_params(self):
        """Print the equation parameters for each species to screen."""
        for _, species in self.fluid_species.items():
            assert isinstance(species, FluidSpecies)
            species.equation_params.show()

        for _, species in self.particle_species.items():
            assert isinstance(species, ParticleSpecies)
            species.equation_params.show()

    @profile
    def integrate(self, dt, split_algo="LieTrotter"):
        """
        Advance the model by a time step ``dt`` by sequentially calling its Propagators.

        Parameters
        ----------
        dt : float
            Time step of time integration.

        split_algo : str
            Splitting algorithm. Currently available: "LieTrotter" (first order) and "Strang" (second order). The
            groups in ``Propagators.strang_groups`` are integrated symmetrically as one block of the splitting, see
            :func:`splitting_blocks`.
        """
        for name, h in self.propagator_calls(dt, split_algo):
            propagator = getattr(self.propagators, name)
            with ProfileManager.profile_region("prop: " + type(propagator).__name__, functions=[propagator.__call__]):
                propagator(h)

    def propagator_calls(self, dt: float, split_algo: str = "LieTrotter") -> list[tuple[str, float]]:
        """The propagator calls of one time step of :meth:`integrate`, as ``(propagator name, time step)`` in order.

        Parameters
        ----------
        dt : float
            Time step of time integration.

        split_algo : str
            Splitting algorithm, "LieTrotter" or "Strang".
        """
        if not hasattr(self, "_splitting_blocks"):
            self._splitting_blocks = splitting_blocks(self.propagators)
        return [(name, h) for name, h, _ in time_steps_of_blocks(self._splitting_blocks, dt, split_algo)]

    @profile
    def update_markers_to_be_saved(self):
        """
        Writes markers with IDs that are supposed to be saved into corresponding array.
        """

        for name, species in self.particle_species.items():
            assert isinstance(species, ParticleSpecies)
            assert len(species.variables) == 1, "More than 1 variable per kinetic species is not allowed."
            for _, var in species.variables.items():
                assert isinstance(var, PICVariable | SPHVariable)
                obj = var.particles
                assert isinstance(obj, Particles)

            if var.n_to_save > 0:
                markers_on_proc = xp.logical_and(
                    obj.markers[-1] >= 0.0,
                    obj.markers[-1] < var.n_to_save,
                )
                # the number of markers is known on the host after the gather; counting the mask first
                # (xp.count_nonzero) would wait for the device a second time
                saved = obj.markers[:, markers_on_proc]
                var.saved_markers[:] = -1.0
                var.saved_markers[:, : saved.shape[1]] = saved

    @profile
    def update_distr_functions(self):
        """
        Writes distribution functions slices that are supposed to be saved into corresponding array.
        """

        dim_to_int = {"e1": 0, "e2": 1, "e3": 2, "v1": 3, "v2": 4, "v3": 5}

        for name, species in self.particle_species.items():
            assert isinstance(species, ParticleSpecies)
            assert len(species.variables) == 1, "More than 1 variable per kinetic species is not allowed."
            for _, var in species.variables.items():
                assert isinstance(var, PICVariable | SPHVariable)
                obj = var.particles
                assert isinstance(obj, Particles)

                if obj.n_cols_diagnostics > 0:
                    for i in range(obj.n_cols_diagnostics):
                        str_dn = f"d{i + 1}"
                        dim_to_int[str_dn] = 3 + obj.vdim + 3 + i

                for bin_plot in species.saving_params.binning_plots:
                    comps = bin_plot.slice.split("_")
                    components = [False] * (3 + obj.vdim + 3 + obj.n_cols_diagnostics)

                    for comp in comps:
                        components[dim_to_int[comp]] = True

                    edges = bin_plot.bin_edges
                    binning_quantity = bin_plot.output_quantity
                    divide_by_jac = bin_plot.divide_by_jac
                    f_slice, df_slice = obj.binning(
                        components, edges, output_quantity=binning_quantity, divide_by_jac=divide_by_jac
                    )

                    bin_plot.f[:] = f_slice
                    bin_plot.df[:] = df_slice

                for kd_plot in species.saving_params.kernel_density_plots:
                    # physical density with the smoothing kernel of the species
                    kd_plot.n_sph[:] = obj.eval_density(*kd_plot.plot_pts, fast=True)

    def generate_default_parameter_file(
        self,
        path: str = None,
        prompt: bool = True,
    ):
        """Generate a parameter file with default options for each species,
        and save it to the current input path.

        The default name is params_<model_name>.yml.

        Parameters
        ----------
        path : str
            Alternative path to getcwd()/params_MODEL.py.

        prompt : bool
            Whether to prompt for overwriting the specified .yml file.

        Returns
        -------
        params_path : str
            The path of the parameter file.
        """

        if path is None:
            path = os.path.join(os.getcwd(), f"params_{self.__class__.__name__}.py")

        # create new default file
        try:
            file = open(path, "x")
        except FileExistsError:
            if not prompt:
                yn = "Y"
            else:
                yn = input(f"\nFile {path} exists, overwrite (Y/n)? ")
            if yn in ("", "Y", "y", "yes", "Yes"):
                file = open(path, "w")
            else:
                logger.info("exiting ...")
                exit()
        except FileNotFoundError:
            folder = os.path.join("/", *path.split("/")[:-1])
            if not prompt:
                yn = "Y"
            else:
                yn = input(f"\nFolder {folder} does not exist, create (Y/n)? ")
            if yn in ("", "Y", "y", "yes", "Yes"):
                os.makedirs(folder)
                file = open(path, "x")
            else:
                logger.info("exiting ...")
                exit()

        # loop over species to create parameter snippets
        variables_params = ""
        particle_params = """\n# -------------------
# Particle parameters
# -------------------\n"""
        init_bckgr_pic = "\n# Background for kinetic species\n"
        has_feec = False
        has_pic = False
        has_sph = False
        for sn, species in self.species.items():
            assert isinstance(species, Species)

            if isinstance(species, ParticleSpecies):
                particle_params += "\nloading_params = LoadingParameters()\n"
                particle_params += "weights_params = WeightsParameters()\n"
                particle_params += "boundary_params = BoundaryParameters()\n"
                particle_params += "sorting_params = SortingParameters()\n"
                particle_params += "saving_params = SavingParameters()\n"
                is_sph = any(isinstance(v, SPHVariable) for v in species.variables.values())
                if is_sph:
                    particle_params += "sph_params = SPHParameters()\n"
                particle_params += f"model.{sn}.set_markers(loading_params=loading_params,\n"
                txt = "weights_params=weights_params,\n"
                particle_params += indent(txt, " " * len(f"model.{sn}.set_markers("))
                txt = "boundary_params=boundary_params,\n"
                particle_params += indent(txt, " " * len(f"model.{sn}.set_markers("))
                txt = "sorting_params=sorting_params,\n"
                particle_params += indent(txt, " " * len(f"model.{sn}.set_markers("))
                txt = "saving_params=saving_params,\n"
                particle_params += indent(txt, " " * len(f"model.{sn}.set_markers("))
                if is_sph:
                    txt = "sph_params=sph_params,\n"
                    particle_params += indent(txt, " " * len(f"model.{sn}.set_markers("))
                txt = ")\n"
                particle_params += indent(txt, " " * len(f"model.{sn}.set_markers("))

            for vn, var in species.variables.items():
                variables_params += f"model.{sn}.{vn}.save_data = True\n"

                if isinstance(var, FEECVariable):
                    has_feec = True
                    init_bckgr_feec = "\n# Background for (some) FEEC variables\n"
                    init_pert_feec = "\n# Perturbations for (some) FEEC variables\n"
                    if var.space in ("H1", "L2"):
                        init_bckgr_feec += f"model.{sn}.{vn}.add_background(FieldsBackground())\n"
                        init_pert_feec += f"model.{sn}.{vn}.add_perturbation(perturbations.TorusModesCos())\n"
                    else:
                        init_bckgr_feec += f"model.{sn}.{vn}.add_background(FieldsBackground())\n"
                        init_pert_feec += (
                            f"model.{sn}.{vn}.add_perturbation(perturbations.TorusModesCos(given_in_basis='v', comp=0))\n\
model.{sn}.{vn}.add_perturbation(perturbations.TorusModesCos(given_in_basis='v', comp=1))\n\
model.{sn}.{vn}.add_perturbation(perturbations.TorusModesCos(given_in_basis='v', comp=2))\n"
                        )

                elif isinstance(var, PICVariable):
                    has_pic = True
                    init_pert_pic = "\n# Perturbations for (some) kinetic species\n"
                    init_pert_pic += "perturbation = perturbations.TorusModesCos()\n"
                    if "6D" in var.space:
                        init_bckgr_pic += "maxwellian_1 = maxwellians.Maxwellian3D(n=(1.0, None))\n"
                        init_bckgr_pic += "maxwellian_2 = maxwellians.Maxwellian3D(n=(0.1, None))\n"
                        init_pert_pic += "maxwellian_1pt = maxwellians.Maxwellian3D(n=(1.0, perturbation))\n"
                        init_pert_pic += "init = maxwellian_1pt + maxwellian_2\n"
                        init_pert_pic += f"model.{sn}.{vn}.add_initial_condition(init)\n"
                    elif "5Dvperp" in var.space:
                        init_bckgr_pic += "maxwellian_1 = maxwellians.GyroMaxwellian2Dvperp(n=(1.0, None))\n"
                        init_bckgr_pic += "maxwellian_2 = maxwellians.GyroMaxwellian2Dvperp(n=(0.1, None))\n"
                        init_pert_pic += "maxwellian_1pt = maxwellians.GyroMaxwellian2Dvperp(n=(1.0, perturbation))\n"
                        init_pert_pic += "init = maxwellian_1pt + maxwellian_2\n"
                        init_pert_pic += f"model.{sn}.{vn}.add_initial_condition(init)\n"
                    elif "5D" in var.space:
                        init_bckgr_pic += "maxwellian_1 = maxwellians.GyroMaxwellian2D(n=(1.0, None))\n"
                        init_bckgr_pic += "maxwellian_2 = maxwellians.GyroMaxwellian2D(n=(0.1, None))\n"
                        init_pert_pic += "maxwellian_1pt = maxwellians.GyroMaxwellian2D(n=(1.0, perturbation))\n"
                        init_pert_pic += "init = maxwellian_1pt + maxwellian_2\n"
                        init_pert_pic += f"model.{sn}.{vn}.add_initial_condition(init)\n"
                    if "3D" in var.space:
                        init_bckgr_pic += "maxwellian_1 = maxwellians.ColdPlasma(n=(1.0, None))\n"
                        init_bckgr_pic += "maxwellian_2 = maxwellians.ColdPlasma(n=(0.1, None))\n"
                        init_pert_pic += "maxwellian_1pt = maxwellians.ColdPlasma(n=(1.0, perturbation))\n"
                        init_pert_pic += "init = maxwellian_1pt + maxwellian_2\n"
                        init_pert_pic += f"model.{sn}.{vn}.add_initial_condition(init)\n"
                    init_bckgr_pic += "background = maxwellian_1 + maxwellian_2\n"
                    init_bckgr_pic += f"model.{sn}.{vn}.add_background(background)\n"

                elif isinstance(var, SPHVariable):
                    has_sph = True
                    init_bckgr_sph = "\n# Background for (some) sph variables\n"
                    init_pert_sph = "\n# Perturbations for (some) sph variables\n"
                    init_bckgr_sph += "background = equils.ConstantVelocity()\n"
                    init_bckgr_sph += f"model.{sn}.{vn}.add_background(background)\n"
                    init_pert_sph += "perturbation = perturbations.TorusModesCos()\n"
                    init_pert_sph += f"model.{sn}.{vn}.add_perturbation(del_n=perturbation)\n"

        file.write(f"""# -----------------------------
# Description of the simulation
# -----------------------------
# Please fill in a verbal description of the simulation. 
# It will be printed at the beginning of the simulation and can be used to keep track of the different runs.

name = \"Default {self.__class__.__name__}\"
description = \"\"\"\nThis is the default simulation for the model {self.__class__.__name__}. 
It is meant to be a template for users to set up their own simulations with this model. 
It contains all the necessary components of a Struphy simulation, including the model, 
the environment options, the time stepping options, the geometry, the equilibrium, 
the grid, the Derham options, and the initial conditions. 
Users can modify this file to set up their own simulations with different parameters and initial conditions.\n\"\"\"\n""")

        file.write("""
import logging
from struphy import set_logging_level
set_logging_level(logging.WARNING)\n""")

        file.write("""\n# ------------------
# Import Struphy API
# ------------------\n""")

        file.write("""\nfrom struphy import (
    BaseUnits,
    DerhamOptions,
    EnvironmentOptions,
    FieldsBackground,
    ProfilingOptions,
    Simulation,
    Time,
    domains,
    equils,
    grids,
    perturbations,
)\n""")

        if has_pic or has_sph:
            file.write("""\n# For particles:\nfrom struphy import (
    BinningPlot,
    BoundaryParameters,
    KernelDensityPlot,
    LoadingParameters,
    WeightsParameters,
    SortingParameters,
    SavingParameters,
    SPHParameters,
    maxwellians,
)\n""")

        file.write("""\n# ---------------------
# Instance of the model
# ---------------------\n""")

        file.write(f"\nfrom struphy.models import {self.__class__.__name__}\n")

        file.write("\n# Units\n")
        # the thermal velocity scale needs the unit of the temperature
        file.write(
            "base_units = BaseUnits(kBT=1.0)\n" if self.velocity_scale == "thermal" else "base_units = BaseUnits()\n"
        )

        # constructor arguments (other than base_units) that differ from their defaults, e.g. discretization flags
        signature = inspect.signature(self.__class__.__init__).parameters
        args = "".join(
            f", {k}={v!r}"
            for k, v in self.params.items()
            if k != "base_units" and k in signature and v != signature[k].default
        )
        file.write("\n# Model instance\n")
        file.write(f"model = {self.__class__.__name__}(base_units=base_units{args})\n")

        file.write("\n# List all variables and decide whether to save their data\n")
        file.write(variables_params)

        file.write("""\n# --------------------------
# Instance of the simulation
# --------------------------\n""")

        file.write("\n# Environment options\n")
        file.write("env = EnvironmentOptions()\n")

        file.write("\n# Time stepping\n")
        file.write("time_opts = Time()\n")

        file.write("\n# Geometry\n")
        file.write("domain = domains.Cuboid()\n")

        file.write("\n# Fluid equilibrium (can be used as part of initial conditions)\n")
        file.write("equil = equils.HomogenSlab()\n")

        # if has_feec:
        grid = "grid = grids.TensorProductGrid()\n"
        derham = "derham_opts = DerhamOptions()\n"
        # else:
        #     grid = "grid = None\n"
        #     derham = "derham_opts = None\n"

        file.write("\n# Grid\n")
        file.write(grid)

        file.write("\n# Derham options\n")
        file.write(derham)

        file.write("\n# Profiling options\n")
        file.write("profiling_opts = ProfilingOptions()\n")

        file.write("\n# Simulation object\n")
        file.write("""sim = Simulation(
    model=model,
    name=name,
    description=description,
    params_path=__file__,
    env=env,
    time_opts=time_opts,
    domain=domain,
    equil=equil,
    grid=grid,
    derham_opts=derham_opts,
    profiling_opts=profiling_opts,
)\n""")

        if has_pic or has_sph:
            file.write(particle_params)

        file.write("""\n# ------------------
# Propagator options
# ------------------\n\n""")
        for prop in self.propagators.__dict__:
            file.write(f"model.propagators.{prop}.options = model.propagators.{prop}.Options()\n")

        file.write("""\n# ------------------
# Initial conditions
# ------------------
# Initial conditions are the sum of the background(s) and the perturbation(s).
# If backgrounds or perturbations are not specified, they are assumed to be zero.\n""")
        if has_feec:
            file.write(init_bckgr_feec)
            file.write(init_pert_feec)
        if has_pic:
            file.write("""
# For kinetic species the background is mandatory.
# For kinetic species, if add_initial_condition() is not called, the background is taken as the kinetic initial condition.
# For kinetic species the perturbations are added to the moments of the distribution function (defined as tuples).\n""")
            file.write(init_bckgr_pic)
            file.write(init_pert_pic)
        if has_sph:
            file.write(init_bckgr_sph)
            file.write(init_pert_sph)

        file.write('\nif __name__ == "__main__":\n')
        file.write("    sim.run()")

        file.close()

        logger.info(
            f"\nDefault parameter file for '{self.__class__.__name__}' has been created in the cwd ({path}).\n\
You can now launch a simulation with 'python params_{self.__class__.__name__}.py'",
        )

        return path

    def to_dict(self, *, initial_condition_serializer=None) -> dict:
        """Serialize the model constructor, variables and propagator options.

        Pass an initial-condition serializer to include each variable's definitions
        in run metadata. The plain configuration omits them.
        """
        params = {}
        for key, value in self.params.items():
            if isinstance(value, BaseUnits):
                value = {"BaseUnits": value.to_dict()}
            elif not isinstance(value, (bool, int, float, str, tuple, list, type(None))):
                raise TypeError(f"cannot serialize argument {key}={value!r} of {self.__class__.__name__}")
            params[key] = value
        species = {name: item.to_dict() for name, item in self.species.items()}
        if initial_condition_serializer is not None:
            for species_name, item in self.species.items():
                for variable_name, variable in item.variables.items():
                    definitions = {
                        "backgrounds": initial_condition_serializer(variable.backgrounds),
                        "perturbations": initial_condition_serializer(variable.perturbations),
                    }
                    if isinstance(variable, PICVariable):
                        # Reading the property can mutate the variable's state.
                        definitions["initial_condition"] = initial_condition_serializer(
                            getattr(variable, "_initial_condition", variable.backgrounds)
                        )
                    species[species_name]["variables"][variable_name]["initial_conditions"] = definitions
        result = {
            "model": self.__class__.__name__,
            "params": params,
            "species": species,
            "propagator_options": {
                name: self._serialize_propagator_option(prop.options)
                for name, prop in vars(self.propagators).items()
                if isinstance(prop, Propagator)
            },
        }
        if initial_condition_serializer is not None:
            result["initial_conditions_schema_version"] = 1
        return result

    def _serialize_propagator_option(self, value):
        """Convert nested option dataclasses and variable references to JSON data."""
        if is_dataclass(value) and not isinstance(value, type):
            out = {}
            for field in fields(value):
                if not field.init:
                    continue
                if field.metadata.get("serialize", True) is False:
                    # e.g. a callable filter mask: not restorable from the metadata
                    if getattr(value, field.name) is not None:
                        logger.warning(
                            f"{type(value).__name__}.{field.name} is not serialized (run metadata, restarts)."
                        )
                    continue
                out[field.name] = self._serialize_propagator_option(getattr(value, field.name))
            return out
        if isinstance(value, dict):
            variable_names = {
                id(variable): f"{species_name}.{variable_name}"
                for species_name, species in self.species.items()
                for variable_name, variable in species.variables.items()
            }
            return {
                variable_names[id(key)] if id(key) in variable_names else key: self._serialize_propagator_option(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self._serialize_propagator_option(item) for item in value]
        return value

    @classmethod
    def from_dict(cls, dct) -> "StruphyModel":
        """Deserialize a model from :meth:`to_dict`."""
        from struphy.models.utils import get_model_by_name, renamed_model_name
        from struphy.particles.parameters import (
            BoundaryParameters,
            LoadingParameters,
            SavingParameters,
            SortingParameters,
            SPHParameters,
            WeightsParameters,
        )

        params = dict(dct.get("params", {}))
        # models replaced by an ideal model and its dissipative child, chosen with the removed flags
        model_name = renamed_model_name(dct["model"], params)
        model_cls = get_model_by_name(model_name)
        params = {
            model_cls._renamed_params.get(key, key): (
                BaseUnits.from_dict(value["BaseUnits"])
                if isinstance(value, dict) and set(value) == {"BaseUnits"}
                else value
            )
            for key, value in params.items()
        }
        _drop_removed_model_flags(model_name, params)
        model = model_cls(**params)

        parameter_types = {
            "loading_params": LoadingParameters,
            "weights_params": WeightsParameters,
            "boundary_params": BoundaryParameters,
            "sorting_params": SortingParameters,
            "saving_params": SavingParameters,
            "sph_params": SPHParameters,
        }
        for species_name, species_data in dct.get("species", {}).items():
            species = model.species.get(model._renamed_species.get(species_name, species_name))
            if species is None:
                continue
            for variable_name, variable_data in species_data.get("variables", {}).items():
                variable = species.variables.get(variable_name)
                if variable is None:
                    continue
                if "save_data" in variable_data:
                    variable.save_data = variable_data["save_data"]
                if isinstance(variable, FEECVariable) and "projection" in variable_data:
                    variable.projection = variable_data["projection"]
                if isinstance(variable, PICVariable) and "n_as_volume_form" in variable_data:
                    variable._n_as_volume_form = variable_data["n_as_volume_form"]

            if isinstance(species, ParticleSpecies) and "loading_params" in species_data:
                marker_params = {
                    name: parameter_types[name](**species_data[name])
                    for name in parameter_types
                    if name in species_data
                }
                marker_params["bufsize"] = species_data.get("bufsize", 1.0)
                species.set_markers(**marker_params)

        def restore_option(value, template):
            if is_dataclass(template) and isinstance(value, dict):
                for field in fields(template):
                    if field.init and field.name in value:
                        setattr(template, field.name, restore_option(value[field.name], getattr(template, field.name)))
                return template
            if isinstance(template, dict) and isinstance(value, dict):
                restored = {}
                for key, item in value.items():
                    restored_key = restore_option(key, key)
                    restored[restored_key] = restore_option(item, template.get(restored_key))
                return restored
            if isinstance(value, list):
                template_item = template[0] if isinstance(template, (list, tuple)) and template else None
                return [restore_option(item, template_item) for item in value]
            if isinstance(value, str) and "." in value:
                species_name, variable_name = value.split(".", 1)
                species = model.species.get(model._renamed_species.get(species_name, species_name))
                if species is not None and variable_name in species.variables:
                    return species.variables[variable_name]
            return value

        for prop_name, options in dct.get("propagator_options", {}).items():
            prop_name = model._renamed_propagators.get(prop_name, prop_name)
            propagator = getattr(model.propagators, prop_name, None)
            if propagator is None:
                logger.warning(
                    f"from_dict: the options of '{prop_name}' match no propagator of {type(model).__name__}; "
                    "they are not restored (a renamed propagator missing from _renamed_propagators?)."
                )
                continue
            restore_option(options, propagator.options)

        return model

    @classmethod
    def from_name(cls, name: str) -> "StruphyModel":
        """Instantiate a model from its name."""
        from struphy.models.utils import get_model_by_name

        model_cls = get_model_by_name(name)
        return model_cls()

    # -------------
    # Model species
    # -------------

    @property
    def field_species(self) -> dict:
        if not hasattr(self, "_field_species"):
            self._field_species = {}
            for k, v in self.__dict__.items():
                if isinstance(v, FieldSpecies):
                    self._field_species[k] = v
        return self._field_species

    @property
    def fluid_species(self) -> dict:
        if not hasattr(self, "_fluid_species"):
            self._fluid_species = {}
            for k, v in self.__dict__.items():
                if isinstance(v, FluidSpecies):
                    self._fluid_species[k] = v
        return self._fluid_species

    @property
    def particle_species(self) -> dict:
        if not hasattr(self, "_particle_species"):
            self._particle_species = {}
            for k, v in self.__dict__.items():
                if isinstance(v, ParticleSpecies):
                    self._particle_species[k] = v
        return self._particle_species

    @property
    def diagnostic_species(self) -> dict:
        if not hasattr(self, "_diagnostic_species"):
            self._diagnostic_species = {}
            for k, v in self.__dict__.items():
                if isinstance(v, DiagnosticSpecies):
                    self._diagnostic_species[k] = v
        return self._diagnostic_species

    @property
    def species(self):
        if not hasattr(self, "_species"):
            self._species = self.field_species | self.fluid_species | self.particle_species
        return self._species

    # -----------------
    # Common properties
    # -----------------

    @property
    def clone_config(self):
        """Config in case domain clones are used."""
        return self._clone_config

    @clone_config.setter
    def clone_config(self, new):
        assert isinstance(new, CloneConfig) or new is None
        self._clone_config = new

    @property
    def propagators(self):
        """Instance of the inner class ``Propagators``; its attributes are the propagators in splitting order."""
        return self._propagators

    @propagators.setter
    def propagators(self, new):
        apply_splitting_order(new)
        self._propagators = new
        for cached in ("_prop_list", "_splitting_blocks"):
            if hasattr(self, cached):
                delattr(self, cached)

    @property
    def prop_list(self):
        """List of Propagator objects."""
        if not hasattr(self, "_prop_list"):
            self._prop_list = list(self.propagators.__dict__.values())
        return self._prop_list

    @property
    def base_units(self) -> BaseUnits:
        """Base units of the model."""
        return self._base_units

    @base_units.setter
    def base_units(self, new_units):
        assert isinstance(new_units, BaseUnits)
        self._base_units = new_units

    @property
    def units(self) -> Units:
        """Units of the model."""
        return self._units

    @units.setter
    def units(self, new_units):
        assert isinstance(new_units, Units)
        self._units = new_units

    @property
    def params(self) -> dict:
        """Model parameters passed to __init__() of the class, as dictionary."""
        if not hasattr(self, "_params"):
            self._params = {}
        return self._params

    @params.setter
    def params(self, new):
        assert isinstance(new, dict)
        if "self" in new:
            new.pop("self")
        if "__class__" in new:
            new.pop("__class__")
        self._params = new


class Documentation:
    def __init__(
        self,
        cls: StruphyModel,
    ):
        self.description = self.Content(cls.__doc__ if cls.__doc__ else "Description not available for this model.")
        self.pde = self.Content(cls.doc_pde.__doc__ if cls.doc_pde else "PDE description not available for this model.")
        self.normalization = self.Content(
            cls.doc_normalization.__doc__
            if cls.doc_normalization
            else "Description of normalization not available for this model."
        )
        self.scalar_quantities = self.Content(
            cls.doc_scalar_quantities.__doc__
            if cls.doc_scalar_quantities
            else "Description of scalar quantities not available for this model."
        )
        self.discretization = self.Content(
            cls.doc_discretization()
            if cls.doc_discretization
            else "Description of discretization not available for this model."
        )
        self.long_description = self.Content(
            cls.doc_long_description.__doc__
            if cls.doc_long_description
            else "Long description not available for this model."
        )
        self.examples = self.Content(
            cls.doc_examples.__doc__ if cls.doc_examples else "Examples not available for this model."
        )
        self.use_cases = self.Content(
            cls.doc_use_cases.__doc__ if cls.doc_use_cases else "Use cases not available for this model."
        )
        self.cannot_be_used_for = self.Content(
            cls.doc_cannot_be_used_for.__doc__
            if cls.doc_cannot_be_used_for
            else "Information on scenarios for which the model is not suitable is not available."
        )
        self.model_properties = self.Content(
            f"**Model type:** {cls.model_type()}\n- **Velocity scale:** {cls.velocity_scale}\n- **Bulk species:** {cls.bulk_species}"
        )

    class Content:
        def __init__(self, rst, md=None, html=None):
            self.rst = rst
            self.md = md or rst_to_markdown(rst)
            self.html = html or rst_to_html(rst)
