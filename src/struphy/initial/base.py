import copy
import logging
from abc import ABCMeta, abstractmethod
from typing import Callable

import cunumpy as xp

from struphy.io.options import LiteralOptions
from struphy.utils.docstring_converter import rst_to_html, rst_to_latex, rst_to_markdown
from struphy.utils.ipython_compat import HTML, display
from struphy.utils.utils import __class_with_params_repr_no_defaults__, check_option, unit_basis

logger = logging.getLogger("struphy")

DEFAULT_GIVEN_IN_BASIS = {"0": "0", "3": "0", "1": "v", "2": "v", "v": "v"}
"""Basis of a perturbation with ``given_in_basis=None``, by the p-form of the target space: a scalar function
(``"0"``) for the scalar spaces H1 and L2, the contra-variant logical components (``"v"``) for the vector spaces
Hcurl, Hdiv and H1vec."""

_VALID_GIVEN_IN_BASIS = {
    "scalar": {"0", "3", "physical", "physical_at_eta"},
    "vector": {"1", "2", "v", "unit", "physical", "physical_at_eta"},
}


def resolve_given_in_basis(given_in_basis: LiteralOptions.GivenInBasis, out_form: str) -> str:
    """The basis in which a perturbation is interpreted when it initializes a field of p-form ``out_form``.

    Parameters
    ----------
    given_in_basis : str | None
        The ``given_in_basis`` of the perturbation; ``None`` selects the default of ``out_form``
        (see :data:`DEFAULT_GIVEN_IN_BASIS`). The deprecated name ``"norm"`` is mapped to ``"unit"``.

    out_form : str
        The p-form of the target space: ``"0"``, ``"3"`` (scalar) or ``"1"``, ``"2"``, ``"v"`` (vector).

    Returns
    -------
    str
        The basis, checked to fit the target (e.g. ``"unit"`` only for vector targets).
    """
    if out_form not in DEFAULT_GIVEN_IN_BASIS:
        raise ValueError(f"unknown target form {out_form!r}, must be one of {list(DEFAULT_GIVEN_IN_BASIS)}")
    if given_in_basis is None:
        return DEFAULT_GIVEN_IN_BASIS[out_form]
    basis = unit_basis(given_in_basis)
    kind = "scalar" if out_form in {"0", "3"} else "vector"
    if basis not in _VALID_GIVEN_IN_BASIS[kind]:
        raise ValueError(
            f"given_in_basis={basis!r} does not fit the {kind} target form {out_form!r}; "
            f"use one of {sorted(_VALID_GIVEN_IN_BASIS[kind])} or None (default {DEFAULT_GIVEN_IN_BASIS[out_form]!r})"
        )
    return basis


class Perturbation(metaclass=ABCMeta):
    r"""Abstract base class for perturbation functions used as initial conditions in simulations.

    This class provides the interface and common functionality for defining perturbation fields
    in logical (eta) or physical coordinate spaces. Subclasses must implement the ``__call__``
    method to define the perturbation as a callable function of spatial coordinates.

    The class supports flexible representation bases (p-forms, vector fields, physical coordinates)
    and allows specification of which component is perturbed for vector-valued quantities.

    Attributes
    ----------
    given_in_basis : str
        Specifies the basis representation of the perturbation. Options:

        - '0', '1', '2', '3' : Differential form basis (0-form=scalar, 1-form, etc.)
        - 'v' : Vector field basis
        - 'physical' : Physical (mapped) domain coordinates
        - 'physical_at_eta' : Physical components evaluated in logical (eta) domain, u(F(eta))
        - 'unit' : Unit tangent vectors (:math:`\delta_i / |\delta_i|` with
          :math:`\delta_i = \partial F / \partial \eta_i`); the former name 'norm' is deprecated
        - None (default) : the default of the space the perturbation initializes, see below.

    comp : int
        Component index for vector-valued perturbations (0-2 for vector components,
        0 for scalar-valued functions). Default is 0.

    Notes
    -----
    With ``given_in_basis=None`` the basis depends on the space of the initialized variable
    (see :meth:`resolve_basis`):

    - H1 and L2 (and the density of an SPH fluid background): ``'0'``, a scalar function of the logical coordinates.
      On L2 it is multiplied by :math:`\sqrt g` (``'0_to_3'``); it is **not** the 3-form component.
    - Hcurl, Hdiv and H1vec (and the velocity of an SPH fluid background): ``'v'``, the contra-variant components
      :math:`a^i` of a vector field :math:`a = a^i\, \delta_i`; **not** 1-/2-form components, **not** Cartesian
      components (``'physical'``) and **not** ``'unit'``.

    Setting ``given_in_basis`` explicitly avoids the surprise.
    Perturbations defined in physical space use ``given_in_basis='physical'`` (set by the class itself where it is
    the only option).

    Examples
    --------
    Subclasses should override ``__call__`` to implement specific perturbation fields:

    >>> class CustomPerturbation(Perturbation):
    ...     def __init__(self):
    ...         self.given_in_basis = 'physical'
    ...     def __call__(self, eta1, eta2, eta3, flat_eval=False):
    ...         return eta1 * eta2  # Example perturbation field
    """

    @abstractmethod
    def __call__(self, eta1, eta2, eta3, flat_eval=False):
        """Evaluate the perturbation field at given coordinates.

        Parameters
        ----------
        eta1, eta2, eta3 : ndarray or float
            Coordinate values in the eta (logical) space, or physical space depending on
            the perturbation's basis representation.

        flat_eval : bool, default=False
            If True, treat inputs as flattened arrays and return flattened output.
            If False, preserve the array shapes for meshgrid-like evaluation.

        Returns
        -------
        ndarray or float
            Perturbation field values at the given coordinates, with shape matching
            the input coordinates (or flattened if flat_eval=True).
        """
        pass

    def prepare_eval_pts(self):
        # TODO: we could prepare the arguments via a method in this base class (flat_eval, sparse meshgrid, etc.).
        pass

    def __repr__(self):
        out = f"{self.__class__.__name__}(\n"
        for k, v in self.params.items():
            out += " " * 4
            out += f"{k}={v},\n"
        out += ")"
        return out

    def __repr_no_defaults__(self):
        return __class_with_params_repr_no_defaults__(self)

    forced_heading_level = 5

    @classmethod
    def _doc_text(cls) -> str:
        return cls.__doc__ if cls.__doc__ else "Description not available for this perturbation."

    @classmethod
    def doc_html(cls) -> str:
        return rst_to_html(cls._doc_text(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def doc_markdown(cls) -> str:
        return rst_to_markdown(cls._doc_text())

    @classmethod
    def doc_latex(cls) -> str:
        return rst_to_latex(cls._doc_text())

    @classmethod
    def doc(cls):
        return display(HTML(cls.doc_html()))

    @classmethod
    def _formula_doc(cls) -> str:
        doc_formula = getattr(cls, "doc_formula", None)
        return doc_formula.__doc__ if doc_formula else "Formula not available for this perturbation."

    @classmethod
    def formula_html(cls) -> str:
        return rst_to_html(cls._formula_doc(), forced_heading_level=cls.forced_heading_level)

    @classmethod
    def formula_markdown(cls) -> str:
        return rst_to_markdown(cls._formula_doc())

    @classmethod
    def formula_latex(cls) -> str:
        return rst_to_latex(cls._formula_doc())

    @classmethod
    def formula(cls):
        return display(HTML(cls.formula_html()))

    @property
    def given_in_basis(self) -> str:
        r"""In which basis the perturbation is represented, set in child class (use the setter below).

        Either
            * '0', '1', '2' or  '3' for a p-form basis
            * 'v' for a vector-field basis
            * 'physical' when defined on the physical (mapped) domain
            * 'physical_at_eta' when given the physical components evaluated on the logical domain, u(F(eta))
            * 'unit' when given in the basis of unit tangent vectors (:math:`\delta_i / |\delta_i|` with
              :math:`\delta_i = \partial F / \partial \eta_i`); the former name 'norm' is deprecated
            * None (default): '0' for scalar spaces (H1, L2), 'v' for vector spaces (Hcurl, Hdiv, H1vec),
              see :meth:`resolve_basis` and the Notes of the class
        """
        return getattr(self, "_given_in_basis", None)

    @given_in_basis.setter
    def given_in_basis(self, new: str):
        check_option(new, LiteralOptions.GivenInBasis)
        self._given_in_basis = unit_basis(new)
        # the parameters (saved with the run) hold the new name too
        if self.params.get("given_in_basis") == "norm":
            self.params["given_in_basis"] = "unit"

    def resolve_basis(self, out_form: str) -> str:
        """The basis in which this perturbation is interpreted when it initializes a field of p-form ``out_form``
        (``"0"``, ``"1"``, ``"2"``, ``"3"`` or ``"v"``): :attr:`given_in_basis`, or its default for ``out_form`` if it
        is None (``"0"`` for scalar, ``"v"`` for vector targets). Does not change the perturbation; raises a
        ``ValueError`` if the basis does not fit the target (e.g. ``"unit"`` for a scalar field)."""
        return resolve_given_in_basis(self.given_in_basis, out_form)

    @property
    def comp(self) -> int:
        """Which component of vector is perturbed (=0 for scalar-valued functions).
        Can be set in child class (use the setter below)."""
        if not hasattr(self, "_comp"):
            self._comp = 0
        return self._comp

    @comp.setter
    def comp(self, new: int):
        assert new in (0, 1, 2)
        self._comp = new

    @property
    def params(self) -> dict:
        """Parameters passed to __init__(), as dictionary."""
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

    def _mask_subdomain(self, *etas, perb_domain: tuple[tuple[float] | None, ...] = (None, None, None)):
        """
        Create mask of particles within perturbation subdomain.

        :param eta: location of each partiles in space
        :param perb_domain : tuple[tuple[float]]
            Subdomain in logical space in which the pertrubation is applied to: ((eta1_min, eta1_max), (eta2_min, eta2_max), (eta3_min, eta3_max)).
            None means apply perturbation to all domain in that direction
        """

        mask = xp.ones_like(etas[0], dtype=bool)

        for i in range(len(perb_domain)):
            if perb_domain[i] is None:
                continue
            mask &= (perb_domain[i][0] <= etas[i]) & (etas[i] <= perb_domain[i][1])

        return mask


class GenericPerturbation(Perturbation):
    """Generic perturbation defined by a user-provided function.

    Parameters
    ----------
    fun: callable
        A function of three variables defining the perturbation: of the physical coordinates (x, y, z) for
        ``given_in_basis="physical"`` (FEEC initial conditions), otherwise of the logical coordinates
        (eta1, eta2, eta3). In the moments of a kinetic background (e.g. the density of a Maxwellian) the
        perturbation is always evaluated at the logical coordinates of the markers or grid points.

    given_in_basis: str
        In which basis the perturbation is represented (see base class).

    comp: int
        Which component (0, 1 or 2) of vector is perturbed (=0 for scalar-valued functions)
    """

    def __init__(
        self,
        fun: callable,
        given_in_basis: LiteralOptions.GivenInBasis = None,
        comp: int = 0,
    ):
        self.params = copy.deepcopy(locals())
        self.fun = fun

        # use the setters
        self.given_in_basis = given_in_basis
        self.comp = comp

    def __call__(self, x, y, z):
        return self.fun(x, y, z)
