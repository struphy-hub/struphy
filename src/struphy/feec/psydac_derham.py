#!/usr/bin/env python3

import logging
from weakref import WeakValueDictionary

import cunumpy as xp
import feectools.core.bsplines as bsp
import numpy as np
from feectools.ddm.cart import DomainDecomposition
from feectools.feec.derivatives import Curl3D, Divergence3D, Gradient3D
from feectools.feec.global_geometric_projectors import (
    GlobalGeometricProjector,
    GlobalGeometricProjectorH1,
    GlobalGeometricProjectorH1vec,
    GlobalGeometricProjectorHcurl,
    GlobalGeometricProjectorHdiv,
    GlobalGeometricProjectorL2,
)
from feectools.fem.grid import FemAssemblyGrid
from feectools.fem.partitioning import create_cart
from feectools.fem.splines import SplineSpace
from feectools.fem.tensor import TensorFemSpace
from feectools.fem.vector import VectorFemSpace
from feectools.linalg.basic import IdentityOperator
from feectools.linalg.block import BlockVector, BlockVectorSpace
from feectools.linalg.kernels.stencil_axpy_3d import stencil_axpy_3d
from feectools.linalg.kernels.stencil_dot_3d import stencil_dot_3d
from feectools.linalg.kernels.stencil_inner_3d import stencil_inner_3d
from feectools.linalg.kernels.stencil_transpose_3d import stencil_transpose_3d
from feectools.linalg.stencil import StencilVector, StencilVectorSpace
from maybempi import MPI, SerialComm

from struphy.bsplines.kernels.eval_spline_mpi_markers import eval_spline_mpi_markers
from struphy.bsplines.kernels.eval_spline_mpi_matrix import eval_spline_mpi_matrix
from struphy.bsplines.kernels.eval_spline_mpi_sparse_meshgrid import eval_spline_mpi_sparse_meshgrid
from struphy.bsplines.kernels.eval_spline_mpi_tensor_product_fixed import eval_spline_mpi_tensor_product_fixed
from struphy.feec.linear_operators import BoundaryOperator
from struphy.feec.local_projectors_kernels import get_local_problem_size, select_quasi_points
from struphy.feec.projectors import CommutingProjector, CommutingProjectorLocal
from struphy.feec.utilities import get_quad_grids
from struphy.fields_background.base import FluidEquilibrium, MHDequilibrium
from struphy.geometry.base import Domain
from struphy.geometry.utilities import TransformedPformComponent
from struphy.initial import perturbations
from struphy.initial.base import Perturbation
from struphy.initial.perturbations import Noise
from struphy.io.options import DerhamOptions, FieldsBackground, LiteralOptions
from struphy.kernel_arguments.pusher_args_cuda import CudaDerhamArguments
from struphy.kernel_arguments.pusher_args_kernels import DerhamArguments
from struphy.kernel_arguments.spline_args_cuda import CudaSplineArguments
from struphy.kernel_arguments.spline_args_kernels import SplineArguments
from struphy.polar.basic import PolarDerhamSpace, PolarVector
from struphy.polar.extraction_operators import PolarExtractionBlocksC1
from struphy.polar.linear_operators import PolarExtractionOperator, PolarLinearOperator
from struphy.topology.grids import TensorProductGrid
from struphy.utils.utils import check_option

NonTrivialBC = LiteralOptions.OptsNonTrivialBoundaryCondition
space_to_form = {
    "H1": "0",
    "Hcurl": "1",
    "Hdiv": "2",
    "L2": "3",
    "H1vec": "v",
}

logger = logging.getLogger("struphy")


class DiscreteDerham:
    """Discrete 3D de Rham sequence built from four FE spaces.

    Used internally by ``Derham`` (via ``Derham.init_derham``) to create the base FE spaces and derivative operators
    before boundary, polar, and projector augmentations are added.

    The sequence is represented as

    ``V0 --grad--> V1 --curl--> V2 --div--> V3``

    where ``V0`` is an ``H1``-conforming scalar space, ``V1`` an ``Hcurl``
    vector space, ``V2`` an ``Hdiv`` vector space, and ``V3`` an ``L2``
    scalar space.

    The auxiliary space (H^1)^3 for vector fields is also built for projection and polar extraction purposes,
    but it is not part of the proper de Rham sequence.

    Moreover, the 1D FEM spaces (serial, not distributed) in each direction are built from the corresponding 3D spaces,
    and stored as attributes for building Kronecker matrices.

    Parameters
    ----------
    V0 : TensorFemSpace
        First space of the de Rham sequence : H1 space
    V1 : VectorFemSpace
        Second space of the de Rham sequence : Hcurl space
    V2 : VectorFemSpace
        Third space of the de Rham sequence : Hdiv space
    V3 : TensorFemSpace
        Fourth space of the de Rham sequence : L2 space

    Notes
    -----
    On construction, differential operators are created and attached to the
    input spaces as convenience attributes:

    - ``V0.grad`` and ``V0.diff``
    - ``V1.curl`` and ``V1.diff``
    - ``V2.div`` and ``V2.diff``
    """

    def __init__(self, V0: TensorFemSpace, V1: VectorFemSpace, V2: VectorFemSpace, V3: TensorFemSpace):
        spaces = [V0, V1, V2, V3]
        assert all(isinstance(space, (TensorFemSpace, VectorFemSpace)) for space in spaces)
        # H1^3 space for vector fields (not part of the proper de Rham sequence, but useful for the projectors and polar extraction operators)
        Vv = VectorFemSpace(V0, V0, V0)
        Vv.symbolic_space = "H1vec"

        self._V0 = V0
        self._V1 = V1
        self._V2 = V2
        self._V3 = V3
        self._Vv = Vv
        self._spaces = tuple(spaces + [Vv])
        self._dim = 3

        D0 = Gradient3D(V0, V1)
        D1 = Curl3D(V1, V2)
        D2 = Divergence3D(V2, V3)

        V0.diff = V0.grad = D0
        V1.diff = V1.curl = D1
        V2.diff = V2.div = D2

        # construct 1D FEM spaces H1 and L2 (serial, not distributed) in each direction, for building Kronecker matrices
        self._H1_1d_serial = []
        self._L2_1d_serial = []
        for d in range(3):
            H1_space = V0.spaces[d]
            L2_space = V3.spaces[d]

            # domain decomposition without MPI communicator (serial case) for building the 1D spaces
            H1_domain_decomp = DomainDecomposition(
                [H1_space.ncells],
                [H1_space.periodic],
            )
            L2_domain_decomp = DomainDecomposition(
                [L2_space.ncells],
                [L2_space.periodic],
            )
            H1_space_tensor = TensorFemSpace(H1_domain_decomp, H1_space)
            L2_space_tensor = TensorFemSpace(L2_domain_decomp, L2_space)

            H1_space_tensor.symbolic_space = f"H1_1d_eta{d + 1}"
            L2_space_tensor.symbolic_space = f"L2_1d_eta{d + 1}"

            self._H1_1d_serial.append(H1_space_tensor)
            self._L2_1d_serial.append(L2_space_tensor)

    # --------------------------------------------------------------------------
    @property
    def dim(self) -> int:
        """Dimension of the physical and logical domains, which are assumed to be the same."""
        return self._dim

    @property
    def V0(self) -> TensorFemSpace:
        """First space of the de Rham sequence : H1 space"""
        return self._V0

    @property
    def V1(self) -> VectorFemSpace:
        """Second space of the de Rham sequence : Hcurl space"""
        return self._V1

    @property
    def V2(self) -> VectorFemSpace:
        """Third space of the de Rham sequence : Hdiv space"""
        return self._V2

    @property
    def V3(self) -> TensorFemSpace:
        """Fourth space of the de Rham sequence : L2 space"""
        return self._V3

    @property
    def Vv(self) -> VectorFemSpace:
        """Auxiliary H1^3 space for vector fields, used for projection and polar extraction purposes."""
        return self._Vv

    @property
    def spaces(self) -> tuple[TensorFemSpace | VectorFemSpace, ...]:
        """Spaces of the proper de Rham sequence (excluding Hvec)."""
        return self._spaces

    @property
    def derivatives_as_matrices(self):
        """Differential operators of the De Rham sequence as LinearOperator objects."""
        return tuple(V.diff.linop for V in self.spaces[:-2])

    @property
    def derivatives(self):
        """Differential operators of the De Rham sequence as `DiffOperator` objects.

        Those are objects with `domain` and `codomain` properties that are `FemSpace`,
        they act on `FemField` (they take a `FemField` of their `domain` as input and return
        a `FemField` of their `codomain`.
        """
        return tuple(V.diff for V in self.spaces[:-2])

    @property
    def H1_1d_serial(self) -> tuple[TensorFemSpace, TensorFemSpace, TensorFemSpace]:
        """The 1D H1 spaces in each direction (no domain decomposition), built from the corresponding 3D spaces."""
        return tuple(self._H1_1d_serial)

    @property
    def L2_1d_serial(self) -> tuple[TensorFemSpace, TensorFemSpace, TensorFemSpace]:
        """The 1D L2 spaces in each direction (no domain decomposition), built from the corresponding 3D spaces."""
        return tuple(self._L2_1d_serial)

    # --------------------------------------------------------------------------
    def projectors(self, *, kind="global", nquads=None) -> tuple[GlobalGeometricProjector, ...]:
        """Projectors mapping callable functions of the physical coordinates to a
        corresponding `FemField` object in the De Rham sequence.

        Parameters
        ----------
        kind : str
            Type of the projection : at the moment, only global is accepted and
            returns geometric commuting projectors based on interpolation/histopolation
            for the De Rham sequence (GlobalGeometricProjector objects).

        nquads : list(int) | tuple(int)
            Number of quadrature points along each direction, to be used in Gauss
            quadrature rule for computing the (approximated) degrees of freedom.

        Returns
        -------
        P0, ..., Pn : callables
            Projectors that can be called on any callable function that maps
            from the physical space to R (scalar case) or R^d (vector case) and
            returns a FemField belonging to the i-th space of the De Rham sequence
        """

        if not (kind == "global"):
            raise NotImplementedError("only global projectors are available")

        if nquads is None:
            nquads = [degree + 1 for degree in self.V0.degree]
        elif isinstance(nquads, int):
            nquads = [nquads] * self.dim
        else:
            assert hasattr(nquads, "__iter__")
            nquads = list(nquads)

        assert all(isinstance(nq, int) for nq in nquads)
        assert all(nq >= 1 for nq in nquads)

        P0 = GlobalGeometricProjectorH1(self.V0)
        P1 = GlobalGeometricProjectorHcurl(self.V1, nquads)
        P2 = GlobalGeometricProjectorHdiv(self.V2, nquads)
        P3 = GlobalGeometricProjectorL2(self.V3, nquads)

        return P0, P1, P2, P3


class SplineAttributes1D:
    """Container for 1D spline metadata extracted from a 3D FE space.

    This helper precomputes and stores per-direction information needed by
    projection operators, quadrature-based assembly, and spline evaluation
    kernels. It supports both scalar (`TensorFemSpace`) and vector-valued
    (`VectorFemSpace`) spaces.

    Parameters
    ----------
    femspace : TensorFemSpace | VectorFemSpace
        Finite-element space from which the 1D spline information is derived.

    nquads : tuple[int, int, int]
        Number of quadrature points in each logical direction
        ``(eta_1, eta_2, eta_3)`` for numerical integration grids.

    nquads_proj : tuple[int, int, int]
        Number of quadrature points in each logical direction used to build
        projection point/weight sets.

    polar_splines : bool, default=False
        Polar spline regularity flag. ``False`` selects standard tensor-product
        splines, while ``True`` enables C1 polar splines (including the optional
        shift of points near ``eta_1 = 0`` where required).

    local_projectors : bool, default=False
        If ``True``, also computes quasi-interpolation point/weight grids used
        by local commuting projectors.

    Notes
    -----
    Data layout depends on the input space type:

    - scalar space: each attribute is indexed by direction;
    - vector space: each attribute is indexed by component, then direction.

    The class stores:

    - spline descriptors (number of basis functions, spline kind),
    - projection grids (points, weights, sub-interval markers),
    - optional local-projector grids,
    - quadrature grids (points, weights, spans, basis values).
    """

    def __init__(
        self,
        femspace: TensorFemSpace | VectorFemSpace,
        nquads: tuple[int, int, int],
        nquads_proj: tuple[int, int, int],
        polar_splines: bool = False,
        local_projectors: bool = False,
    ):
        # inputs
        assert isinstance(femspace, (TensorFemSpace, VectorFemSpace))
        self._femspace = femspace
        self._nquads = nquads
        self._nq_pr = nquads_proj
        self._local_projectors = local_projectors
        self._polar_splines = polar_splines

        # grid attributes
        self._nbasis = []
        self._spline_types = []
        self._spline_types_pyccel = []

        self._proj_grid_pts = []
        self._proj_grid_wts = []
        self._proj_grid_subs = []

        if local_projectors:
            self._proj_loc_grid_pts = []
            self._proj_loc_grid_wts = []
        else:
            self._proj_loc_grid_pts = None
            self._proj_loc_grid_wts = None

        self._quad_grid_pts = []
        self._quad_grid_wts = []
        self._quad_grid_spans = []
        self._quad_grid_bases = []

        if isinstance(femspace, TensorFemSpace):
            self._tensor_spaces = (femspace,)
        else:
            self._tensor_spaces = femspace.spaces

        for comp_space in self._tensor_spaces:
            assert isinstance(comp_space, TensorFemSpace)

            self._nbasis += [[]]
            self._spline_types += [[]]
            self._spline_types_pyccel += [[]]
            self._proj_grid_pts += [[]]
            self._proj_grid_wts += [[]]
            if local_projectors:
                self._proj_loc_grid_pts += [[]]
                self._proj_loc_grid_wts += [[]]
            self._proj_grid_subs += [[]]
            self._quad_grid_pts += [[]]
            self._quad_grid_wts += [[]]
            self._quad_grid_spans += [[]]
            self._quad_grid_bases += [[]]

            # space iterates over each of the spatial coordinates.
            for d, (space, s, e, quad_grid, nquad) in enumerate(
                zip(
                    comp_space.spaces,
                    comp_space.coeff_space.starts,
                    comp_space.coeff_space.ends,
                    get_quad_grids(comp_space, self.nquads),
                    self.nquads,
                ),
            ):
                assert isinstance(space, SplineSpace)
                fag = quad_grid[nquad]
                assert isinstance(fag, FemAssemblyGrid)

                self._nbasis[-1] += [space.nbasis]
                self._spline_types[-1] += [space.basis]
                self._spline_types_pyccel[-1] += [
                    int(space.basis == "M"),
                ]

                if local_projectors:
                    ptsloc, wtsloc = get_pts_and_wts_quasi(
                        space,
                        polar_shift=d == 0 and self.polar_splines,
                    )
                    self._proj_loc_grid_pts[-1] += [ptsloc]
                    self._proj_loc_grid_wts[-1] += [wtsloc]

                pts, wts, subs = get_pts_and_wts(
                    space,
                    s,
                    e,
                    n_quad=self.nquads_proj[d],
                    polar_shift=d == 0 and self.polar_splines,
                )
                self._proj_grid_subs[-1] += [subs]

                self._proj_grid_pts[-1] += [pts]
                self._proj_grid_wts[-1] += [wts]
                self._quad_grid_pts[-1] += [fag.points]
                self._quad_grid_wts[-1] += [fag.weights]
                self._quad_grid_spans[-1] += [
                    fag.spans,
                ]
                self._quad_grid_bases[-1] += [
                    fag.basis,
                ]

            self._nbasis[-1] = tuple(self.nbasis[-1])
            self._spline_types[-1] = tuple(self.spline_types[-1])
            self._proj_grid_subs[-1] = tuple(self.proj_grid_subs[-1])
            self._proj_grid_pts[-1] = tuple(self.proj_grid_pts[-1])
            self._proj_grid_wts[-1] = tuple(self.proj_grid_wts[-1])
            self._quad_grid_pts[-1] = tuple(self.quad_grid_pts[-1])
            self._quad_grid_wts[-1] = tuple(self.quad_grid_wts[-1])
            self._quad_grid_spans[-1] = tuple(self.quad_grid_spans[-1])
            self._quad_grid_bases[-1] = tuple(self.quad_grid_bases[-1])

            # inputs of pyccel kernels, kept on the host
            self._spline_types_pyccel[-1] = np.array(
                self._spline_types_pyccel[-1],
            )

        self._nbasis = tuple(self.nbasis)
        self._spline_types = tuple(self.spline_types)
        self._spline_types_pyccel = tuple(self.spline_types_pyccel)
        self._proj_grid_subs = tuple(self.proj_grid_subs)
        self._proj_grid_pts = tuple(self.proj_grid_pts)
        self._proj_grid_wts = tuple(self.proj_grid_wts)
        self._quad_grid_pts = tuple(self.quad_grid_pts)
        self._quad_grid_wts = tuple(self.quad_grid_wts)
        self._quad_grid_spans = tuple(self.quad_grid_spans)
        self._quad_grid_bases = tuple(self.quad_grid_bases)

    # ---------------
    # Input arguments
    # ---------------
    @property
    def femspace(self) -> TensorFemSpace | VectorFemSpace:
        """The 3d tensor product spline space (scalar or vector valued) from which the 1d spline space information is derived."""
        return self._femspace

    @property
    def nquads(self) -> tuple[int, int, int]:
        """The number of quadrature points in each direction for numerical integration."""
        return self._nquads

    @property
    def nquads_proj(self) -> tuple[int, int, int]:
        """The number of quadrature points in each direction for the projection."""
        return self._nq_pr

    @property
    def polar_splines(self) -> bool:
        """The polar splines flag."""
        return self._polar_splines

    @property
    def local_projectors(self) -> bool:
        """Whether to use local projectors."""
        return self._local_projectors

    # ----------------------------------
    # Derived 1d spline space attributes
    # ----------------------------------
    @property
    def tensor_spaces(self) -> tuple[TensorFemSpace, ...]:
        """The underlying tensor product spaces (one per component for vector-valued spaces)."""
        return self._tensor_spaces

    @property
    def nbasis(self) -> tuple[tuple[int]]:
        """Tuple of number of basis functions in each direction for each component of the vector space."""
        return self._nbasis

    @property
    def spline_types(self) -> tuple[tuple[str]]:
        """Tuple of spline types in each direction ('B' or 'M') for each component of the vector space."""
        return self._spline_types

    @property
    def spline_types_pyccel(self) -> tuple[np.ndarray]:
        """Tuple of spline types in each direction as integers (0 for 'B', 1 for 'M') for each component of the vector space."""
        return self._spline_types_pyccel

    @property
    def proj_grid_pts(self) -> tuple[tuple[xp.ndarray]]:
        """Tuple of projection grid points in each direction for each component of the vector space."""
        return self._proj_grid_pts

    @property
    def proj_grid_wts(self) -> tuple[tuple[xp.ndarray]]:
        """Tuple of projection grid weights in each direction for each component of the vector space."""
        return self._proj_grid_wts

    @property
    def proj_grid_subs(self) -> tuple[tuple[xp.ndarray]]:
        """Tuple of projection grid sub-interval indices in each direction for each component of the vector space."""
        return self._proj_grid_subs

    @property
    def proj_loc_grid_pts(self) -> tuple[tuple[xp.ndarray]] | None:
        """Tuple of local projection grid points in each direction for each component of the vector space."""
        return self._proj_loc_grid_pts

    @property
    def proj_loc_grid_wts(self) -> tuple[tuple[xp.ndarray]] | None:
        """Tuple of local projection grid weights in each direction for each component of the vector space."""
        return self._proj_loc_grid_wts

    @property
    def quad_grid_pts(self) -> tuple[tuple[xp.ndarray]]:
        """Tuple of quadrature grid points in each direction for each component of the vector space.
        The indexing is [global element, local quadrature point].
        The length of the first dimension is the number of elements (cells)."""
        return self._quad_grid_pts

    @property
    def quad_grid_wts(self) -> tuple[tuple[xp.ndarray]]:
        """Tuple of quadrature grid weights in each direction for each component of the vector space.
        The indexing is [global element, local quadrature point].
        The length of the first dimension is the number of elements (cells)."""
        return self._quad_grid_wts

    @property
    def quad_grid_spans(self) -> tuple[tuple[xp.ndarray]]:
        """Tuple of quadrature grid basis function spans in each direction for each component of the vector space.
        The span is the index of the last non-vanishing spline on each grid element
        (cell). The length of the returned array is the number of elements (cells)."""
        return self._quad_grid_spans

    @property
    def quad_grid_bases(self) -> tuple[tuple[xp.ndarray]]:
        """Tuple of quadrature grid basis function values in each direction for each component of the vector space.
        Indexing is [global element, basis function, derivative, local quadrature point].
        The length of the first dimension is the number of elements (cells)."""
        return self._quad_grid_bases


class Derham:
    """High-level discrete de Rham complex on the 3D logical unit cube.

    The class builds a tensor-product base complex through ``DiscreteDerham``
    and augments it with optional boundary enforcement, optional C1 polar
    extraction operators, and commuting projectors. It also stores convenient
    metadata (1D spline attributes, decomposition helpers, index arrays) used
    by initialization, evaluation, and kernel interfaces.

    .. image:: ../../pics/polar_derham.png

    Parameters
    ----------
    grid : TensorProductGrid
        The FEEC grid.

    options: DerhamOptions
        The options for building the discrete de Rham sequence, including spline degrees, boundary conditions, quadrature options, polar spline options, and projector options.

    comm: Intracomm
        MPI communicator (sub_comm if clones are used).

    domain : Domain, optional
        The Struphy domain object for evaluating the mapping F : [0, 1]^3 --> R^3 and the corresponding metric coefficients.

    domain_decomposition : DomainDecomposition, optional
        Prescribed MPI decomposition of the elements, e.g. ``fine_derham.domain_decomposition.coarsen(...)``
        for an aligned multigrid level. Must match ``grid.num_elements`` and the periodicity from ``options.bcs``,
        and be built on ``comm``. If None (default), it is computed from ``comm`` and ``grid.mpi_dims_mask``.
    allow_few_periodic_elements : bool
        A periodic direction with ``num_elements <= degree`` (degree >= 2) gives wrong projections and raises a
        ValueError; True logs a warning instead (only for reading the output of old runs with such grids).

    Notes
    -----
    The underlying base sequence is

    ``V0 --grad--> V1 --curl--> V2 --div--> V3``.

    An auxiliary ``H1vec`` FEM space is also built for vector-field projection
    and polar extraction machinery.
    """

    def __init__(
        self,
        grid: TensorProductGrid,
        options: DerhamOptions,
        comm: MPI.Intracomm = None,
        domain: Domain = None,
        *,
        domain_decomposition: DomainDecomposition | None = None,
        allow_few_periodic_elements: bool = False,
    ):

        # inputs
        self._grid = grid
        self._options = options
        self._comm = comm
        self._domain = domain

        # number of grid cells
        num_elements = grid.num_elements
        # mpi coeff decomposition
        mpi_dims_mask = grid.mpi_dims_mask
        # spline degrees
        degree = options.degree
        # boundary conditions
        bcs = options.bcs
        # Number of quadrature points per histopolation cell
        nquads_proj = options.nquads_proj
        # Number of quadrature points per grid cell for L^2
        nquads = options.nquads
        # C^k smoothness at eta_1=0 for polar domains
        polar_splines = options.polar_splines
        # local commuting projectors
        local_projectors = options.local_projectors

        # number of elements and spline degrees in each direction
        assert len(num_elements) == 3
        assert len(degree) == 3
        self._num_elements = tuple(num_elements)
        self._degree = tuple(degree)

        # setting boundary conditions, default is periodic in all directions
        self._bcs = tuple(bcs)

        self._spl_kind = [True] * 3
        self._dirichlet_bc = [[False, False], [False, False], [False, False]]

        assert len(bcs) == 3, (
            f"bcs must be a tuple of length 3, one for each spatial direction. Got {len(bcs)} entries."
        )

        # check for non-periodic BCs:
        for d, bc in enumerate(bcs):
            if bc is not None:
                self._spl_kind[d] = False
                assert len(bc) == 2, (
                    f"Each entry of bcs must be a tuple of length 2, indicating the left and right boundary conditions. Got {len(bc)} entries for {bc}."
                )
                if bc[0] == "dirichlet":
                    self._dirichlet_bc[d][0] = True
                if bc[1] == "dirichlet":
                    self._dirichlet_bc[d][1] = True

        self._spl_kind = tuple(self._spl_kind)
        self._dirichlet_bc = tuple(tuple(b) for b in self._dirichlet_bc)

        # periodic splines need more elements than the degree: with num_elements == degree >= 2 each basis function
        # (support degree + 1 elements) overlaps itself and the projections are wrong (e.g. the interpolant of 1 is 1.2
        # for 3 cubic elements); num_elements < degree is rejected by the domain decomposition, 1 element of degree 1
        # (an ignorable direction) is fine
        for d, (periodic, n_el, p) in enumerate(zip(self._spl_kind, num_elements, degree)):
            if periodic and p >= 2 and n_el <= p:
                message = (
                    f"Direction {d + 1} is periodic with {n_el} element(s) of degree {p}: periodic splines need "
                    f"num_elements >= degree + 1 = {p + 1} (or degree 1 with any number of elements). Increase "
                    "num_elements or lower the degree in this direction."
                )
                if not allow_few_periodic_elements:
                    raise ValueError(message)
                logger.warning(message + " The projections of this grid are wrong (results of such runs too).")

        # quadrature points: default degree + 1 for exact integration of degree 2p+1 polynomials
        if nquads is None:
            self._nquads = tuple([pi + 1 for pi in degree])
        else:
            assert len(nquads) == 3
            self._nquads = tuple(nquads)

        # histopololation points: default degree + 1 : exact integration of degree 2p+1 polynomials
        if nquads_proj is None:
            self._nq_pr = tuple([pi + 1 for pi in degree])
        else:
            assert len(nquads_proj) == 3
            self._nq_pr = tuple(nquads_proj)

        # smoothness at the polar singularity: default False for standard tensor product splines, or True for C1 polar splines
        self._polar_splines = polar_splines

        # solver for the poloidal matrices in the 2D x 1D Kronecker solves of polar projections
        self._polar_poloidal_solver = options.polar_poloidal_solver

        # Other derived properties
        self._mpi_dims_mask = mpi_dims_mask
        with_projectors = True  # projectors are always built in the current implementation, but this flag can be used to skip their construction if not needed
        self._with_projectors = with_projectors
        self._with_local_projectors = local_projectors

        # ---------------------------------------
        # Setting up the discrete Derham sequence
        # ---------------------------------------

        # use psydac or feectools fork
        try:
            import psydac
        except ModuleNotFoundError:
            pass
        use_feectools = True

        derham = self.init_derham(
            num_elements,
            self.degree,
            self.spl_kind,
            comm=self.comm,
            mpi_dims_mask=mpi_dims_mask,
            use_feectools=use_feectools,
            domain_decomposition=domain_decomposition,
        )

        # FEM spaces
        self._V0fem = derham.V0
        self._V1fem = derham.V1
        self._V2fem = derham.V2
        self._V3fem = derham.V3
        self._Vvfem = derham.Vv
        self._H1_1d_serial = derham.H1_1d_serial
        self._L2_1d_serial = derham.L2_1d_serial

        # 1d spline spaces attributes for projector grids and polar extraction operators
        self._V0splines = SplineAttributes1D(
            derham.V0,
            self.nquads,
            self.nquads_proj,
            polar_splines=self.polar_splines,
            local_projectors=local_projectors,
        )
        self._V1splines = SplineAttributes1D(
            derham.V1,
            self.nquads,
            self.nquads_proj,
            polar_splines=self.polar_splines,
            local_projectors=local_projectors,
        )
        self._V2splines = SplineAttributes1D(
            derham.V2,
            self.nquads,
            self.nquads_proj,
            polar_splines=self.polar_splines,
            local_projectors=local_projectors,
        )
        self._V3splines = SplineAttributes1D(
            derham.V3,
            self.nquads,
            self.nquads_proj,
            polar_splines=self.polar_splines,
            local_projectors=local_projectors,
        )
        self._Vvsplines = SplineAttributes1D(
            derham.Vv,
            self.nquads,
            self.nquads_proj,
            polar_splines=self.polar_splines,
            local_projectors=local_projectors,
        )

        self._H1_1d_serial_splines = []
        self._L2_1d_serial_splines = []
        for n, (H1_space, L2_space) in enumerate(zip(self.H1_1d_serial, self.L2_1d_serial)):
            self._H1_1d_serial_splines += [
                SplineAttributes1D(
                    H1_space,
                    (self.nquads[n],),
                    (self.nquads_proj[n],),
                    polar_splines=False,  # the 1d spaces are not polar, even if the 3d space is
                    local_projectors=False,
                )
            ]
            self._L2_1d_serial_splines += [
                SplineAttributes1D(
                    L2_space,
                    (self.nquads[n],),
                    (self.nquads_proj[n],),
                    polar_splines=False,  # the 1d spaces are not polar, even if the 3d space is
                    local_projectors=False,
                )
            ]
        self._H1_1d_serial_splines = tuple(self._H1_1d_serial_splines)
        self._L2_1d_serial_splines = tuple(self._L2_1d_serial_splines)

        # break points in the three spatial directions
        self._breaks = [space.breaks for space in derham.V0.spaces]

        # arrays for 1d spline indices of N-splines and D-splines
        self._indN = [
            (
                xp.indices((space.ncells, space.degree + 1))[1]
                + xp.arange(
                    space.ncells,
                )[:, None]
            )
            % space.nbasis
            for space in derham.V0.spaces
        ]
        self._indD = [
            (
                xp.indices((space.ncells, space.degree + 1))[1]
                + xp.arange(
                    space.ncells,
                )[:, None]
            )
            % space.nbasis
            for space in derham.V3.spaces
        ]

        # Coefficient spaces
        self._V0 = self._V0fem.coeff_space
        self._V1 = self._V1fem.coeff_space
        self._V2 = self._V2fem.coeff_space
        self._V3 = self._V3fem.coeff_space
        self._Vv = self._Vvfem.coeff_space

        # polar spaces, these will be just the tensor prodict spaces if polar_splines=False, and the polar subspaces if polar_splines=True, TODO: separate clearly tensor from polar
        if not self.polar_splines:
            self._ck_blocks = None
        else:
            assert self.domain is not None
            self._ck_blocks = PolarExtractionBlocksC1(self.domain, self)

        # Polar spaces share live factors; obsolete mass-weight factors are not retained.
        self._polar_factorization_cache = WeakValueDictionary()
        V0pol, V1pol, V2pol, V3pol, Vvpol = self._assemble_polar_extraction_operators()

        self._V0pol = V0pol
        self._V1pol = V1pol
        self._V2pol = V2pol
        self._V3pol = V3pol
        self._Vvpol = Vvpol

        # Homogeneous Dirichlet boundary operators
        self._boundary_ops = {}
        for sp_id, sp_form in self.space_to_form.items():
            space = self.polar_coeff_spaces[sp_form]  # TODO: disentagle tensor from polar spaces
            if all([dir_bc == (False, False) for dir_bc in self.dirichlet_bc]):
                self._boundary_ops[sp_form] = IdentityOperator(space)
            else:
                self._boundary_ops[sp_form] = BoundaryOperator(
                    space,
                    sp_id,
                    self.dirichlet_bc,
                )
            # We also store the boundary operator with the space id, for easier access
            self._boundary_ops[sp_id] = self._boundary_ops[sp_form]

        # exterior derivatives TODO: disentagle tensor from polar spaces
        self._grad, self._curl, self._div = derham.derivatives_as_matrices
        self._grad_tp, self._curl_tp, self._div_tp = self._grad, self._curl, self._div

        if self.polar_splines:
            self._grad = PolarLinearOperator(
                self.V0pol,
                self.V1pol,
                self._grad,
                self.ck_blocks.grad_pol_to_ten,
                self.ck_blocks.grad_pol_to_pol,
                self.ck_blocks.grad_e3,
            )
            self._curl = PolarLinearOperator(
                self.V1pol,
                self.V2pol,
                self._curl,
                self.ck_blocks.curl_pol_to_ten,
                self.ck_blocks.curl_pol_to_pol,
                self.ck_blocks.curl_e3,
            )
            self._div = PolarLinearOperator(
                self.V2pol,
                self.V3pol,
                self._div,
                self.ck_blocks.div_pol_to_ten,
                self.ck_blocks.div_pol_to_pol,
                self.ck_blocks.div_e3,
            )

        self._grad_bcfree = self._grad
        self._curl_bcfree = self._curl
        self._div_bcfree = self._div

        self._grad = self.boundary_ops["1"] @ self._grad @ self.boundary_ops["0"].T
        self._curl = self.boundary_ops["2"] @ self._curl @ self.boundary_ops["1"].T
        self._div = self.boundary_ops["3"] @ self._div @ self.boundary_ops["2"].T

        # commuting projectors
        if with_projectors:
            P0, P1, P2, P3, Pv = self._assemble_projectors(
                *derham.projectors(nquads=self.nquads_proj),
                GlobalGeometricProjectorH1vec(self.Vvfem),
            )
            if self.with_local_projectors:
                P0loc, P1loc, P2loc, P3loc, Pvloc = self._assemble_local_projectors()
            else:
                P0loc = P1loc = P2loc = P3loc = Pvloc = None
        else:
            P0 = P1 = P2 = P3 = Pv = None

        self._P0glob = P0
        self._P1glob = P1
        self._P2glob = P2
        self._P3glob = P3
        self._Pvglob = Pv

        if self.with_local_projectors:
            self._P0 = self._P0loc = P0loc
            self._P1 = self._P1loc = P1loc
            self._P2 = self._P2loc = P2loc
            self._P3 = self._P3loc = P3loc
            self._Pv = self._Pvloc = Pvloc
        else:
            self._P0 = P0
            self._P1 = P1
            self._P2 = P2
            self._P3 = P3
            self._Pv = Pv

        # distribute info on domain decomposition
        self._domain_array = self._get_domain_array()
        self._breaks_loc = [
            self.breaks[k][self.domain_decomposition.starts[k] : self.domain_decomposition.ends[k] + 2]
            for k in range(3)
        ]

        self._index_array = self._get_index_array(
            self.domain_decomposition,
        )
        self._index_array_N = self._get_index_array(self.coeff_spaces["0"].cart)
        self._index_array_D = self._get_index_array(self.coeff_spaces["3"].cart)

        self._neighbours = self._get_neighbours()

        # collect arguments for kernels (the knots of feectools are host arrays on every array backend):
        # the pyccel class on the NumPy backend, its CUDA version on the CuPy backend
        args_class = CudaDerhamArguments if xp.get_backend() == "cupy" else DerhamArguments
        self._args_derham = args_class(
            xp.asarray(self.degree, dtype=xp.int64),
            *(xp.asarray(t) for t in self.V0fem.knots),
            xp.asarray(self.V0.starts, dtype=xp.int64),
        )

        logger.debug("\nDERHAM:")
        logger.debug(f"{'number of elements:'.ljust(25)} {num_elements}")
        logger.debug(f"{'spline degrees:'.ljust(25)} {degree}")
        logger.debug(f"{'boundary conditions:'.ljust(25)} {bcs}")
        logger.debug(f"{'GL quad pts (L2):'.ljust(25)} {nquads}")
        logger.debug(f"{'GL quad pts (hist):'.ljust(25)} {nquads_proj}")
        logger.debug(f"{'MPI proc. per dir.:'.ljust(25)} {self.domain_decomposition.nprocs}")
        logger.debug(f"{'use polar splines:'.ljust(25)} {self.polar_splines}")
        logger.debug(f"{'domain on process 0:'.ljust(25)} {self.domain_array[0]}")

    # -----------------------------
    # Input arguments as properties
    # -----------------------------
    @property
    def grid(self) -> TensorProductGrid:
        """The FEEC grid."""
        return self._grid

    @property
    def options(self) -> DerhamOptions:
        """The DerhamOptions object containing the input options for the Derham sequence construction."""
        return self._options

    @property
    def comm(self):
        """MPI communicator."""
        return self._comm

    @property
    def domain(self) -> Domain | None:
        """Mapping from logical unit cube to physical domain (only needed in case of polar splines with polar_splines is True)."""
        return self._domain

    # ------------------
    # Derived properties
    # ------------------
    @property
    def num_elements(self) -> tuple[int, int, int]:
        """List of number of elements (=cells) in each direction."""
        return self._num_elements

    @property
    def degree(self) -> tuple[int, int, int]:
        """List of B-spline degrees in each direction."""
        return self._degree

    @property
    def bcs(
        self,
    ) -> tuple[
        None | tuple[NonTrivialBC, NonTrivialBC],
        None | tuple[NonTrivialBC, NonTrivialBC],
        None | tuple[NonTrivialBC, NonTrivialBC],
    ]:
        """Tuple of boundary conditions in each direction.
        Each entry is either None (periodic) or a tuple with two entries (left and right boundary),
        "dirichlet" or "free" (clamped splines)."""
        return self._bcs

    @property
    def nquads(self) -> tuple[int, int, int]:
        """List of number of Gauss-Legendre quadrature points in each direction (default = degree, leads to exact integration of degree 2p-1 polynomials)."""
        return self._nquads

    @property
    def nquads_proj(self) -> tuple[int, int, int]:
        """List of number of Gauss-Legendre quadrature points in histopolation (default = degree + 1) in each direction."""
        return self._nq_pr

    @property
    def mpi_dims_mask(self) -> tuple[bool, bool, bool]:
        """List of bool indicating which dimensions are decomposed in the MPI domain decomposition."""
        return self._mpi_dims_mask

    @property
    def with_projectors(self) -> bool:
        """True if global commuting projectors are to be assembled."""
        return self._with_projectors

    @property
    def polar_splines(self) -> bool:
        """C^k smoothness at eta_1=0. Is False for standard tensor product splines and True for C^1 polar splines."""
        return self._polar_splines

    @property
    def polar_poloidal_solver(self) -> str:
        """Solver for the poloidal matrices in the 2D x 1D Kronecker solves of polar projections ("schur", "lu" or "ilu")."""
        return self._polar_poloidal_solver

    @property
    def with_local_projectors(self) -> bool:
        """True if local projectors are to be used instead of the default global ones."""
        return self._with_local_projectors

    # -----------------------------------------
    # Derham spaces and operators as properties
    # -----------------------------------------
    @property
    def V0fem(self) -> TensorFemSpace:
        """Psydac's finite element space for 0-forms (scalar H1)."""
        return self._V0fem

    @property
    def V1fem(self) -> VectorFemSpace:
        """Psydac's finite element space for 1-forms (vector Hcurl)."""
        return self._V1fem

    @property
    def V2fem(self) -> VectorFemSpace:
        """Psydac's finite element space for 2-forms (vector Hdiv)."""
        return self._V2fem

    @property
    def V3fem(self) -> TensorFemSpace:
        """Psydac's finite element space for 3-forms (scalar L2)."""
        return self._V3fem

    @property
    def Vvfem(self) -> VectorFemSpace:
        """Psydac's finite element space for vector H1 fields (not part of the proper de Rham sequence, but useful for the projectors and polar extraction operators)."""
        return self._Vvfem

    @property
    def H1_1d_serial(self) -> tuple[SplineSpace, SplineSpace, SplineSpace]:
        """Tuple of 1D H1 spline spaces in each direction (no domain decomposition)."""
        return self._H1_1d_serial

    @property
    def L2_1d_serial(self) -> tuple[SplineSpace, SplineSpace, SplineSpace]:
        """Tuple of 1D L2 spline spaces in each direction (no domain decomposition)."""
        return self._L2_1d_serial

    @property
    def fem_spaces(self) -> dict[str, TensorFemSpace | VectorFemSpace]:
        """Dictionary mapping form names to their corresponding finite element spaces."""
        return {
            "0": self.V0fem,
            "1": self.V1fem,
            "2": self.V2fem,
            "3": self.V3fem,
            "v": self.Vvfem,
            "H1": self.V0fem,
            "Hcurl": self.V1fem,
            "Hdiv": self.V2fem,
            "L2": self.V3fem,
            "H1vec": self.Vvfem,
            "H1_1d_serial": self.H1_1d_serial,
            "L2_1d_serial": self.L2_1d_serial,
        }

    @property
    def V0splines(self) -> SplineAttributes1D:
        """1D spline attributes for the 0-form space (scalar H1)."""
        return self._V0splines

    @property
    def V1splines(self) -> SplineAttributes1D:
        """1D spline attributes for the 1-form space (vector Hcurl)."""
        return self._V1splines

    @property
    def V2splines(self) -> SplineAttributes1D:
        """1D spline attributes for the 2-form space (vector Hdiv)."""
        return self._V2splines

    @property
    def V3splines(self) -> SplineAttributes1D:
        """1D spline attributes for the 3-form space (scalar L2)."""
        return self._V3splines

    @property
    def Vvsplines(self) -> SplineAttributes1D:
        """1D spline attributes for the H1^3 space (not part of the proper de Rham sequence, but useful for the projectors and polar extraction operators)."""
        return self._Vvsplines

    @property
    def H1_1d_serial_splines(self) -> tuple[SplineAttributes1D]:
        """Tuple of 1D spline attributes for the H1_1d_serial spaces in each direction."""
        return self._H1_1d_serial_splines

    @property
    def L2_1d_serial_splines(self) -> tuple[SplineAttributes1D]:
        """Tuple of 1D spline attributes for the L2_1d_serial spaces in each direction."""
        return self._L2_1d_serial_splines

    @property
    def spline_attributes(self) -> dict[str, SplineAttributes1D]:
        """Dictionary mapping form names to their corresponding 1D spline attributes."""
        return {
            "0": self.V0splines,
            "1": self.V1splines,
            "2": self.V2splines,
            "3": self.V3splines,
            "v": self.Vvsplines,
            "H1": self.V0splines,
            "Hcurl": self.V1splines,
            "Hdiv": self.V2splines,
            "L2": self.V3splines,
            "H1vec": self.Vvsplines,
            "H1_1d_eta1": self.H1_1d_serial_splines[0],
            "L2_1d_eta1": self.L2_1d_serial_splines[0],
            "H1_1d_eta2": self.H1_1d_serial_splines[1],
            "L2_1d_eta2": self.L2_1d_serial_splines[1],
            "H1_1d_eta3": self.H1_1d_serial_splines[2],
            "L2_1d_eta3": self.L2_1d_serial_splines[2],
        }

    @property
    def V0(self) -> StencilVectorSpace:
        """Coefficient space for 0-forms (scalar H1)."""
        return self._V0

    @property
    def V1(self) -> BlockVectorSpace:
        """Coefficient space for 1-forms (vector Hcurl)."""
        return self._V1

    @property
    def V2(self) -> BlockVectorSpace:
        """Coefficient space for 2-forms (vector Hdiv)."""
        return self._V2

    @property
    def V3(self) -> StencilVectorSpace:
        """Coefficient space for 3-forms (scalar L2)."""
        return self._V3

    @property
    def Vv(self) -> BlockVectorSpace:
        """Coefficient space for vector fields in H1^3 (not part of the proper de Rham sequence, but useful for the projectors and polar extraction operators)."""
        return self._Vv

    @property
    def coeff_spaces(self) -> dict[str, StencilVectorSpace | BlockVectorSpace]:
        """Dictionary mapping form names to their corresponding coefficient spaces."""
        return {
            "0": self.V0,
            "1": self.V1,
            "2": self.V2,
            "3": self.V3,
            "v": self.Vv,
            "H1": self.V0,
            "Hcurl": self.V1,
            "Hdiv": self.V2,
            "L2": self.V3,
            "H1vec": self.Vv,
        }

    @property
    def V0pol(self) -> StencilVectorSpace | PolarDerhamSpace:
        """Coefficient space for 0-forms (scalar H1) for polar splines."""
        return self._V0pol

    @property
    def V1pol(self) -> BlockVectorSpace | PolarDerhamSpace:
        """Coefficient space for 1-forms (vector Hcurl) for polar splines."""
        return self._V1pol

    @property
    def V2pol(self) -> BlockVectorSpace | PolarDerhamSpace:
        """Coefficient space for 2-forms (vector Hdiv) for polar splines."""
        return self._V2pol

    @property
    def V3pol(self) -> StencilVectorSpace | PolarDerhamSpace:
        """Coefficient space for 3-forms (scalar L2) for polar splines."""
        return self._V3pol

    @property
    def Vvpol(self) -> BlockVectorSpace | PolarDerhamSpace:
        """Coefficient space for vector fields in H1^3 for polar splines (not part of the proper de Rham sequence, but useful for the projectors and polar extraction operators)."""
        return self._Vvpol

    @property
    def polar_coeff_spaces(self) -> dict[str, StencilVectorSpace | BlockVectorSpace | PolarDerhamSpace]:
        """Dictionary mapping form names to their corresponding coefficient spaces for polar splines."""
        return {
            "0": self.V0pol,
            "1": self.V1pol,
            "2": self.V2pol,
            "3": self.V3pol,
            "v": self.Vvpol,
            "H1": self.V0pol,
            "Hcurl": self.V1pol,
            "Hdiv": self.V2pol,
            "L2": self.V3pol,
            "H1vec": self.Vvpol,
        }

    @property
    def ck_blocks(self) -> PolarExtractionBlocksC1 | None:
        """Polar extraction blocks for C1 polar splines. Is None if polar_splines is False (standard tensor product splines)."""
        return self._ck_blocks

    @property
    def space_to_form(self) -> dict[str, str]:
        """Dictionary mapping space names to form names. The form names are "0", "1", "2", "3" for the proper de Rham sequence, and "v" for the H1^3 space."""
        return {
            "H1": "0",
            "Hcurl": "1",
            "Hdiv": "2",
            "L2": "3",
            "H1vec": "v",
        }

    @property
    def grad(self):
        """Discrete gradient H1 -> Hcurl."""
        return self._grad

    @property
    def curl(self):
        """Discrete curl Hcurl -> Hdiv."""
        return self._curl

    @property
    def div(self):
        """Discrete divergence Hdiv -> L2."""
        return self._div

    @property
    def P0(self) -> CommutingProjector | CommutingProjectorLocal:
        """Commuting projector to 0-forms (interpolation).
        If self.with_local_projectors is True, the local projector is chosen."""
        return self._P0

    @property
    def P1(self) -> CommutingProjector | CommutingProjectorLocal:
        """Commuting projector to 1-forms (interpolation and histopolation).
        If self.with_local_projectors is True, the local projector is chosen."""
        return self._P1

    @property
    def P2(self) -> CommutingProjector | CommutingProjectorLocal:
        """Commuting projector to 2-forms (interpolation and histopolation).
        If self.with_local_projectors is True, the local projector is chosen."""
        return self._P2

    @property
    def P3(self) -> CommutingProjector | CommutingProjectorLocal:
        """Commuting projector to 3-forms (histopolation).
        If self.with_local_projectors is True, the local projector is chosen."""
        return self._P3

    @property
    def Pv(self) -> CommutingProjector | CommutingProjectorLocal:
        """Commuting projector to H1^3 space (interpolation).
        If self.with_local_projectors is True, the local projector is chosen."""
        return self._Pv

    @property
    def projectors(self) -> dict[str, CommutingProjector | CommutingProjectorLocal]:
        """Dictionary mapping form names to their corresponding projectors. The form names are "0", "1", "2", "3" for the proper de Rham sequence, and "v" for the H1^3 space."""
        return {
            "0": self.P0,
            "1": self.P1,
            "2": self.P2,
            "3": self.P3,
            "v": self.Pv,
            "H1": self.P0,
            "Hcurl": self.P1,
            "Hdiv": self.P2,
            "L2": self.P3,
            "H1vec": self.Pv,
        }

    @property
    def P0glob(self):
        """Global version of the commuting projector to 0-forms (interpolation). Only available if self.with_local_projectors is True."""
        return self._P0glob

    @property
    def P1glob(self):
        """Global version of the commuting projector to 1-forms (interpolation and histopolation). Only available if self.with_local_projectors is True."""
        return self._P1glob

    @property
    def P2glob(self):
        """Global version of the commuting projector to 2-forms (interpolation and histopolation). Only available if self.with_local_projectors is True."""
        return self._P2glob

    @property
    def P3glob(self):
        """Global version of the commuting projector to 3-forms (histopolation). Only available if self.with_local_projectors is True."""
        return self._P3glob

    @property
    def Pvglob(self):
        """Global version of the commuting projector to H1^3 space (interpolation). Only available if self.with_local_projectors is True."""
        return self._Pvglob

    @property
    def projectors_global(self):
        """Dictionary mapping form names to their corresponding global projectors. The form names are "0", "1", "2", "3" for the proper de Rham sequence, and "v" for the H1^3 space. Only available if self.with_local_projectors is True."""
        return {
            "0": self.P0glob,
            "1": self.P1glob,
            "2": self.P2glob,
            "3": self.P3glob,
            "v": self.Pvglob,
            "H1": self.P0glob,
            "Hcurl": self.P1glob,
            "Hdiv": self.P2glob,
            "L2": self.P3glob,
            "H1vec": self.Pvglob,
        }

    @property
    def P0loc(self):
        """Local version of the commuting projector to 0-forms (interpolation). Only available if self.with_local_projectors is True."""
        return self._P0loc

    @property
    def P1loc(self):
        """Local version of the commuting projector to 1-forms (interpolation and histopolation). Only available if self.with_local_projectors is True."""
        return self._P1loc

    @property
    def P2loc(self):
        """Local version of the commuting projector to 2-forms (interpolation and histopolation). Only available if self.with_local_projectors is True."""
        return self._P2loc

    @property
    def P3loc(self):
        """Local version of the commuting projector to 3-forms (histopolation). Only available if self.with_local_projectors is True."""
        return self._P3loc

    @property
    def Pvloc(self):
        """Local version of the commuting projector to H1^3 space (interpolation). Only available if self.with_local_projectors is True."""
        return self._Pvloc

    @property
    def projectors_local(self):
        """Dictionary mapping form names to their corresponding local projectors. The form names are "0", "1", "2", "3" for the proper de Rham sequence, and "v" for the H1^3 space. Only available if self.with_local_projectors is True."""
        return {
            "0": self.P0loc,
            "1": self.P1loc,
            "2": self.P2loc,
            "3": self.P3loc,
            "v": self.Pvloc,
            "H1": self.P0loc,
            "Hcurl": self.P1loc,
            "Hdiv": self.P2loc,
            "L2": self.P3loc,
            "H1vec": self.Pvloc,
        }

    # ---------------------------------------
    # Spline space's attributes as properties
    # ---------------------------------------
    @property
    def spl_kind(self) -> tuple[bool]:
        """Tuple of bool indicating the kind of spline in each direction (True=periodic, False=clamped)."""
        return self._spl_kind

    @property
    def dirichlet_bc(self) -> tuple[tuple[bool, bool]]:
        """Tuple of tuples indicating whether homogeneous Dirichlet boundary conditions are applied at left and right boundary in each direction."""
        return self._dirichlet_bc

    @property
    def breaks(self):
        """List of break points (=cell interfaces) in each direction."""
        return self._breaks

    @property
    def indN(self):
        """List of 2d arrays holding global spline indices (N) in each element in the three directions."""
        return self._indN

    @property
    def indD(self):
        """List of 2d arrays holding global spline indices (D) in each element in the three directions."""
        return self._indD

    @property
    def domain_decomposition(self):
        """Psydac's domain decomposition object (same for all vector spaces!)."""
        return self._domain_decomposition

    @property
    def domain_array(self):
        """
        A 2d array[float] of shape (comm.Get_size(), 9). The row index denotes the process number and
        for n=0,1,2:

            * domain_array[i, 3*n + 0] holds the LEFT domain boundary of process i in direction eta_(n+1).
            * domain_array[i, 3*n + 1] holds the RIGHT domain boundary of process i in direction eta_(n+1).
            * domain_array[i, 3*n + 2] holds the number of cells of process i in direction eta_(n+1).
        """
        return self._domain_array

    @property
    def breaks_loc(self):
        """
        The domain local to this process.
        """
        return self._breaks_loc

    @property
    def index_array(self):
        """
        A 2d array[int] of shape (comm.Get_size(), 6). The row index denotes the process number and
        for n=0,1,2:

            * arr[i, 2*n + 0] holds the global start index of cells of process i in direction eta_(n+1).
            * arr[i, 2*n + 1] holds the global end index of cells of process i in direction eta_(n+1).
        """
        return self._index_array

    @property
    def index_array_N(self):
        """
        A 2d array[int] of shape (comm.Get_size(), 6). The row index denotes the process number and
        for n=0,1,2:

            * arr[i, 2*n + 0] holds the global start index of B-splines (N) of process i in direction eta_(n+1).
            * arr[i, 2*n + 1] holds the global end index of B-splines (N) of process i in direction eta_(n+1).
        """
        return self._index_array_N

    @property
    def index_array_D(self):
        """
        A 2d array[int] of shape (comm.Get_size(), 6). The row index denotes the process number
        and for n=0,1,2:

            * arr[i, 2*n + 0] holds the global start index of M-splines (D) of process i in direction eta_(n+1).
            * arr[i, 2*n + 1] holds the global end index of M-splines (D) of process i in direction eta_(n+1).
        """
        return self._index_array_D

    @property
    def neighbours(self):
        """
        A 3d array[int] with shape (3,3,3). It contains the 26 neighbouring process ids (rank).
        This is done in terms of N-spline start/end indices. The i-th index indicates direction eta_(i+1).
        0 is a left neighbour, 1 is the same plane as the current process, 2 is a right neighbour.
        For more detail see _get_neighbours().
        """
        return self._neighbours

    @property
    def extraction_ops(self):
        """Dictionary holding basis extraction operators, either IdentityOperator or PolarExtractionOperator."""
        return self._extraction_ops

    @property
    def dofs_extraction_ops(self):
        """Dictionary holding dof extraction operators for commuting projectors, either IdentityOperator or PolarExtractionOperator."""
        return self._dofs_extraction_ops

    @property
    def boundary_ops(self):
        """Dictionary holding essential boundary operators (BoundaryOperator) OR IdentityOperators."""
        return self._boundary_ops

    @property
    def grad_bcfree(self):
        """Discrete gradient Vh0_pol (H1) -> Vh1_pol (Hcurl) w/o boundary operator."""
        return self._grad_bcfree

    @property
    def curl_bcfree(self):
        """Discrete curl Vh1_pol (Hcurl) -> Vh2_pol (Hdiv) w/o boundary operator."""
        return self._curl_bcfree

    @property
    def div_bcfree(self):
        """Discrete divergence Vh2_pol (Hdiv) -> Vh3_pol (L2) w/o boundary operator."""
        return self._div_bcfree

    @property
    def grad_tp(self):
        """Discrete gradient on the tensor-product spaces (no polar splines, no boundary operator)."""
        return self._grad_tp

    @property
    def curl_tp(self):
        """Discrete curl on the tensor-product spaces (no polar splines, no boundary operator)."""
        return self._curl_tp

    @property
    def div_tp(self):
        """Discrete divergence on the tensor-product spaces (no polar splines, no boundary operator)."""
        return self._div_tp

    @property
    def args_derham(self) -> DerhamArguments | CudaDerhamArguments:
        """Mandatory pusher kernel arguments for the backend used at initialization."""
        return self._args_derham

    def kernels(self) -> tuple:
        """The kernels called on the data of this complex.

        The spline evaluation kernels of :class:`SplineFunction` (at markers, on meshgrids and on
        sparse meshgrids) and the feectools kernels of the 3D stencil data (matrix-vector product,
        transpose, inner product, axpy), which the FEEC operators and solvers call. Used by
        :meth:`~struphy.simulation.sim.Simulation.compile_cuda_kernels`.
        """
        return (
            eval_spline_mpi_markers,
            eval_spline_mpi_matrix,
            eval_spline_mpi_sparse_meshgrid,
            stencil_dot_3d,
            stencil_transpose_3d,
            stencil_inner_3d,
            stencil_axpy_3d,
        )

    # --------------------------
    #      methods:
    # --------------------------
    def to_dict(self) -> dict:
        """Serialize the Derham configuration to a dictionary.
        The MPI communicator is not serialized and set to None.
        """
        return {
            "grid": self.grid.to_dict(),
            "options": self.options.to_dict(),
            "domain": self.domain.to_dict() if self.domain is not None else None,
        }

    @classmethod
    def from_dict(cls, dct, comm: MPI.Intracomm = None) -> "Derham":
        """Deserialize a Derham configuration from a dictionary.
        The MPI communicator is set to None.
        """

        return cls(
            grid=TensorProductGrid.from_dict(dct["grid"]),
            options=DerhamOptions.from_dict(dct["options"]),
            comm=comm,
            domain=Domain.from_dict(dct["domain"]) if dct["domain"] is not None else None,
        )

    def init_derham(
        self,
        num_elements: tuple[int, int, int],
        degree: tuple[int, int, int],
        spl_kind: tuple[bool, bool, bool],
        comm=None,
        mpi_dims_mask: tuple[bool, bool, bool] = None,
        use_feectools: bool = True,
        domain_decomposition: DomainDecomposition | None = None,
    ) -> DiscreteDerham:
        """Return a discrete Derham complex. Allows for the use of tiny-feectools.

        Parameters
        ----------
        num_elements : tuple[int, int, int]
            Number of elements in each direction.

        degree : tuple[int, int, int]
            Spline degree in each direction.

        spl_kind : tuple[bool, bool, bool]
            Kind of spline in each direction (True=periodic, False=clamped).

        comm : mpi4py.MPI.Intracomm
            MPI communicator (within a clone if domain cloning is used, otherwise MPI.COMM_WORLD)

        mpi_dims_mask: tuple[bool, bool, bool]
            True if the dimension is to be used in the domain decomposition (=default for each dimension).
            If mpi_dims_mask[i]=False, the i-th dimension will not be decomposed.

        use_feectools: bool
            Use slimmed-down fork `feectools` of Psydac.

        domain_decomposition : DomainDecomposition, optional
            Prescribed decomposition of the elements; if None, it is computed from ``comm`` and ``mpi_dims_mask``.
        """

        if use_feectools:
            if domain_decomposition is None:
                self._domain_decomposition = DomainDecomposition(
                    num_elements, spl_kind, comm=comm, mpi_dims_mask=mpi_dims_mask
                )
            else:
                assert tuple(domain_decomposition.ncells) == tuple(num_elements), (
                    f"{domain_decomposition.ncells = } does not match {num_elements = }."
                )
                assert tuple(domain_decomposition.periods) == tuple(spl_kind), (
                    f"{domain_decomposition.periods = } does not match {spl_kind = }."
                )
                if domain_decomposition.comm is not None and comm is not None:
                    # (comm is None in the decomposition when feectools runs serially)
                    assert domain_decomposition.comm == comm, (
                        "domain_decomposition must be built on the Derham communicator."
                    )
                self._domain_decomposition = domain_decomposition

            _derham = self._discretize_derham(
                num_elements,
                degree,
                spl_kind,
                self.domain_decomposition,
            )

        else:
            import psydac
            from psydac.api.discretization import discretize
            from sympde.topology import Cube
            from sympde.topology import Derham as Derham_psy

            # Psydac symbolic logical domain (unit cube)
            self._domain_log = Cube(
                "C",
                bounds1=(0, 1),
                bounds2=(0, 1),
                bounds3=(0, 1),
            )

            # Psydac symbolic Derham
            self._derham_symb = Derham_psy(self._domain_log)

            # discrete logical domain : the parallelism is initiated here.
            self._domain_log_h = discretize(
                self._domain_log,
                ncells=num_elements,
                comm=comm,
                periodic=spl_kind,
                mpi_dims_mask=mpi_dims_mask,
            )

            # Psydac discrete de Rham, projectors and derivatives
            _derham = discretize(
                self._derham_symb,
                self._domain_log_h,
                degree=degree,
            )  # , nquads=self.nquads) # nquads can no longer be passed to a call to discretize on a FemSpace #403

        return _derham

    def create_spline_function(
        self,
        name: str,
        space_id: LiteralOptions.OptsFEECSpace,
        coeffs: StencilVector | BlockVector = None,
        backgrounds: FieldsBackground | list = None,
        perturbations: Perturbation | list = None,
        domain: Domain = None,
        equil: FluidEquilibrium = None,
        projection: LiteralOptions.OptsInitProjection = "commuting",
    ):
        r"""Create a callable spline function (:class:`SplineFunction`)

        .. math::

            S_h(\boldsymbol \eta) = \sum_{ijk} s_{ijk}\, \Lambda^\alpha_{ijk}(\boldsymbol \eta)

        of the coefficients :math:`s_{ijk}` (``coeffs``) in the space ``space_id`` with the basis functions
        :math:`\Lambda^\alpha_{ijk}` (component-wise for the vector-valued spaces).

        Parameters
        ----------
        name : str
            Field's key to be used for instance when saving to hdf5 file.

        space_id : str
            Space identifier for the field ("H1", "Hcurl", "Hdiv", "L2" or "H1vec").

        coeffs : StencilVector | BlockVector
            The spline coefficients.

        backgrounds : FieldsBackground | list
            For the initial condition.

        perturbations : Perturbation | list
            For the initial condition.

        domain : Domain
            Mapping for pullback/transform of initial condition.

        equil : FLuidEquilibrium
            Fluid background used for inital condition.

        projection : str
            Projection of the initial condition into the spline space: "commuting" (the commuting
            projector, default) or "L2" (the L2-orthogonal projection).
        """
        return SplineFunction(
            name,
            space_id,
            self,
            coeffs,
            backgrounds=backgrounds,
            perturbations=perturbations,
            domain=domain,
            equil=equil,
            projection=projection,
        )

    def prepare_eval_tp_fixed(self, grids_1d, derivatives: bool = False):
        """Obtain knot span indices and spline basis functions evaluated at tensor product grid.

        Parameters
        ----------
        grids_1d : 3-list of 1d arrays
            Points of the tensor product grid.

        derivatives : bool
            Whether to also return the first derivatives of the basis functions.

        Returns
        -------
        spans : 3-tuple of 2d int arrays
            Knot span indices in each direction in format (n, nq).

        bns : 3-tuple of 3d float arrays
            Values of degree + 1 non-zero B-Splines at quadrature points in format (n, nq, basis).

        bds : 3-tuple of 3d float arrays
            Values of degree non-zero D-Splines at quadrature points in format (n, nq, basis).

        dbns : 3-tuple of 3d float arrays
            First derivatives of the B-Splines, in the format of ``bns`` (only with ``derivatives=True``).

        dbds : 3-tuple of 3d float arrays
            First derivatives of the D-Splines, in the format of ``bds`` (only with ``derivatives=True``).
        """

        # spline degree and knot vectors must come from N-spline spaces (V0 space)
        out = [[], [], [], [], []] if derivatives else [[], [], []]

        for etas, space_1d, end in zip(grids_1d, self.V0fem.spaces, self.V0.ends):
            res = self._get_span_and_basis_for_eval_mpi(
                etas,
                space_1d,
                end,
                derivatives=derivatives,
            )
            for lst, arr in zip(out, res):
                lst += [arr]

        return tuple(tuple(lst) for lst in out)

    # --------------------------
    #      private methods:
    # --------------------------
    def _discretize_derham(
        self,
        num_elements: tuple[int, int, int],
        degree: tuple[int, int, int],
        spl_kind: tuple[bool, bool, bool],
        ddm: DomainDecomposition,
    ) -> DiscreteDerham:
        """Call routines copied and simplified from feectools.

        Parameters
        ----------
        num_elements : list[int]
            Number of elements in each direction.

        degree : list[int]
            Spline degree in each direction.

        spl_kind : list[bool]
            Kind of spline in each direction (True=periodic, False=clamped).

        ddm : DomainDecomposition
            Psaydac domain decomposition object.
        """
        ldim = 3
        bases = ["B"] + ldim * ["M"]
        derham_spaces = ["H1", "Hcurl", "Hdiv", "L2"]

        spaces = [
            self._discretize_space(
                V,
                basis,
                num_elements,
                degree,
                spl_kind,
                ddm,
            )
            for V, basis in zip(derham_spaces, bases)
        ]

        return DiscreteDerham(*spaces)

    def _discretize_space(
        self,
        V: str,
        basis: str,
        num_elements: tuple[int, int, int],
        degree: tuple[int, int, int],
        spl_kind: tuple[bool, bool, bool],
        ddm: DomainDecomposition,
    ) -> TensorFemSpace | VectorFemSpace:
        """
        This function creates discrete Derham spaces over the 3D unit cube (copied partly from psydac).

        Parameters
        ----------
        V : str
            H1, Hcurl, Hdiv or L2 (at the moment).

        basis: str
            Either 'B' (B-splines) or 'M' (D-splines).

        num_elements : tuple[int, int, int]
            Number of elements in each direction.

        degree : tuple[int, int, int]
            Spline degree in each direction.

        spl_kind : tuple[bool, bool, bool]
            Kind of spline in each direction (True=periodic, False=clamped).

        ddm : DomainDecomposition
            Psaydac domain decomposition object.

        For more details see:

        [1] : A. Buffa, J. Rivas, G. Sangalli, and R.G. Vazquez. Isogeometric
        Discrete Differential Forms in Three Dimensions. SIAM J. Numer. Anal.,
        49:818-844, 2011. DOI:10.1137/100786708. (Section 4.1)

        [2] : A. Buffa, C. de Falco, and G. Sangalli. IsoGeometric Analysis:
        Stable elements for the 2D Stokes equation. Int. J. Numer. Meth. Fluids,
        65:1407-1422, 2011. DOI:10.1002/fld.2337. (Section 3)

        [3] : A. Bressan, and G. Sangalli. Isogeometric discretizations of the
        Stokes problem: stability analysis by the macroelement technique. IMA J.
        Numer. Anal., 33(2):629-651, 2013. DOI:10.1093/imanum/drr056.

        Returns
        -------
        Vh : TensorFemSpace | VectorFemSpace
            The discrete FEM space.
        """

        ncells = num_elements
        periodic = spl_kind
        degree_i = degree
        multiplicity_i = (1, 1, 1)

        # unit cube
        min_coords = (0.0, 0.0, 0.0)
        max_coords = (1.0, 1.0, 1.0)

        assert (
            len(ncells) == len(periodic) == len(degree_i) == len(multiplicity_i) == len(min_coords) == len(max_coords)
        )

        # Create uniform grid
        grids = [np.linspace(xmin, xmax, num=ne + 1) for xmin, xmax, ne in zip(min_coords, max_coords, ncells)]

        # Create 1D finite element spaces and precompute quadrature data
        spaces_1d = [
            SplineSpace(degree, multiplicity=m, grid=grid, periodic=P)
            for degree, m, grid, P in zip(degree_i, multiplicity_i, grids, periodic)
        ]

        carts = create_cart([ddm], [spaces_1d])

        Vh = TensorFemSpace(ddm, *spaces_1d, cart=carts[0])

        if V == "H1":
            Wh = Vh
        elif V == "Hcurl":
            spaces = [
                Vh.reduce_degree(axes=[0], multiplicity=Vh.multiplicity[0:1], basis=basis),
                Vh.reduce_degree(axes=[1], multiplicity=Vh.multiplicity[1:2], basis=basis),
                Vh.reduce_degree(axes=[2], multiplicity=Vh.multiplicity[2:], basis=basis),
            ]
            Wh = VectorFemSpace(*spaces)
        elif V == "Hdiv":
            spaces = [
                Vh.reduce_degree(axes=[1, 2], multiplicity=Vh.multiplicity[1:], basis=basis),
                Vh.reduce_degree(axes=[0, 2], multiplicity=[Vh.multiplicity[0], Vh.multiplicity[2]], basis=basis),
                Vh.reduce_degree(axes=[0, 1], multiplicity=Vh.multiplicity[:2], basis=basis),
            ]
            Wh = VectorFemSpace(*spaces)
        elif V == "L2":
            Wh = Vh.reduce_degree(axes=[0, 1, 2], multiplicity=Vh.multiplicity, basis=basis)
        else:
            raise ValueError(f"V must be one of H1, Hcurl, Hdiv or L2, but is {V =}.")

        Wh.symbolic_space = V
        for key in Wh._refined_space:
            Wh.get_refined_space(key).symbolic_space = V

        return Wh

    def _assemble_polar_extraction_operators(
        self,
    ) -> tuple[StencilVectorSpace | BlockVectorSpace | PolarDerhamSpace, ...]:
        Vh_pol = []
        self._extraction_ops = {}
        self._dofs_extraction_ops = {}

        # If we are dealing with local projection operators we must compute the weight w^i_j for interpolation, and from them the weights
        # wh^i_j for histopolation. They can be computed using the quasi-interpolation points for all spatial directions.
        # Fortunately we already have access to them in the form of self.V0splines.proj_loc_grid_pts[0].
        if self.with_local_projectors:
            # Allways call get_weights_local_projector with the grid points and discrete vector space of 0-forms
            # The weights are host data on every backend (CommutingProjectorLocal copies them to the device).
            with xp.use_backend("numpy"):
                self._wij, self._whij = get_weights_local_projector(
                    self.V0splines.proj_loc_grid_pts[0],
                    self.V0fem,
                )

        for i, (sp_id, sp_form) in enumerate(self.space_to_form.items()):
            vec_space = self.coeff_spaces[sp_form]
            # ------ Extraction operators ------
            # tensor product case
            if not self.polar_splines:
                pol_space = self.coeff_spaces[sp_form]

                self._extraction_ops[sp_form] = IdentityOperator(pol_space)
                self._dofs_extraction_ops[sp_form] = IdentityOperator(
                    pol_space,
                )

            # C^1 polar spline case
            else:
                pol_space = PolarDerhamSpace(self, sp_id)

                self._extraction_ops[sp_form] = PolarExtractionOperator(
                    vec_space,
                    pol_space,
                    self.ck_blocks.e_ten_to_pol[sp_form],
                )

                self._dofs_extraction_ops[sp_form] = PolarExtractionOperator(
                    vec_space,
                    pol_space,
                    self.ck_blocks.p_ten_to_pol[sp_form],
                    self.ck_blocks.p_ten_to_ten[sp_form],
                )

            # We also store the operators under the key of the space id, for easier access
            self._extraction_ops[sp_id] = self._extraction_ops[sp_form]
            self._dofs_extraction_ops[sp_id] = self._dofs_extraction_ops[sp_form]
            Vh_pol.append(pol_space)

        return tuple(Vh_pol)

    def _assemble_projectors(self, *projectors: GlobalGeometricProjector) -> tuple[CommutingProjector, ...]:
        tmp = []
        for (sp_id, sp_form), projector in zip(self.space_to_form.items(), projectors):
            tmp.append(
                CommutingProjector(
                    projector,
                    dofs_extraction_op=self._dofs_extraction_ops[sp_form],
                    base_extraction_op=self._extraction_ops[sp_form],
                    boundary_op=self.boundary_ops[sp_form],
                    poloidal_solver=self.polar_poloidal_solver,
                )
            )
        return tuple(tmp)

    def _assemble_local_projectors(self) -> tuple[CommutingProjectorLocal, ...]:
        tmp = []
        for sp_id, sp_form in self.space_to_form.items():
            fem_space = self.fem_spaces[sp_form]
            # We also need the FEM spline space that contains B-splines in all three directions
            fem_space_B = self.V0fem
            # As well as the FEM spline space that contains D-splines in all three directions.
            fem_space_D = self.V3fem
            tmp.append(
                CommutingProjectorLocal(
                    sp_id,
                    sp_form,
                    fem_space,
                    self.spline_attributes[sp_form].proj_loc_grid_pts,
                    self.spline_attributes[sp_form].proj_loc_grid_wts,
                    self._wij,
                    self._whij,
                    fem_space_B,
                    fem_space_D,
                )
            )
        return tuple(tmp)

    def _get_domain_array(self):
        """
        Uses mpi.Allgather to distribute information on domain decomposition to all processes.

        Returns
        -------
        dom_arr : xp.ndarray
            A 2d array of shape (#MPI processes, 9). The row index denotes the process rank. The columns are for n=0,1,2:
                - arr[i, 3*n + 0] holds the LEFT domain boundary of process i in direction eta_(n+1).
                - arr[i, 3*n + 1] holds the RIGHT domain boundary of process i in direction eta_(n+1).
                - arr[i, 3*n + 2] holds the number of cells of process i in direction eta_(n+1).
        """

        # MPI info
        if self.comm:
            nproc = self.comm.Get_size()
        else:
            nproc = 1

        # send buffer (MPI buffers are host arrays on every array backend)
        dom_arr_loc = np.zeros(9, dtype=float)

        # main array (receive buffers)
        dom_arr = np.zeros(nproc * 9, dtype=float)

        # Get global starts and ends of domain decomposition
        gl_s = self.domain_decomposition.starts
        gl_e = self.domain_decomposition.ends

        # fill local domain array
        for n, (el_sta, el_end, brks) in enumerate(zip(gl_s, gl_e, self.breaks)):
            dom_arr_loc[3 * n + 0] = brks[el_sta + 0]
            dom_arr_loc[3 * n + 1] = brks[el_end + 1]
            dom_arr_loc[3 * n + 2] = el_end - el_sta + 1

        # distribute
        if not isinstance(self.comm, (SerialComm, type(None))):
            self.comm.Allgather(dom_arr_loc, dom_arr)
        else:
            dom_arr[:] = dom_arr_loc

        return xp.asarray(dom_arr.reshape(nproc, 9))

    def _get_index_array(self, decomposition):
        """
        Uses mpi.Allgather to distribute information on domain/cart decomposition to all processes.

        Parameters
        ----------
        decomposition : DomainDecomposition | CartDecomposition
            Psydac's domain or cart decomposition object. The former is the same for all spaces, the latter different.

        Returns
        -------
        ind_arr : xp.ndarray
            A 2d array of shape (#MPI processes, 6). The row index denotes the process rank. The columns are for n=0,1,2:
                - arr[i, 2*n + 0] holds the global start index process i in direction eta_(n+1).
                - arr[i, 2*n + 1] holds the global end index of process i in direction eta_(n+1).
        """

        # MPI info
        if not isinstance(self.comm, (SerialComm, type(None))):
            nproc = self.comm.Get_size()
        else:
            nproc = 1

        # send buffer (MPI buffers are host arrays on every array backend)
        ind_arr_loc = np.zeros(6, dtype=int)

        # main array (receive buffers)
        ind_arr = np.zeros(nproc * 6, dtype=int)

        # Get global starts and ends of cart OR domain decomposition
        gl_s = decomposition.starts
        gl_e = decomposition.ends

        # fill local domain array
        for n, (sta, end) in enumerate(zip(gl_s, gl_e)):
            ind_arr_loc[2 * n + 0] = sta
            ind_arr_loc[2 * n + 1] = end

        # distribute
        if not isinstance(self.comm, (SerialComm, type(None))):
            self.comm.Allgather(ind_arr_loc, ind_arr)
        else:
            ind_arr[:] = ind_arr_loc

        return xp.asarray(ind_arr.reshape(nproc, 6))

    def _get_neighbours(self):
        """
        For each mpi process, compute the 26 neighbouring processes (3x3x3 cube except the most inner element).
        This is done in terms of domain decomposition start/end indices.

        For fixed eta1-index k, eta2 as row index, eta3 as column index, we have:

                    |         |
            (k,0,0) | (k,0,1) | (k,0,2)
                    |         |
            ---------------------------
                    |         |
            (k,1,0) | (k,1,1) | (k,1,2)
                    |         |
            ---------------------------
                    |         |
            (k,2,0) | (k,2,1) | (k,2,2)
                    |         |

        The element is the rank number (can also be itself) and -1 if there is no neighbour.
        The element with index (1,1,1) (center of the cube) is always -1.

        Returns
        -------
        neighbours : xp.ndarray
            A 3d array of shape (3,3,3).
            The i-th axis is the direction eta_(i+1). Neighbours along the faces have index with two 1s,
            neighbours along the edges only have one 1, neighbours along the edges have no 1 in the index.
        """

        neighs = np.empty((3, 3, 3), dtype=int)

        for i in range(3):
            for j in range(3):
                for k in range(3):
                    comp = [i, j, k]
                    ind = tuple(comp)
                    neighs[ind] = self._get_neighbour_one_component(comp)

        return xp.asarray(neighs)

    def _get_neighbour_one_component(self, comp):
        """
        Computes the process id of a neighbour in direction of comp (c.f. _neighbours).

        Parameters
        ----------
        comp : list
            list with 3 entries.

        Returns
        -------
        neigh_id : int
            ID of neighbouring process.
        """
        assert len(comp) == 3

        # get space info
        ncells = self.domain_decomposition.ncells
        kinds = self.domain_decomposition.periods

        # global starts and end cell indices of process
        gl_s = self.domain_decomposition.starts
        gl_e = self.domain_decomposition.ends

        # get communicator info
        rank = self.domain_decomposition.rank
        size = self.domain_decomposition.size

        neigh_id = -1

        # central component is always the process itself
        if comp == [1, 1, 1]:
            return neigh_id

        # computed on the host: the start/end indices below are an object array (with None entries)
        comp = np.array(comp)
        kinds = np.array(kinds)

        # if only one process: check if comp is neighbour in non-peridic directions, if this is not the case then return the rank as neighbour id
        if size == 1:
            if (comp[~kinds] == 1).all():
                return rank

        # multiple processes
        else:
            # initialize array which will be compared to the rows of index_array:
            # elements with index 2n are the starts and 2n + 1 are the ends.

            neigh_inds = [None] * 6
            index_array = xp.to_numpy(self.index_array)

            # in each direction find start/end index for neighbour
            for k, co in enumerate(comp):
                if co == 1:
                    neigh_inds[2 * k + 0] = index_array[rank, 2 * k + 0]
                    neigh_inds[2 * k + 1] = index_array[rank, 2 * k + 1]

                elif co == 0:
                    neigh_inds[2 * k + 1] = gl_s[k] - 1
                    if kinds[k]:
                        neigh_inds[2 * k + 1] %= ncells[k]

                elif co == 2:
                    neigh_inds[2 * k] = gl_e[k] + 1
                    if kinds[k]:
                        neigh_inds[2 * k] %= ncells[k]

                else:
                    raise ValueError(
                        "Wrong value for component; must be 0 or 1 or 2 !",
                    )

            neigh_inds = np.array(neigh_inds)

            # only use indices where information is present to find the neighbours rank
            inds = np.where(np.not_equal(neigh_inds, None))

            # find ranks (row index of domain_array) which agree in start/end indices
            index_temp = np.squeeze(index_array[:, inds])
            unique_ranks = np.where(
                np.equal(index_temp, neigh_inds[inds]).all(1),
            )[0]

            # if any row satisfies condition, return its index (=rank of neighbour)
            if len(unique_ranks) != 0:
                neigh_id = unique_ranks[0]

        return neigh_id

    def _get_span_and_basis_for_eval_mpi(self, etas, Nspace, end, derivatives: bool = False):
        """Compute

        the knot span index,
        pn + 1 values of N-splines,
        pn values of D-splines,
        (with ``derivatives=True``) their first derivatives,

        at each point in etas.

        Parameters
        ----------
        etas : xp.array
            1d array of evaluation points (ascending).

        Nspace : SplineSpace
            Psydac object, must be a 1d N-spline space.

        end : int
            End coeff index on current process for N-spline space.

        derivatives : bool
            Whether to also return the first derivatives of the N- and D-splines.

        Returns
        -------
        spans : xp.array
            1d array of knot span indices.

        bn : xp.array
            2d array of pn + 1 values of N-splines indexed by (eta, spline value).

        bd : xp.array
            2d array of pn values of D-splines indexed by (eta, spline value).

        dbn : xp.array
            2d array of the first derivatives of the N-splines, as ``bn`` (only with ``derivatives=True``).

        dbd : xp.array
            2d array of the first derivatives of the D-splines, as ``bd`` (only with ``derivatives=True``).
        """

        from struphy.bsplines import bsplines_kernels

        # Extract knot vectors, degree and kind of basis
        Tn = xp.to_numpy(Nspace.knots)
        pn = Nspace.degree

        # setup: computed point by point with the pyccel helpers on the host, then copied to the active backend once
        etas = xp.to_numpy(etas)
        spans = np.zeros(etas.size, dtype=int)
        bns = np.zeros((etas.size, pn + 1), dtype=float)
        bds = np.zeros((etas.size, pn), dtype=float)
        bn = np.zeros(pn + 1, dtype=float)
        bd = np.zeros(pn, dtype=float)
        if derivatives:
            dbns = np.zeros((etas.size, pn + 1), dtype=float)
            dbds = np.zeros((etas.size, pn), dtype=float)
            bn_tmp = np.zeros(pn + 1, dtype=float)
            dbn = np.zeros(pn + 1, dtype=float)
            dbd = np.zeros(pn, dtype=float)
            left = np.zeros(max(pn, 1), dtype=float)
            right = np.zeros(max(pn, 1), dtype=float)

        for n in range(etas.size):
            # avoid 1. --> 0. for clamped interpolation
            eta = etas[n] % (1.0 + 1e-14)
            span = bsplines_kernels.find_span(Tn, pn, eta)
            bsplines_kernels.b_d_splines_slim(Tn, pn, eta, span, bn, bd)
            if derivatives:
                if pn >= 1:
                    bsplines_kernels.b_der_splines_slim(Tn, pn, eta, span, bn_tmp, dbn)
                    dbns[n] = dbn
                if pn >= 2:
                    # D-splines: B-splines of degree pn - 1, scaled as in bsplines_kernels.b_d_splines_slim
                    bsplines_kernels.basis_funs_1st_der(Tn, pn - 1, eta, span, left, right, dbd)
                    for il in range(pn):
                        dbd[pn - 1 - il] *= pn / (Tn[span - il + pn] - Tn[span - il])
                    dbds[n] = dbd
            # correct span for mpi spline eval
            if span > end + pn + 1:
                span -= Nspace.nbasis
            spans[n] = span
            bns[n] = bn
            bds[n] = bd

        if derivatives:
            return (
                xp.to_cunumpy(spans),
                xp.to_cunumpy(bns),
                xp.to_cunumpy(bds),
                xp.to_cunumpy(dbns),
                xp.to_cunumpy(dbds),
            )
        return xp.to_cunumpy(spans), xp.to_cunumpy(bns), xp.to_cunumpy(bds)


class SplineFunction:
    r"""
    Initializes a callable spline function with a method for assigning initial conditions.

    The spline function of the coefficients :math:`s_{ijk}` (``coeffs``) in the space :math:`V^\alpha_h` with the
    basis functions :math:`\Lambda^\alpha_{ijk}` (:math:`\alpha = 0, 3`), on the logical domain, is

    .. math::

        S_h(\boldsymbol \eta) = \sum_{ijk} s_{ijk}\, \Lambda^\alpha_{ijk}(\boldsymbol \eta)\,,

    and, for the vector-valued spaces (:math:`\alpha = 1, 2, v`), component-wise

    .. math::

        S_{h,\mu}(\boldsymbol \eta) = \sum_{ijk} s_{\mu, ijk}\, \Lambda^\alpha_{\mu, ijk}(\boldsymbol \eta)\,,
        \qquad \mu = 1, 2, 3\,.

    Calling the spline function returns these logical components (no push-forward to the physical domain). This
    notation :math:`S_h` is used throughout Struphy for a spline function, e.g. evaluated at the marker positions
    :math:`S_h(\boldsymbol \eta_p)`.

    Parameters
    ----------
    name : str
        Field's key to be used for instance when saving to hdf5 file.

    space_id : str
        Space identifier for the field ("H1", "Hcurl", "Hdiv", "L2" or "H1vec").

    derham : struphy.feec.psydac_derham.Derham
        Discrete Derham complex.

    coeffs : StencilVector | BlockVector
        The spline coefficients (optional).

    backgrounds : FieldsBackground | list
        For the initial condition.

    perturbations : Perturbation | list
        For the initial condition.

    domain : Domain
        Mapping for pullback/transform of initial condition.

    equil : FluidEquilibrium
        Fluid background used for inital condition.

    projection : str
        Projection of the initial condition into the spline space: "commuting" (the commuting
        projector of the Derham, default) or "L2" (the L2-orthogonal projection,
        :class:`~struphy.feec.mass.L2Projector`, needs ``domain``).
    """

    def __init__(
        self,
        name: str,
        space_id: str,
        derham: Derham,
        coeffs: StencilVector | BlockVector = None,
        backgrounds: FieldsBackground | list = None,
        perturbations: Perturbation | list = None,
        domain: Domain = None,
        equil: FluidEquilibrium = None,
        projection: LiteralOptions.OptsInitProjection = "commuting",
    ):
        check_option(projection, LiteralOptions.OptsInitProjection)
        self._projection = projection
        self._name = name
        self._space_id = space_id
        self._derham = derham
        self._backgrounds = backgrounds
        self._perturbations = perturbations
        self._domain = domain
        self._equil = equil

        # initialize field in memory (FEM space, vector and tensor product (stencil) vector)
        self._space_key = derham.space_to_form[space_id]
        self._space = derham.coeff_spaces[self._space_key]
        self._fem_space = derham.fem_spaces[self._space_key]
        assert isinstance(self.space, (StencilVectorSpace, BlockVectorSpace))
        assert isinstance(self.fem_space, (TensorFemSpace, VectorFemSpace))

        if coeffs is not None:
            assert coeffs.space == self.space
            self._vector = coeffs
        else:
            self._vector = derham.polar_coeff_spaces[self.space_key].zeros()

        self._vector_stencil = self.space.zeros()

        # transposed basis extraction operator for PolarVector --> Stencil-/BlockVector
        self._ET = derham.extraction_ops[self._space_key].transpose()

        # global indices of each process, and paddings
        if self._space_id in {"H1", "L2"}:
            self._gl_s = self.space.starts
            self._gl_e = self.space.ends
            self._pads = self.space.pads
        else:
            self._gl_s = [comp.starts for comp in self.space.spaces]
            self._gl_e = [comp.ends for comp in self.space.spaces]
            self._pads = [comp.pads for comp in self.space.spaces]

        # dimensions in each direction
        self._nbasis = derham.spline_attributes[space_id].nbasis

        # arguments of the evaluation kernels, one SplineArguments per component: the pyccel class on NumPy,
        # the CUDA class on CuPy
        args_class = CudaSplineArguments if xp.get_backend() == "cupy" else SplineArguments
        degree = np.asarray(derham.degree, dtype=np.int64)
        if xp.get_backend() == "cupy" and np.any((degree < 1) | (degree > 8)):
            raise ValueError("CUDA spline degrees must be between 1 and 8.")
        pn = xp.asarray(degree)
        # the knots are host arrays; cupy.ascontiguousarray does not take NumPy arrays, xp.asarray copies them
        knots = tuple(xp.asarray(np.ascontiguousarray(t, dtype=float)) for t in derham.V0fem.knots)
        starts = (self.starts,) if isinstance(self._vector_stencil, StencilVector) else self.starts
        kinds = derham.spline_attributes[self.space_key].spline_types_pyccel
        self._args_spline = tuple(
            args_class(xp.asarray(kind, dtype=xp.int64), pn, *knots, xp.asarray(start, dtype=xp.int64))
            for kind, start in zip(kinds, starts)
        )

        logger.debug(f"\nAllocated SplineFuntion '{self.name}' in space '{self.space_id}'.")

        if self.backgrounds is not None or self.perturbations is not None:
            self.initialize_coeffs(domain=self.domain, equil=self.equil)

    @property
    def name(self):
        """Name of the field in data container (string)."""
        return self._name

    @property
    def space_id(self):
        """String identifying the continuous space of the field: 'H1', 'Hcurl', 'Hdiv', 'L2' or 'H1vec'."""
        return self._space_id

    @property
    def space_key(self):
        """String identifying the discrete space of the field: '0', '1', '2', '3' or 'v'."""
        return self._space_key

    @property
    def derham(self):
        """3d Derham complex struphy.feec.psydac_derham.Derham."""
        return self._derham

    @property
    def domain(self):
        """Mapping for pullback/transform of initial condition."""
        return self._domain

    @property
    def equil(self):
        """Fluid equilibirum used for initial condition."""
        return self._equil

    @property
    def space(self):
        """Coefficient space (VectorSpace) of the field."""
        return self._space

    @property
    def fem_space(self):
        """FE space (FemSpace) of the field."""
        return self._fem_space

    @property
    def ET(self):
        """Transposed PolarExtractionOperator (or IdentityOperator) for mapping polar coeffs to polar tensor product rings."""
        return self._ET

    @property
    def vector(self):
        """feectools.linalg.stencil.StencilVector or feectools.linalg.block.BlockVector or struphy.polar.basic.PolarVector."""
        return self._vector

    @vector.setter
    def vector(self, value):
        """In-place setter for Stencil-/Block-/PolarVector."""

        if isinstance(self._vector, StencilVector):
            assert isinstance(value, (StencilVector, xp.ndarray))

            s1, s2, s3 = self.starts
            e1, e2, e3 = self.ends

            self._vector[s1 : e1 + 1, s2 : e2 + 1, s3 : e3 + 1] = value[s1 : e1 + 1, s2 : e2 + 1, s3 : e3 + 1]

        elif isinstance(self._vector, BlockVector):
            assert isinstance(value, (BlockVector, list, tuple))

            for n in range(3):
                s1, s2, s3 = self.starts[n]
                e1, e2, e3 = self.ends[n]

                self._vector[n][s1 : e1 + 1, s2 : e2 + 1, s3 : e3 + 1] = value[n][s1 : e1 + 1, s2 : e2 + 1, s3 : e3 + 1]

        elif isinstance(self._vector, PolarVector):
            assert isinstance(value, (PolarVector, list, tuple))

            if isinstance(value, PolarVector):
                self._vector.set_vector(value)
            else:
                if isinstance(self._vector.tp, StencilVector):
                    assert isinstance(value[0], xp.ndarray)
                    assert isinstance(
                        value[1],
                        (StencilVector, xp.ndarray),
                    )

                    self._vector.pol[0][:] = value[0][:]

                    s1, s2, s3 = self.starts
                    e1, e2, e3 = self.ends

                    self._vector.tp[s1 : e1 + 1, s2 : e2 + 1, s3 : e3 + 1] = value[1][
                        s1 : e1 + 1,
                        s2 : e2 + 1,
                        s3 : e3 + 1,
                    ]
                else:
                    for n in range(3):
                        assert isinstance(value[n][0], xp.ndarray)
                        assert isinstance(
                            value[n][1],
                            (StencilVector, xp.ndarray),
                        )

                        self._vector.pol[n][:] = value[n][0][:]

                        s1, s2, s3 = self.starts[n]
                        e1, e2, e3 = self.ends[n]

                        self._vector.tp[n][s1 : e1 + 1, s2 : e2 + 1, s3 : e3 + 1] = value[n][1][
                            s1 : e1 + 1,
                            s2 : e2 + 1,
                            s3 : e3 + 1,
                        ]

        self._vector.update_ghost_regions()

    @property
    def starts(self):
        """Global indices of the first FE coefficient on the process, in each direction."""
        return self._gl_s

    @property
    def ends(self):
        """Global indices of the last FE coefficient on the process, in each direction."""
        return self._gl_e

    @property
    def pads(self):
        """Paddings for ghost regions, in each direction."""
        return self._pads

    @property
    def nbasis(self):
        """Tuple(s) of 1d dimensions for each direction."""
        return self._nbasis

    @property
    def vector_stencil(self):
        """Tensor-product Stencil-/BlockVector corresponding to a copy of self.vector in case of Stencil-/Blockvector

        OR

        the extracted coefficients in case of PolarVector. Call self.extract_coeffs() beforehand.
        """
        return self._vector_stencil

    @property
    def backgrounds(self) -> FieldsBackground | list:
        """For the initial condition."""
        return self._backgrounds

    @property
    def perturbations(self) -> Perturbation | list:
        """For the initial condition."""
        return self._perturbations

    ###############
    ### Methods ###
    ###############
    def extract_coeffs(self, update_ghost_regions=True):
        """
        Maps polar coeffs to polar tensor product rings in case of PolarVector (written in-place to self.vector_stencil) and updates ghost regions.

        Parameters
        ----------
            update_ghost_regions : bool
                If the ghost regions shall be updated (needed in case of non-local acccess, e.g. in field evaluation).
        """
        self._ET.dot(self._vector, out=self._vector_stencil)

        if update_ghost_regions:
            self._vector_stencil.update_ghost_regions()

    @property
    def projection(self) -> str:
        """Projection of the initial condition into the spline space ("commuting" or "L2")."""
        return self._projection

    def _project(self, fun, domain: Domain):
        """Coefficients of the projection of the p-form proxy ``fun`` (callable or list of callables)."""
        if self._projection == "commuting":
            return self.derham.projectors[self.space_key](fun)

        # avoid circular imports
        from struphy.feec.mass import L2Projector, WeightedMassOperators
        from struphy.linear_algebra.solver import SolverParameters

        assert domain is not None, "The L2 projection of the initial condition needs the domain."
        if getattr(self, "_l2_projector", None) is None:
            self._l2_projector = L2Projector(
                self.space_id,
                WeightedMassOperators(self.derham, domain),
                solver_params=SolverParameters(tol=1e-14, maxiter=3000),
            )
        return self._l2_projector(fun, apply_bc=True)

    def initialize_coeffs(
        self,
        *,
        backgrounds: FieldsBackground | list = None,
        perturbations: Perturbation | list = None,
        domain: Domain = None,
        equil: FluidEquilibrium = None,
    ):
        """
        Set the initial conditions for self.vector.
        """

        # set background paramters
        if backgrounds is not None:
            # if self.backgrounds is not None:
            #     logger.info(f"Attention: overwriting backgrounds for {self.name}")
            self._backgrounds = backgrounds

        # set perturbation paramters
        if perturbations is not None:
            # if self.perturbations is not None:
            #     logger.info(f"Attention: overwriting perturbation parameters for {self.name}")
            self._perturbations = perturbations

        # set domain
        if domain is not None:
            # if self.domain is not None:
            #     logger.info(f"Attention: overwriting domain for {self.name}")
            self._domain = domain

        if isinstance(self.backgrounds, FieldsBackground):
            self._backgrounds = [self.backgrounds]

        if isinstance(self.perturbations, Perturbation):
            self._perturbations = [self.perturbations]

        # fall back to domain/equilibrium given at instantiation
        domain = self.domain
        if equil is None:
            equil = self.equil

        # start from zero coeffs
        self._vector *= 0.0

        logger.debug(f"Initializing {self.name} ...")

        # add backgrounds to initial vector
        if self.backgrounds is not None:
            for fb in self.backgrounds:
                assert isinstance(fb, FieldsBackground)
                logger.debug(f"Adding background {fb} ...")

                # special case of const
                if fb.type == "LogicalConst":
                    vals = fb.values
                    assert isinstance(vals, (list, tuple))

                    if self.space_id in {"H1", "L2"}:

                        def f_tmp(e1, e2, e3):
                            return vals[0] + 0.0 * e1

                        fun = f_tmp
                    else:
                        assert len(vals) == 3
                        fun = []

                        if vals[0] is not None:
                            fun += [lambda e1, e2, e3: vals[0] + 0.0 * e1]
                        else:
                            fun += [lambda e1, e2, e3: 0.0 * e1]

                        if vals[1] is not None:
                            fun += [lambda e1, e2, e3: vals[1] + 0.0 * e1]
                        else:
                            fun += [lambda e1, e2, e3: 0.0 * e1]

                        if vals[2] is not None:
                            fun += [lambda e1, e2, e3: vals[2] + 0.0 * e1]
                        else:
                            fun += [lambda e1, e2, e3: 0.0 * e1]
                else:
                    assert equil is not None
                    var = fb.variable
                    assert var in dir(MHDequilibrium), f"{var =} is not an attribute of any fields background."

                    if self.space_id in {"H1", "L2"}:
                        fun = getattr(equil, var)
                    else:
                        assert (var + "_1") in dir(MHDequilibrium), (
                            f"{(var + '_1') =} is not an attribute of any fields background."
                        )
                        fun = [
                            getattr(equil, var + "_1"),
                            getattr(equil, var + "_2"),
                            getattr(equil, var + "_3"),
                        ]

                # perform projection
                self.vector += self._project(fun, domain)

        # add perturbations to coefficient vector
        if self.perturbations is not None:
            for ptb in self.perturbations:
                logger.debug(f"Adding perturbation {ptb} ...")

                # special case of white noise in logical space for different components
                if isinstance(ptb, Noise):
                    # set white noise FE coefficients
                    self._add_noise(
                        direction=ptb.direction,
                        amp=ptb.amp,
                        seed=ptb.seed,
                        n=ptb.comp,
                    )
                # perturbation class
                elif isinstance(ptb, Perturbation):
                    if self.space_id in {"H1", "L2"}:
                        if ptb.given_in_basis is None:
                            ptb.given_in_basis = "0"

                        fun = TransformedPformComponent(
                            ptb,
                            ptb.given_in_basis,
                            self.space_key,
                            domain=domain,
                        )
                    elif self.space_id in {"Hcurl", "Hdiv", "H1vec"}:
                        fun_vec = [None] * 3
                        fun_vec[ptb.comp] = ptb

                        if ptb.given_in_basis is None:
                            ptb.given_in_basis = "v"
                        # pullback callable for each component
                        fun = []
                        for comp in range(3):
                            fun += [
                                TransformedPformComponent(
                                    fun_vec,
                                    ptb.given_in_basis,
                                    self.space_key,
                                    comp=comp,
                                    domain=domain,
                                ),
                            ]

                    # peform projection
                    self.vector += self._project(fun, domain)

                # TODO: re-add Eigfun and InitFromOutput in new framework

                # loading of MHD eigenfunction (legacy code, might not be up to date)
                # elif "EigFun" in _type:
                #     logger.info("Warning: Eigfun is not regularly tested ...")
                #     from struphy.initial import eigenfunctions

                #     # select class
                #     funs = getattr(eigenfunctions, _type)(
                #         self.derham,
                #         **_params,
                #     )

                #     # select eigenvector and set coefficients
                #     if hasattr(funs, self.name):
                #         eig_vec = getattr(funs, self.name)

                #         self.vector += eig_vec

                # # initialize from existing output file
                # elif "InitFromOutput" in _type:
                #     # select class
                #     o_data = getattr(utilities, _type)(
                #         self.derham,
                #         self.name,
                #         species,
                #         **_params,
                #     )

                #     if isinstance(self.vector, StencilVector):
                #         self.vector._data[:] += o_data.vector

                #     else:
                #         for n in range(3):
                #             self.vector[n]._data[:] += o_data.vector[n]

        # apply boundary operator (in-place)
        self.derham.boundary_ops[self.space_key].dot(
            self._vector.copy(),
            out=self._vector,
        )

        # update ghost regions
        self._vector.update_ghost_regions()

    def initialize_coeffs_from_restart_file(self, file, key):
        """
        Set self.vector from the restart data in the hdf5 file.

        The restart data holds the tensor-product coefficients self.vector_stencil (E^T applied to self.vector).
        In case of a PolarVector, the tp part is read from the outer rings and the polar coeffs are recovered
        from the inner "polar rings" with the (exact) left inverse of E^T.
        """
        is_polar = isinstance(self.vector, PolarVector)
        vec = self._vector_stencil if is_polar else self._vector

        if isinstance(vec, StencilVector):
            vec._data[:] = file[key][-1]
        else:
            for n in range(3):
                vec[n]._data[:] = file[key + "/" + str(n + 1)][-1]

        if is_polar:
            self._restart_extraction_op().dot(vec, out=self._vector)

        self._vector.update_ghost_regions()

    def _restart_extraction_op(self):
        """PolarExtractionOperator mapping self.vector_stencil back to self.vector (left inverse of self.ET)."""
        from scipy.sparse import csr_matrix

        E = self.derham.extraction_ops[self.space_key]
        W = self.vector.space
        n_comps = W.n_comps

        # stack blocks of E (polar coeffs x polar rings); incompatible blocks (None) are zero
        # (host setup data on every backend, like the blocks of E)
        rows = np.cumsum([0] + list(W.n_polar))
        cols = np.cumsum([0] + [n_r * n_2 for n_r, n_2 in zip(W.n_rings, W.n2)])
        E_full = np.zeros((rows[-1], cols[-1]), dtype=float)
        for m in range(n_comps):
            for n in range(n_comps):
                if E.blocks_ten_to_pol[m][n] is not None:
                    E_full[rows[m] : rows[m + 1], cols[n] : cols[n + 1]] = E.blocks_ten_to_pol[m][n].toarray()

        # E^T has full column rank, hence pinv(E^T) @ E^T = identity on polar coeffs
        L_full = np.linalg.pinv(E_full.T)

        blocks = [
            [
                None
                if E.blocks_ten_to_pol[m][n] is None
                else csr_matrix(L_full[rows[m] : rows[m + 1], cols[n] : cols[n + 1]])
                for n in range(n_comps)
            ]
            for m in range(n_comps)
        ]

        return PolarExtractionOperator(self.space, W, blocks_ten_to_pol=blocks)

    def eval_tp_fixed_loc(self, spans, bases, out=None):
        """Spline evaluation on pre-defined grid.

        Input spans must be on local process, start <= span <= end. For a PolarVector, the tensor-product coefficients
        :math:`\\mathbb E^\\top` of the polar coefficients are evaluated (written into ``vector_stencil``, with an update
        of its ghost regions): the call is then collective, call it on all processes.

        Parameters
        ----------
        spans : 3-tuple of 1d int arrays
            Knot span indices in each direction (start <= span <= end).

        bases : 3-tuple of 2d float arrays
            Values of non-zero eta basis functions at evaluation points indexed by (eta, basis function).

        Returns
        -------
        out : array[float]
            3d array of spline values S_ijk corresponding to the sizes of spans.
        """

        if isinstance(self.vector, PolarVector):
            # the tensor-product coefficients E^T of the polar coefficients (with ghost regions), as in __call__
            self.extract_coeffs(update_ghost_regions=True)
            vec = self._vector_stencil
        else:
            vec = self.vector

        if isinstance(vec, StencilVector):
            assert [span.size for span in spans] == [base.shape[0] for base in bases]

            if out is None:
                out = xp.empty([span.size for span in spans], dtype=float)
            else:
                assert out.shape == tuple([span.size for span in spans])

            args = self._args_spline[0]
            kind, pn, starts = args.kind, args.pn, args.starts
            eval_spline_mpi_tensor_product_fixed(*spans, *bases, vec._data, kind, pn, starts, out, n_threads=out.size)

        else:
            out_is_none = False
            if out is None:
                out = []
                out_is_none = True

            for i in range(3):
                assert [span.size for span in spans] == [base.shape[0] for base in bases[i]]

                if out_is_none:
                    out.append(
                        xp.empty(
                            [span.size for span in spans],
                            dtype=float,
                        ),
                    )
                else:
                    assert out[i].shape == tuple(
                        [span.size for span in spans],
                    )

                args = self._args_spline[i]
                kind, pn, starts = args.kind, args.pn, args.starts
                eval_spline_mpi_tensor_product_fixed(
                    *spans, *bases[i], vec[i]._data, kind, pn, starts, out[i], n_threads=out[i].size
                )

        return out

    def __call__(self, *etas, out=None, tmp=None, squeeze_out=False, local=False):
        """
        Evaluates the spline function on the global domain, unless local=True,
        in which case the spline function is evaluated only on the local domain,
        and the rest is set to zero.

        Parameters
        ----------
        *etas : array-like | tuple
        Logical coordinates at which to evaluate. Two cases are possible:

            1. 2d numpy array, where coordinates are taken from eta1 = etas[0], eta2 = etas[1], etc. (like markers, one column per point).
            2. list/tuple (eta1, eta2, ...), where eta1, eta2, ... can be float or array-like of various shapes.

        out : array[float] or list
            Array in which to store the values of the spline function at the given point set (list in case of vector-valued spaces).

        tmp : array[float]
            Array that has shape the size of the grid that will be used as a temporary for AllReduce, to avoid creating it a each call.

        flat_eval : bool
            Whether to do a flat evaluation, i.e. f([e11, e12], [e21, e22]) = [f(e11, e21), f(e12, e22)].

        squeeze_out : bool
            Whether to remove singleton dimensions in output "values".

        Returns
        -------
            out : array[float] or list
                The values of the spline function at the given point set (list in case of vector-valued spaces).
        """

        # extract coefficients and update ghost regions
        self.extract_coeffs(update_ghost_regions=True)

        # marker evaluation
        if len(etas) == 1:
            marker_evaluation = True
            is_sparse_meshgrid = False
            assert etas[0].ndim == 2
            # copy positions, such that flagging does not modify the caller's array; C order, as the kernel takes
            markers = xp.array(etas[0][:3], dtype=float, order="C")
            self._flag_pts_not_on_proc(markers)
            tmp_shape = (markers.shape[1],)
        # 3D meshgrid evaluation
        else:
            marker_evaluation = False
            E1, E2, E3, is_sparse_meshgrid = Domain.prepare_eval_pts(*etas)
            self._flag_pts_not_on_proc(E1, E2, E3)
            tmp_shape = (
                E1.shape[0],
                E2.shape[1],
                E3.shape[2],
            )

        # prepare arrays for AllReduce
        if tmp is None:
            tmp = xp.zeros(
                tmp_shape,
                dtype=float,
            )
        else:
            assert isinstance(tmp, xp.ndarray)
            assert tmp.shape == tmp_shape
            assert tmp.dtype.type is xp.float64
            tmp[:] = 0.0

        # scalar-valued field
        if isinstance(self._vector_stencil, StencilVector):
            kind = self.derham.spline_attributes[self.space_key].spline_types_pyccel[0]
            logger.debug(f"{self.space_id = }, {kind = }")

            if is_sparse_meshgrid:
                # eval_mpi needs flagged arrays E1, E2, E3 as input
                eval_spline_mpi_sparse_meshgrid(
                    E1,
                    E2,
                    E3,
                    self._vector_stencil._data,
                    self._args_spline[0],
                    tmp,
                    n_threads=tmp.size,
                )
            elif marker_evaluation:
                # eval_mpi needs flagged arrays E1, E2, E3 as input
                eval_spline_mpi_markers(
                    markers,
                    self._vector_stencil._data,
                    self._args_spline[0],
                    tmp,
                    n_threads=tmp.size,
                )
            else:
                # eval_mpi needs flagged arrays E1, E2, E3 as input
                eval_spline_mpi_matrix(
                    E1,
                    E2,
                    E3,
                    self._vector_stencil._data,
                    self._args_spline[0],
                    tmp,
                    n_threads=tmp.size,
                )

            if self.derham.comm is not None:
                if not local:
                    self.derham.comm.Allreduce(
                        MPI.IN_PLACE,
                        tmp,
                        op=MPI.SUM,
                    )

            # all processes have all values
            if out is None:
                out = tmp
            else:
                # assign (not 'out *= 0'), since NaN/inf in an uninitialized out would survive
                out[...] = tmp

            if squeeze_out:
                out = xp.squeeze(out)

            if out.ndim == 0:
                out = out.item()

        # vector-valued field
        else:
            out_is_None = out is None
            if out_is_None:
                out = []
            for n, kind in enumerate(self.derham.spline_attributes[self.space_key].spline_types_pyccel):
                logger.debug(f"{self.space_id = }, {kind = }")
                if is_sparse_meshgrid:
                    # eval_mpi needs flagged arrays E1, E2, E3 as input
                    eval_spline_mpi_sparse_meshgrid(
                        E1,
                        E2,
                        E3,
                        self._vector_stencil[n]._data,
                        self._args_spline[n],
                        tmp,
                        n_threads=tmp.size,
                    )
                elif marker_evaluation:
                    # eval_mpi needs flagged arrays E1, E2, E3 as input
                    eval_spline_mpi_markers(
                        markers,
                        self._vector_stencil[n]._data,
                        self._args_spline[n],
                        tmp,
                        n_threads=tmp.size,
                    )
                else:
                    # eval_mpi needs flagged arrays E1, E2, E3 as input
                    eval_spline_mpi_matrix(
                        E1,
                        E2,
                        E3,
                        self._vector_stencil[n]._data,
                        self._args_spline[n],
                        tmp,
                        n_threads=tmp.size,
                    )

                if self.derham.comm is not None:
                    if not local:
                        self.derham.comm.Allreduce(
                            MPI.IN_PLACE,
                            tmp,
                            op=MPI.SUM,
                        )

                # all processes have all values
                if out_is_None:
                    out += [tmp.copy()]
                else:
                    out[n][...] = tmp

                tmp[:] = 0.0

                if squeeze_out:
                    out[n] = xp.squeeze(out[n])

                if out[n].ndim == 0:
                    out[n] = out[n].item()

        return out

    def copy(self):
        """Returns a shallow copy of the SplineFunction instance, but with a new coeffs vector."""
        return SplineFunction(
            name=self.name,
            space_id=self.space_id,
            derham=self.derham,
            coeffs=None,
            backgrounds=self.backgrounds,
            perturbations=self.perturbations,
            domain=self.domain,
            equil=self.equil,
            projection=self.projection,
        )

    #######################
    ### Private methods ###
    #######################
    def _flag_pts_not_on_proc(self, *etas):
        """Sets evaluation points outside of process domain to -1 (in place).

        Parameters
        ----------
        *etas : array-like | tuple
        Logical coordinates at which to evaluate. Two cases are possible:

            1. 2d numpy array, where coordinates are taken from eta1 = etas[0], eta2 = etas[1], etc. (like markers, one column per point).
            2. list/tuple (eta1, eta2, ...), where eta1, eta2, ... can be float or array-like of various shapes."""

        # get domain decompoistion info
        dom_arr = self.derham.domain_array
        if self.derham.comm is not None:
            rank = self.derham.comm.Get_rank()
        else:
            rank = 0

        # marker evaluation
        if len(etas) == 1:
            markers = etas[0]

            # check which particles are on the current process domain;
            # intervals are half-open [start, end) such that points on internal breaks are counted once
            starts = dom_arr[rank, 0::3, None]
            ends = dom_arr[rank, 1::3, None]
            is_on_proc_domain = xp.logical_and(
                markers[:3] >= starts,
                xp.where(ends == 1.0, markers[:3] <= ends, markers[:3] < ends),
            )
            on_proc = xp.all(is_on_proc_domain, axis=0)

            xp.copyto(markers, -1.0, where=~on_proc[None, :])

        # 3D meshgrid evaluation
        else:
            assert len(etas) == 3
            E1, E2, E3 = etas
            # check if eval points are "interior points" in domain_array; if so, add small offset.
            # The bounds are compared as host floats: with the device array each `if` would wait for the device.
            if not hasattr(self, "_domain_array_host"):
                self._domain_array_host = xp.to_numpy(dom_arr)
            dom_arr = self._domain_array_host

            if dom_arr[rank, 0] != 0.0:
                E1 += 1e-8 * (E1 == dom_arr[rank, 0])
            if dom_arr[rank, 1] != 1.0:
                E1 += 1e-8 * (E1 == dom_arr[rank, 1])

            if dom_arr[rank, 3] != 0.0:
                E2 += 1e-8 * (E2 == dom_arr[rank, 3])
            if dom_arr[rank, 4] != 1.0:
                E2 += 1e-8 * (E2 == dom_arr[rank, 4])

            if dom_arr[rank, 6] != 0.0:
                E3 += 1e-8 * (E3 == dom_arr[rank, 6])
            if dom_arr[rank, 7] != 1.0:
                E3 += 1e-8 * (E3 == dom_arr[rank, 7])

            # True for eval points on current process
            E1_on_proc = xp.logical_and(
                E1 >= dom_arr[rank, 0],
                E1 <= dom_arr[rank, 1],
            )
            E2_on_proc = xp.logical_and(
                E2 >= dom_arr[rank, 3],
                E2 <= dom_arr[rank, 4],
            )
            E3_on_proc = xp.logical_and(
                E3 >= dom_arr[rank, 6],
                E3 <= dom_arr[rank, 7],
            )

            # flag eval points not on current process (masked writes without a device sync)
            xp.copyto(E1, -1.0, where=~E1_on_proc)
            xp.copyto(E2, -1.0, where=~E2_on_proc)
            xp.copyto(E3, -1.0, where=~E3_on_proc)

    def _add_noise(
        self,
        direction: LiteralOptions.NoiseDirections = "e3",
        amp: float = 0.0001,
        seed: int = None,
        n: int = None,
    ):
        """Add noise to a vector component where init_comps==True, otherwise leave at zero.

        Parameters
        ----------
        direction: str
            The direction(s) of variation of the noise: 'e1', 'e2', 'e3', 'e1e2', etc.

        amp: float
            Noise amplitude.

        seed: int
            Seed for the random number generator.

        n : int
            Vector component (0, 1 or 2) to be initialized.
        """

        # index slices from global start to end in all directions
        sli = []
        gl_s = []
        for d in range(3):
            if n is None:
                sli += [slice(self._gl_s[d], self._gl_e[d] + 1)]
                gl_s += [self._gl_s[d]]
                vec = self._vector
            else:
                sli += [slice(self._gl_s[n][d], self._gl_e[n][d] + 1)]
                gl_s += [self._gl_s[n][d]]
                vec = self._vector[n]

        # local shape without ghost regions
        if n is None:
            _shape = (
                self._gl_e[0] + 1 - self._gl_s[0],
                self._gl_e[1] + 1 - self._gl_s[1],
                self._gl_e[2] + 1 - self._gl_s[2],
            )
        else:
            _shape = (
                self._gl_e[n][0] + 1 - self._gl_s[n][0],
                self._gl_e[n][1] + 1 - self._gl_s[n][1],
                self._gl_e[n][2] + 1 - self._gl_s[n][2],
            )

        if direction == "e1":
            _amps = self._tmp_noise_for_mpi(
                _shape[0],
                direction=direction,
                amp=amp,
                seed=seed,
            )
            for j in range(_shape[1]):
                for k in range(_shape[2]):
                    vec[sli[0], gl_s[1] + j, gl_s[2] + k] += _amps
            del _amps

        elif direction == "e2":
            _amps = self._tmp_noise_for_mpi(
                _shape[1],
                direction=direction,
                amp=amp,
                seed=seed,
            )
            for j in range(_shape[0]):
                for k in range(_shape[2]):
                    vec[gl_s[0] + j, sli[1], gl_s[2] + k] += _amps

        elif direction == "e3":
            _amps = self._tmp_noise_for_mpi(
                _shape[2],
                direction=direction,
                amp=amp,
                seed=seed,
            )
            for j in range(_shape[0]):
                for k in range(_shape[1]):
                    vec[gl_s[0] + j, gl_s[1] + k, sli[2]] += _amps

        elif direction == "e1e2":
            _amps = self._tmp_noise_for_mpi(
                _shape[0],
                _shape[1],
                direction=direction,
                amp=amp,
                seed=seed,
            )
            for j in range(_shape[2]):
                vec[sli[0], sli[1], gl_s[2] + j] += _amps

        elif direction == "e1e3":
            _amps = self._tmp_noise_for_mpi(
                _shape[0],
                _shape[2],
                direction=direction,
                amp=amp,
                seed=seed,
            )
            for j in range(_shape[1]):
                vec[sli[0], gl_s[1] + j, sli[2]] += _amps

        elif direction == "e2e3":
            _amps = self._tmp_noise_for_mpi(
                _shape[1],
                _shape[2],
                direction=direction,
                amp=amp,
                seed=seed,
            )
            for j in range(_shape[0]):
                vec[gl_s[0] + j, sli[1], sli[2]] += _amps

        elif direction == "e1e2e3":
            _amps = self._tmp_noise_for_mpi(
                _shape[0],
                _shape[1],
                _shape[2],
                direction=direction,
                amp=amp,
                seed=seed,
            )
            vec[sli[0], sli[1], sli[2]] += _amps

        else:
            raise ValueError("Invalid direction for noise.")

    def _tmp_noise_for_mpi(self, *shapes, direction="e3", amp=0.0001, seed=None):
        """Initialize same FEEC noise regardless of number of MPI processes.

        Parameters
        ----------
        shapes : int
            Length of local array size in each direction where noise is to be initialized.

        direction : str
            Noise direction ('e1', 'e2' or 'e3'). Multi-dim. not yet correct.

        amp : float
            Noise amplitude

        seed : int
            Seed for random number generator.

        Returns
        -------
        _amps : xp.array
            The noisy FE coefficients in the desired direction (1d, 2d or 3d array)."""

        if self.derham.comm is not None:
            comm_size = self.derham.comm.Get_size()
            rank = self.derham.comm.Get_rank()
            nprocs = self.derham.domain_decomposition.nprocs
        else:
            comm_size = 1
            rank = 0
            nprocs = [1, 1, 1]

        domain_array = self.derham.domain_array

        if seed is not None:
            xp.random.seed(seed)

        # temporary
        _amps = xp.zeros(shapes)

        # no process has been drawn for yet
        already_drawn = xp.zeros(nprocs) == 1.0

        # 1d mid point arrays in each direction
        mid_points = []
        for npr in nprocs:
            delta = 1.0 / npr
            mid_points_i = xp.zeros(npr)
            for n in range(npr):
                mid_points_i[n] = delta * (n + 1 / 2)
            mid_points += [mid_points_i]

        if direction == "e1":
            tmp_arrays = xp.zeros(nprocs[0]).tolist()
        elif direction == "e2":
            tmp_arrays = xp.zeros(nprocs[1]).tolist()
        elif direction == "e3":
            tmp_arrays = xp.zeros(nprocs[2]).tolist()
        elif direction == "e1e2":
            tmp_arrays = xp.zeros((nprocs[0], nprocs[1])).tolist()
            Warning, f"2d noise in the directions {direction} is not correctly initilaized for MPI !!"
        elif direction == "e1e3":
            tmp_arrays = xp.zeros((nprocs[0], nprocs[2])).tolist()
            Warning, f"2d noise in the directions {direction} is not correctly initilaized for MPI !!"
        elif direction == "e2e3":
            tmp_arrays = xp.zeros((nprocs[1], nprocs[2])).tolist()
            Warning, f"2d noise in the directions {direction} is not correctly initilaized for MPI !!"
        elif direction == "e1e2e3":
            tmp_arrays = xp.zeros((nprocs[0], nprocs[1], nprocs[2])).tolist()
            Warning, f"3d noise in the directions {direction} is not correctly initilaized for MPI !!"
        else:
            raise ValueError("Invalid direction for tmp_arrays.")

        # 3d index of current process from mid points
        inds_current = []
        for n in range(3):
            mid_pt_current = (domain_array[rank, 3 * n] + domain_array[rank, 3 * n + 1]) / 2.0
            inds_current += [xp.argmin(xp.abs(mid_points[n] - mid_pt_current))]

        # loop over processes
        for i in range(comm_size):
            # 3d index of process i from mid points
            inds = []
            for n in range(3):
                mid_pt = (domain_array[i, 3 * n] + domain_array[i, 3 * n + 1]) / 2.0
                inds += [xp.argmin(xp.abs(mid_points[n] - mid_pt))]

            if already_drawn[inds[0], inds[1], inds[2]]:
                if direction == "e1":
                    _amps[:] = tmp_arrays[inds[0]]
                elif direction == "e2":
                    _amps[:] = tmp_arrays[inds[1]]
                elif direction == "e3":
                    _amps[:] = tmp_arrays[inds[2]]
                elif direction == "e1e2":
                    _amps[:] = tmp_arrays[inds[0]][inds[1]]
                elif direction == "e1e3":
                    _amps[:] = tmp_arrays[inds[0]][inds[2]]
                elif direction == "e2e3":
                    _amps[:] = tmp_arrays[inds[1]][inds[2]]
                elif direction == "e1e2e3":
                    _amps[:] = tmp_arrays[inds[0]][inds[1]][inds[2]]

            else:
                if direction == "e1":
                    tmp_arrays[inds[0]] = (
                        (
                            xp.random.rand(
                                *shapes,
                            )
                            - 0.5
                        )
                        * 2.0
                        * amp
                    )
                    already_drawn[inds[0], :, :] = True
                    _amps[:] = tmp_arrays[inds[0]]
                elif direction == "e2":
                    tmp_arrays[inds[1]] = (
                        (
                            xp.random.rand(
                                *shapes,
                            )
                            - 0.5
                        )
                        * 2.0
                        * amp
                    )
                    already_drawn[:, inds[1], :] = True
                    _amps[:] = tmp_arrays[inds[1]]
                elif direction == "e3":
                    tmp_arrays[inds[2]] = (
                        (
                            xp.random.rand(
                                *shapes,
                            )
                            - 0.5
                        )
                        * 2.0
                        * amp
                    )
                    already_drawn[:, :, inds[2]] = True
                    _amps[:] = tmp_arrays[inds[2]]
                elif direction == "e1e2":
                    tmp_arrays[inds[0]][inds[1]] = (xp.random.rand(*shapes) - 0.5) * 2.0 * amp
                    already_drawn[inds[0], inds[1], :] = True
                    _amps[:] = tmp_arrays[inds[0]][inds[1]]
                elif direction == "e1e3":
                    tmp_arrays[inds[0]][inds[2]] = (xp.random.rand(*shapes) - 0.5) * 2.0 * amp
                    already_drawn[inds[0], :, inds[2]] = True
                    _amps[:] = tmp_arrays[inds[0]][inds[2]]
                elif direction == "e2e3":
                    tmp_arrays[inds[1]][inds[2]] = (xp.random.rand(*shapes) - 0.5) * 2.0 * amp
                    already_drawn[:, inds[1], inds[2]] = True
                    _amps[:] = tmp_arrays[inds[1]][inds[2]]
                elif direction == "e1e2e3":
                    tmp_arrays[inds[0]][inds[1]][inds[2]] = (xp.random.rand(*shapes) - 0.5) * 2.0 * amp
                    already_drawn[inds[0], inds[1], inds[2]] = True
                    _amps[:] = tmp_arrays[inds[0]][inds[1]][inds[2]]

            if xp.all(xp.array([ind_c == ind for ind_c, ind in zip(inds_current, inds)])):
                return _amps


def transform_perturbation(
    pert_type: str,
    pert_params: dict,
    space_key: str,
    domain: Domain,
):
    """Creates callabe(s) from perturbation parameters.

    Parameters
    ----------
    pert_type: str
        Class name of the perturbation, see :mod:`~struphy.initial.perturbations`.

    pert_params: dict
        Parameters of the perturbation.

    space_key: str
        The p-form representation of the output: '0', '1', '2' '3' or 'v'.

    domain: Domain
        Domain object (mapping).

    Returns
    -------
    fun: list
        A callable or list of callables in the space defined by ``space_key``.
    """

    if space_key in {"0", "3"}:
        # which transform is to be used: physical, '0' or '3'
        fun_basis = pert_params["given_in_basis"]
        pert_params.pop("given_in_basis")

        # get callable(s) for specified init type
        fun_class = getattr(perturbations, pert_type)
        fun_tmp = [fun_class(**pert_params)]

        # pullback callable
        fun = TransformedPformComponent(
            fun_tmp,
            fun_basis,
            space_key,
            domain=domain,
        )
    elif space_key in {"1", "2", "v"}:
        fun_class = getattr(perturbations, pert_type)
        fun_tmp = []
        fun_basis = []
        bases = pert_params["given_in_basis"]
        pert_params.pop("given_in_basis")
        for component, base in enumerate(bases):
            if base is None:
                # Look ahead to find the next non-None base, assuming len of bases is 3
                next_base = None
                if bases[0] is not None:
                    next_base = bases[0]
                elif bases[1] is not None:
                    next_base = bases[1]
                elif bases[2] is not None:
                    next_base = bases[2]
                # If no non-None base found later, default to "physical"
                fun_basis += [next_base if next_base is not None else "physical"]
                fun_tmp += [None]
            else:
                # which transform is to be used: physical, '1', '2' or 'v'
                fun_basis += [base]
                # function parameters of component
                _params_comp = {}
                for key, val in pert_params.items():
                    if isinstance(val, (list, tuple)):
                        _params_comp[key] = val[component]
                    else:
                        _params_comp[key] = val
                fun_tmp += [fun_class(**_params_comp)]
        # pullback callable
        fun = []
        for n, fform in enumerate(fun_basis):
            fun += [
                TransformedPformComponent(
                    fun_tmp,
                    fform,
                    space_key,
                    comp=n,
                    domain=domain,
                ),
            ]
    return fun


def get_pts_and_wts(space_1d, start, end, n_quad=None, polar_shift=False):
    """Obtain local (to MPI process) projection point sets and weights in one grid direction.

    Parameters
    ----------
    space_1d : SplineSpace
        Psydac object for uni-variate spline space.

    start : int
        Start index on current process.

    end : int
        End index on current process.

    n_quad : int
        Number of quadrature points for Gauss-Legendre histopolation.
        If None, is set to degree + 1 where degree is the space_1d degree (products of basis functions are integrated exactly).

    polar_shift : bool
        Whether to shift the first interpolation point away from 0.0 by 1e-5 (needed only in eta_1 and for polar domains).

    Returns
    -------
    pts : 2D float array
        Quadrature points (or Greville points for interpolation) in format (ii, iq) = (interval, quadrature point).

    wts : 2D float array
        Quadrature weights (or 1's for interpolation) in format (ii, iq) = (interval, quadrature point).

    subs : 1D int array
        One entry for each interval ii; usually has value 0.
        A value of 1 indicates that the cell ii is the second subinterval of a split Greville cell (for histopolation with even degree)."""

    greville_loc = space_1d.greville[start : end + 1].copy()
    histopol_loc = space_1d.histopolation_grid[start : end + 2].copy()

    # make sure that greville points used for interpolation are in [0, 1]
    assert np.all(np.logical_and(greville_loc >= 0.0, greville_loc <= 1.0))

    # interpolation
    if space_1d.basis == "B":
        x_grid = greville_loc
        pts = greville_loc[:, None]
        wts = np.ones(pts.shape, dtype=float)

        # sub-interval index is always 0 for interpolation.
        subs = np.zeros(pts.shape[0], dtype=int)

        # !! shift away first interpolation point in eta_1 direction for polar domains !!
        if pts[0] == 0.0 and polar_shift:
            pts[0] += 0.00001

    # histopolation
    elif space_1d.basis == "M":
        if space_1d.degree % 2 == 0:
            union_breaks = space_1d.breaks
        else:
            union_breaks = space_1d.breaks[:-1]

        # Make union of Greville and break points
        # tmp = set(np.round(space_1d.histopolation_grid, decimals=14)).union(
        #     np.round(union_breaks, decimals=14),
        # )
        # tmp = list(tmp)
        # tmp.sort()
        # tmp_a = np.array(tmp)

        tmp = set(np.round(space_1d.histopolation_grid, decimals=14).tolist()).union(
            np.round(union_breaks, decimals=14).tolist()
        )
        tmp = sorted(tmp)
        tmp_a = np.array(tmp)

        x_grid = tmp_a[
            np.logical_and(
                tmp_a
                >= np.min(
                    histopol_loc,
                )
                - 1e-14,
                tmp_a <= np.max(histopol_loc) + 1e-14,
            )
        ]

        # determine subinterval index (= 0 or 1):
        subs = np.zeros(x_grid[:-1].size, dtype=int)
        for n, x_h in enumerate(x_grid[:-1]):
            add = 1
            for x_g in histopol_loc:
                if abs(x_h - x_g) < 1e-14:
                    add = 0
            subs[n] += add

        # Gauss - Legendre quadrature points and weights
        if n_quad is None:
            # products of basis functions are integrated exactly
            n_quad = space_1d.degree + 1

        pts_loc, wts_loc = np.polynomial.legendre.leggauss(n_quad)

        x, wts = bsp.quadrature_grid(x_grid, pts_loc, wts_loc)
        # feectools returns xp (possibly cupy) arrays; keep the point sets on the host as in the "B" case
        x, wts = xp.to_numpy(x), xp.to_numpy(wts)

        pts = x % 1.0

    return pts, wts, subs


def get_pts_and_wts_quasi(
    space_1d: SplineSpace,
    *,
    polar_shift: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Obtain local projection point sets and weights in one grid direction for the quasi-interpolation method.
    The quasi-interpolation points are :math:`\nu - \mu +p` equidistant points :math:`\{ x^i_j \}_{0 \leq j < \nu - \mu +p}` in the sub-interval :math:`Q = [\eta_\mu , \eta_\nu]` given by:

    \begin{itemize}
        \item Clamped: 
        .. math:: 
            Q = \left\{\begin{array}{lr}
            [\eta_p = 0, \eta_{p+1}], & i = 0 \,,\\
            {[\eta_p = 0, \eta_{p+i}]}, & 0 < i < p-1\,,\\
            {[\eta_{i+1}, \eta_{i+p}]}, & p-1 \leq i \leq \hat{n}_N - p\,,\\
            {[\eta_{i+1}, \eta_{\hat{n}_N} = 1]}, &  \hat{n}_N - p < i < \hat{n}_N -1\,,\\
            {[\eta_{\hat{n}_N -1}, \eta_{\hat{n}_N} = 1]}, & i = \hat{n}_N -1 \,.
            \end{array} \; \right .
        \item Periodic: 
        .. math::
            Q = [\eta_{i + 1}, \eta_{i + p}] \:\:\:\:\: \forall \:\: i.
    \end{itemize}

    Which are allways a subset of  :math:`\{-(p-1)h,-(p-1)h + \frac{h}{2}, ..., 1-h - \frac{h}{2},1-h \}` for the periodic case.

    Parameters
    ----------
    space_1d : SplineSpace
        Psydac object for uni-variate spline space.

    polar_shift : bool
        Whether to shift the first interpolation point away from 0.0 by 1e-5 (needed only in eta_1 and for polar domains).

    Returns
    -------
    pts : 2D float array
        Quadrature points (or quasi-interpolation points for interpolation) in format (ii, iq) = (interval, quadrature point).

    wts : 2D float array
        Quadrature weights (or 1's for interpolation) in format (ii, iq) = (interval, quadrature point)."""

    # spline space info
    degree = space_1d.degree
    h = space_1d.breaks[1]
    N = len(space_1d.breaks) - 1  # number of cells
    knots = space_1d.knots

    # We have two different behaviours depending on whether the spline space is periodic or not
    if space_1d.periodic:
        # interpolation
        if space_1d.basis == "B":
            if degree == 1 and h != 1.0:
                x_grid = np.linspace(-(degree - 1) * h, 1.0 - h + (h / 2.0), (N + degree - 1) * 2)
            else:
                x_grid = np.linspace(-(degree - 1) * h, 1.0 - h, (N + degree - 1) * 2 - 1)

            pts = x_grid[:, None] % 1.0
            wts = np.ones(pts.shape, dtype=float)

            # !! shift away first interpolation point in eta_1 direction for polar domains !!
            if pts[0] == 0.0 and polar_shift:
                pts[0] += 0.00001

        # histopolation
        elif space_1d.basis == "M":
            # The computation of histopolation points breaks in case we have num_elements=1 and periodic boundary conditions since we end up with only one x_grid point.
            # We need to build the histopolation points by hand in this scenario.
            if degree == 0 and h == 1.0:
                x_grid = np.array([0.0, 0.5, 1.0])
            elif degree == 0 and h != 1.0:
                x_grid = np.linspace(-degree * h, 1.0 - h + (h / 2.0), (N + degree) * 2)
            else:
                x_grid = np.linspace(-degree * h, 1.0 - h, (N + degree) * 2 - 1)

            n_quad = degree + 1
            # Gauss - Legendre quadrature points and weights
            # products of basis functions are integrated exactly
            pts_loc, wts_loc = np.polynomial.legendre.leggauss(n_quad)

            x, wts = bsp.quadrature_grid(x_grid, pts_loc, wts_loc)
            # feectools returns xp (possibly cupy) arrays; keep the point sets on the host as in the "B" case
            x, wts = xp.to_numpy(x), xp.to_numpy(wts)
            pts = x % 1.0
    else:
        # interpolation
        if space_1d.basis == "B":
            if degree <= 2:
                raise Exception("The local projector with clamped boundary conditions only support degree > 2.")

            # Number of B-splines
            N_b = N + degree

            # Filling the quasi-interpolation points for i=0 and i=1 (since they are equal)
            x_grid = np.linspace(0.0, knots[degree + 1], degree + 1)
            x_aux = np.linspace(0.0, knots[degree + 1], degree + 1)
            x_grid = np.append(x_grid, x_aux)
            # Now we append those for 1<i<degree-1
            for i in range(2, degree - 1):
                x_aux = np.linspace(knots[degree], knots[degree + i], degree + i)
                x_grid = np.append(x_grid, x_aux)

            # Now we append the points for degree-1<= i <= N_b-degree
            x_aux = np.linspace(0.0, 1.0, 2 * N + 1)
            x_grid = np.append(x_grid, x_aux)

            # Now the points for N_b-degree < i < N_b-1
            for i in range(N_b - degree + 1, N_b - 1):
                x_aux = np.linspace(knots[i + 1], knots[N_b], N_b + degree - i - 1)
                x_grid = np.append(x_grid, x_aux)
            # Finally we add the pointset for i = N_b-1, which is the same as the one for i = N_b-2
            i = N_b - 2
            x_aux = np.linspace(knots[i + 1], knots[N_b], N_b + degree - i - 1)
            x_grid = np.append(x_grid, x_aux)

            if polar_shift:
                for i in range(len(x_grid)):
                    if x_grid[i] == 0.0:
                        x_grid[i] += 0.00001

            pts = x_grid[:, None]
            wts = np.ones(pts.shape, dtype=float)

        # histopolation
        elif space_1d.basis == "M":
            # B-spline degree
            degree += 1
            if degree <= 2:
                raise Exception("The local projector with clamped boundary conditions only support degree > 2.")

            # Number of B-splines
            N_b = N + degree

            # IMPORTANT: The way in which the knots are defined is such that for D-splines they have one
            # less padding on the left and one less padding on the right compare to the knots for B-splines.
            # Thus, we must substract 1 to all the indices of the knots here to refere to the same point.

            # Filling the quasi-interpolation points for i=0 and i=1 (since they are equal)
            x_grid = np.linspace(0.0, knots[degree], degree + 1)
            x_aux = np.linspace(0.0, knots[degree], degree + 1)
            x_grid = np.append(x_grid, x_aux)
            # Now we append those for 1<i<degree-1
            for i in range(2, degree - 1):
                x_aux = np.linspace(knots[degree - 1], knots[degree + i - 1], degree + i)
                x_grid = np.append(x_grid, x_aux)

            # Now we append the points for degree-1<= i <= N_b-degree
            x_aux = np.linspace(0.0, 1.0, 2 * N + 1)
            x_grid = np.append(x_grid, x_aux)

            # Now the points for N_b-degree < i < N_b-1
            for i in range(N_b - degree + 1, N_b - 1):
                x_aux = np.linspace(knots[i], knots[N_b - 1], N_b + degree - i - 1)
                x_grid = np.append(x_grid, x_aux)
            # Finally we add the pointset for i = N_b-1, which is the same as the one for i = N_b-2
            i = N_b - 2
            x_aux = np.linspace(knots[i], knots[N_b - 1], N_b + degree - i - 1)
            x_grid = np.append(x_grid, x_aux)

            # Gauss - Legendre quadrature points and weights
            # products of basis functions are integrated exactly
            n_quad = degree
            pts_loc, wts_loc = np.polynomial.legendre.leggauss(n_quad)

            x, wts = bsp.quadrature_grid(x_grid, pts_loc, wts_loc)
            x, wts = xp.to_numpy(x), xp.to_numpy(wts)
            pts = x

    return pts, wts


def get_span_and_basis(pts, space):
    """Compute the knot span index and the values of degree + 1 basis function at each point in pts.

    Parameters
    ----------
    pts : np.array
        2d array of points (ii, iq) = (interval, quadrature point).

    space : SplineSpace
        Psydac object, the 1d spline space to be projected.

    Returns
    -------
    span : np.array
        2d array indexed by (n, nq), where n is the interval and nq is the quadrature point in the interval.

    basis : np.array
        3d array of values of basis functions indexed by (n, nq, basis function).
    """

    # Extract knot vectors, degree and kind of basis
    T = space.knots
    degree = space.degree

    span = np.zeros(pts.shape, dtype=int)
    basis = np.zeros((*pts.shape, degree + 1), dtype=float)

    for n in range(pts.shape[0]):
        for nq in range(pts.shape[1]):
            # avoid 1. --> 0. for clamped interpolation
            x = pts[n, nq] % (1.0 + 1e-14)
            span_tmp = bsp.find_span(T, degree, x)
            # feectools returns an xp (possibly cupy) array; basis is assembled on the host
            basis[n, nq, :] = xp.to_numpy(
                bsp.basis_funs_all_ders(
                    T,
                    degree,
                    x,
                    span_tmp,
                    0,
                    normalization=space.basis,
                )
            )
            span[n, nq] = span_tmp  # % space.nbasis

    return span, basis


def get_weights_local_projector(pts, fem_space):
    """Compute the geometric weights for interpolation and histopolation.
    Should be called only with the grid points for 0-forms.

    Parameters
    ----------
    pts : np.array
        3d array of points. Contains the quasi-interpolation points in each direction.

    fem_space : SplineSpace
        Psydac object, the 1d spline space to be projected. Should be the 0-form space.

    Returns
    -------
    wij : List of np.array
        List of 2d array indexed by (space_direction, i, j), where i determines for which FEEC coefficient this weights are needed. Used for interpolation.

    whij : List of np.array
        List of 2d array indexed by (space_direction, i, j), where i determines for which FEEC coefficient this weights are needed. Used for histopolation.
    """
    wij = []
    whij = []

    # In the clamped case
    # for a fixed value of i the number of j entries wij can have may change. We need to compute the maximum number of j entries necessary, to make sure that all
    # wij will have the same number of j entries by adding zeros as padding to those that come short of this number. As to why we want all the wij to have the same
    # number of entries? It so we can build a 2D numpy array of them.

    #######
    ##Computing the max number of j entries of wij for each spatial direction
    #######

    # List with the degree of the B-splines in each spatial direction
    plist = np.zeros(3, dtype=int)
    # List with a bool that tell us if the B-splines in each spatial direction are periodic
    periodiclist = []
    # We iterate over each one of the spatial dimension of the 0 fem_space
    for d, space in enumerate(fem_space.spaces):
        plist[d] = space.degree
        periodiclist.append(space.periodic)

    periodiclist = np.array(periodiclist)
    # We get the maximum number of j entries for wij
    lenj1, lenj2, lenj3 = get_local_problem_size(periodiclist, plist, np.array([False, False, False], dtype=bool))

    maxjwij = [lenj1, lenj2, lenj3]

    # Now we must do the same for the whij

    #######
    ##Computing the max number of j entries of whij for each spatial direction
    #######

    # We get the maximum number of j entries for whij
    lenj1, lenj2, lenj3 = get_local_problem_size(periodiclist, plist, np.array([True, True, True], dtype=bool))

    maxjwhij = [lenj1, lenj2, lenj3]

    #######
    ##Building the wij
    #######

    # We iterate over each one of the spatial dimension of the 0 fem_space
    for d, space in enumerate(fem_space.spaces):
        # Extract knot vectors, degree and kind of basis
        T = space.knots
        degree = space.degree
        periodic = space.periodic
        x = pts[d].flatten()
        colmatrix = bsp.collocation_matrix(T, degree, periodic, "B", x)

        # Number of B-splines
        Nbasis = colmatrix.shape[1]
        wijaux = []
        whijaux = []
        # If we have periodic boundary conditions the minicolocationmatrix will be the same for all i.
        # So we can compute it just once .
        if periodic:
            i = 0
            # We get the indices that tell us which entries of x to get
            xstart, xend = select_quasi_points(int(i), int(degree), int(Nbasis), bool(periodic))
            # Now we get the indices that tell us which basis functions to consider
            bstart, bend = select_basis_local(i, degree, Nbasis, periodic)
            # We can finally build the minicollocation matrix necessary to obtain the weights wij
            counter = 1
            minicol = colmatrix[xstart:xend, bstart]
            while counter < 2 * degree - 1:
                minicol = np.column_stack(
                    (minicol, colmatrix[xstart:xend, (bstart + counter) % Nbasis]),
                )
                counter += 1

            # We need to consider the case in which our minicollocation matrix ends up being just one number
            if np.shape(minicol)[0] == 1:
                # There seems to be a bug with the bsp.collocation_matrix function for the case num_elements = 1, degree = 1 and periodic, when evaluating the only B-spline at 0 the answer should be 1 not 0.
                if degree == 1 and Nbasis == 1:
                    minicol[0] = 1.0
                invmini = 1.0 / minicol[0]
                for i in range(Nbasis):
                    wijaux.append(np.array([invmini]))
            else:
                invmini = np.linalg.inv(minicol)
                for i in range(Nbasis):
                    wijaux.append(invmini[degree - 1, :])
        else:
            for i in range(Nbasis):
                # We get the indices that tell us which entries of x to get
                xstart, xend = select_quasi_points(int(i), int(degree), int(Nbasis), bool(periodic))
                # Now we get the indices that tell us which basis functions to consider
                bstart, bend = select_basis_local(i, degree, Nbasis, periodic)
                # We can finally build the minicollocation matrix necessary to obtain the weights wij
                minicol = colmatrix[xstart:xend, bstart:bend]
                # Now we get its inverse
                invmini = np.linalg.inv(minicol)

                # Now we need to extract the row of invmini that corresponds to the ith histopolation coefficient.
                if i == 0:
                    relevant_row = 0
                elif i < (degree - 1):
                    relevant_row = i
                elif i < (Nbasis - 1):
                    relevant_row = degree - 1
                elif i == (Nbasis - 1):
                    relevant_row = degree

                # At this point auxiliar contains the geometric weights (wi0, wi1, ...)
                auxiliar = invmini[relevant_row, :].tolist()

                # We must now add a padding of zeros at the end of auxiliar to make sure that for all i the wij have the same length.
                # This is necessary to convert these list into arrays later on.
                for j in range(len(auxiliar), maxjwij[d]):
                    auxiliar.append(0.0)

                wijaux.append(np.array(auxiliar))

        wij.append(np.array(wijaux))

        # Now that we know the wij we must use them to compute the whij
        # We begin by adressing the special case degree=1 and periodic
        # This is a special case since some of the integrals in the definition of the histopolation operator vanish.
        if periodic:
            # Number of D-splines
            nD = Nbasis
            if degree == 1:
                for i in range(nD):
                    whijaux.append(np.array([wijaux[i][0], wijaux[i][0]]))
            else:
                whats = [wijaux[0][0], wijaux[0][0] + wijaux[0][1]]
                for j in range(2, 2 * degree - 1):
                    whats.append(wijaux[0][j - 1] + wijaux[0][j])
                whats.append(wijaux[0][2 * degree - 2])
                for i in range(nD):
                    whijaux.append(np.array(whats))

        else:
            # Number of D-splines
            nD = Nbasis - 1
            for i in range(nD):
                whats = []

                if i == 0 or i == (Nbasis - 2):
                    for j in range(maxjwhij[d]):
                        if j <= degree - 1:
                            sumval = 0.0
                            for q in range(j + 1):
                                sumval += wijaux[i][q] - wijaux[i + 1][q]
                            whats.append(sumval)
                        else:
                            whats.append(0.0)

                elif 0 < i and i < (degree - 1):
                    for j in range(maxjwhij[d]):
                        if j <= (degree + i - 2):
                            sumval = 0.0
                            for q in range(j + 1, degree + i):
                                sumval += wijaux[i][q]
                            whats.append(-1.0 * sumval)
                        elif j == (degree + i - 1):
                            whats.append(0.0)
                        elif (degree + i) <= j and j <= (2 * degree + 2 * i - 1):
                            sumval = 0.0
                            for q in range(j - degree - i + 1, degree + i + 1):
                                sumval += wijaux[i + 1][q]
                            whats.append(sumval)
                        else:
                            whats.append(0.0)

                elif (degree - 1) <= i and i < (Nbasis - degree):
                    for j in range(maxjwhij[d]):
                        if j == 0:
                            whats.append(wijaux[i][0])
                        elif j == 1:
                            whats.append(wijaux[i][0] + wijaux[i][1])
                        elif 2 <= j and j <= (2 * degree - 2):
                            sumval = 0.0
                            for q in range(j - 1):
                                sumval += wijaux[i][q] - wijaux[i + 1][q]
                            sumval += wijaux[i][j - 1]
                            sumval += wijaux[i][j]
                            whats.append(sumval)

                        elif j == (2 * degree - 1):
                            sumval = 0.0
                            for q in range(2 * degree - 2):
                                sumval += wijaux[i][q] - wijaux[i + 1][q]
                            sumval += wijaux[i][2 * degree - 2]
                            whats.append(sumval)
                        else:
                            whats.append(0.0)

                elif (Nbasis - degree) <= i and i < (Nbasis - 2):
                    for j in range(maxjwhij[d]):
                        if j <= (Nbasis + degree - i - 3):
                            sumval = 0.0
                            for q in range(j + 1):
                                sumval += wijaux[i][q]
                            whats.append(sumval)

                        elif j == (Nbasis + degree - i - 2):
                            whats.append(0.0)

                        elif (Nbasis + degree - i - 1) <= j and j <= (2 * Nbasis + 2 * degree - 2 * i - 5):
                            sumval = 0.0
                            for q in range(j - Nbasis - degree + i + 2):
                                sumval += wijaux[i + 1][q]
                            whats.append(-1.0 * sumval)

                        else:
                            whats.append(0.0)

                whijaux.append(np.array(whats))

        whij.append(np.array(whijaux))

    return wij, whij


# We need a function that tell us which of the basis functions to take for the computation of the wij, for any i
def select_basis_local(i, degree, Nbasis, periodic):
    """Determines the start and end indices of the basis functions that must be taken from the collocation matrix to compute the geometric weights wij, for any given i.

    Parameters
    ----------
    i : int
        Index of the wij weights that must be computed.

    degree : int
        B-spline degree.

    Nbasis: int
        Number of B-spline.

    periodic: bool
        Whether we have periodic boundary conditions.

    Returns
    -------
    start : int
        Start index of the B-splines that must be consider in the collocation matrix to obtain the wij weights. Inclusive index

    end : int
        End index of the B-splines that must be consider in the collocation matrix to obtain the wij weights. Exclusive index
    """
    if periodic:
        start = (i + 1 - degree) % Nbasis
        end = (i + degree) % Nbasis
    else:
        if i == 0:
            start = 0
            end = degree + 1
        elif i < (degree - 1):
            start = 0
            end = degree + i
        elif i <= (Nbasis - degree):
            start = i + 1 - degree
            end = i + degree
        elif i < (Nbasis - 1):
            start = i + 1 - degree
            end = Nbasis
        elif i == (Nbasis - 1):
            start = Nbasis - 1 - degree
            end = Nbasis
    return start, end
