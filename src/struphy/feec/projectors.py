import logging

import cunumpy as xp
from feectools.api.settings import PSYDAC_BACKEND_GPYCCEL
from feectools.feec.global_geometric_projectors import GlobalGeometricProjector
from feectools.fem.basic import FemSpace
from feectools.fem.tensor import TensorFemSpace
from feectools.fem.vector import VectorFemSpace
from feectools.linalg.basic import ComposedLinearOperator, IdentityOperator, LinearOperator, Vector
from feectools.linalg.block import BlockLinearOperator, BlockVector
from feectools.linalg.kron import KroneckerStencilMatrix
from feectools.linalg.solvers import inverse
from feectools.linalg.stencil import StencilMatrix, StencilVector
from maybempi import MPI

from struphy.feec.local_projectors.kernels.get_dofs_local_1_form_ec_component import get_dofs_local_1_form_ec_component
from struphy.feec.local_projectors.kernels.get_dofs_local_1_form_ec_component_weighted import (
    get_dofs_local_1_form_ec_component_weighted,
)
from struphy.feec.local_projectors.kernels.get_dofs_local_2_form_ec_component import get_dofs_local_2_form_ec_component
from struphy.feec.local_projectors.kernels.get_dofs_local_2_form_ec_component_weighted import (
    get_dofs_local_2_form_ec_component_weighted,
)
from struphy.feec.local_projectors.kernels.get_dofs_local_3_form import get_dofs_local_3_form
from struphy.feec.local_projectors.kernels.get_dofs_local_3_form_weighted import get_dofs_local_3_form_weighted
from struphy.feec.local_projectors.kernels.solve_local_main_loop import solve_local_main_loop
from struphy.feec.local_projectors.kernels.solve_local_main_loop_weighted import solve_local_main_loop_weighted
from struphy.feec.local_projectors_kernels import (
    compute_shifts,
    get_local_problem_size,
)
from struphy.feec.utilities_local_projectors import (
    build_translation_list_for_non_zero_spline_indices,
    determine_non_zero_rows_for_each_spline,
    evaluate_relevant_splines_at_relevant_points,
    get_non_zero_B_spline_indices,
    get_non_zero_D_spline_indices,
    get_splines_that_are_relevant_for_at_least_one_block,
    is_spline_zero_at_quadrature_points,
    split_points,
)
from struphy.kernel_arguments.local_projectors_args_cuda import CudaLocalProjectorsArguments
from struphy.kernel_arguments.local_projectors_args_kernels import LocalProjectorsArguments
from struphy.polar.kron_2dx1d import (
    PolarKron2Dx1DOperator,
    PolarKron2Dx1DSolver,
    bc_masks,
    projector_groups,
    spline_bases,
)
from struphy.polar.linear_operators import PolarExtractionOperator

logger = logging.getLogger("struphy")


class TensorCommutingProjector:
    r"""
    A commuting projector of the 3d :class:`~struphy.feec.psydac_derham.Derham` diagram.

    The general structure of the inter-/histopolation problem reads:
    given a function :math:`f \in V^\alpha` in one of the (continuous) de Rham spaces :math:`\alpha \in \{0,1,2,3,v\}`,
    find its projection :math:`f_h \in V_h^\alpha \subset V^\alpha` determined by
    the spline coefficients :math:`\mathbf f \in \mathbb R^{N_\alpha}` such that

    .. math::

         \mathbb B \, \mathcal I\, \mathbb B^T \mathbf f = \mathbb B \, \mathbf d(f)\,,

    where :math:`\mathbf d(f) \in \mathbb R^{N_\alpha}` are the degrees of freedom corresponding to :math:`f`,
    and with the following linear operators:

    * :math:`\mathbb B`: :class:`~struphy.feec.linear_operators.BoundaryOperator`,
    * :math:`\mathcal I`: Kronecker product inter-/histopolation matrix, from :class:`~feectools.feec.global_geometric_projectors.GlobalGeometricProjector`

    :math:`\mathbb B` is the identity in case of no boundary conditions,
    which gives the pure tensor-product Psydac :class:`~feectools.feec.global_geometric_projectors.GlobalGeometricProjector`.

    Parameters
    ----------
    projector_tensor : GlobalGeometricProjector
        The pure tensor product projector..

    boundary_op : BoundaryOperator
        The boundary operator applying essential boundary conditions to a vector. If not given, is set to identity.
    """

    def __init__(
        self,
        projector_tensor: GlobalGeometricProjector,
        boundary_op=None,
    ):
        self._projector_tensor = projector_tensor
        self._space = projector_tensor.space
        if boundary_op is not None:
            self._boundary_op = boundary_op
        else:
            self._boundary_op = IdentityOperator(self.space.coeff_space)

        # TODO: delete these:
        self._dofs_extraction_op = IdentityOperator(
            self.space.coeff_space,
        )
        self._base_extraction_op = IdentityOperator(
            self.space.coeff_space,
        )

        # Kronecker matrices
        self._imat = projector_tensor.imat_kronecker
        self._imatT = self._imat.T

        # build inter-/histopolation matrix I = ID * P * I * E^T * ID^T and I0 = B * P * I * E^T * B^T as ComposedLinearOperator
        B = self.boundary_op
        self._I = self._imat
        self._I0 = B @ self.I @ B.T

        # transposed
        self._IT = self._imatT
        self._I0T = B @ self._IT @ B.T

        # preconditioner I^(-1) and B * I^(-1) * B^T for iterative polar projections
        self._pc = ProjectorPreconditioner(
            self,
            transposed=False,
            apply_bc=False,
        )
        self._pc0 = ProjectorPreconditioner(
            self,
            transposed=False,
            apply_bc=True,
        )

        # transposed
        self._pcT = ProjectorPreconditioner(
            self,
            transposed=True,
            apply_bc=False,
        )
        self._pc0T = ProjectorPreconditioner(
            self,
            transposed=True,
            apply_bc=True,
        )

    @property
    def projector_tensor(self):
        """Tensor product projector."""
        return self._projector_tensor

    @property
    def space(self):
        """Tensor product FEM space corresponding to projector."""
        return self._space

    @property
    def dofs_extraction_op(self):
        """Degrees of freedom extraction operator (tensor product DOFs --> polar DOFs)."""
        return self._dofs_extraction_op

    @property
    def base_extraction_op(self):
        """Basis functions extraction operator (tensor product basis functions --> polar basis functions)."""
        return self._base_extraction_op

    @property
    def is_polar(self):
        """Whether the projector maps to polar splines (True) or pure tensor product splines."""
        return False

    @property
    def boundary_op(self):
        """Boundary operator setting essential boundary conditions to Stencil-/BlockVector."""
        return self._boundary_op

    @property
    def I(self):
        """Inter-/histopolation matrix ID * P * I * E^T * ID^T as ComposedLinearOperator (ID = IdentityOperator)."""
        return self._I

    @property
    def I0(self):
        """Inter-/histopolation matrix B * P * I * E^T * B^T as ComposedLinearOperator."""
        return self._I0

    @property
    def IT(self):
        """Transposed inter-/histopolation matrix ID * E * I^T * P^T * ID^T as ComposedLinearOperator (ID = IdentityOperator)."""
        return self._IT

    @property
    def I0T(self):
        """Transposed inter-/histopolation matrix B * E * I^T * P^T * B^T as ComposedLinearOperator."""
        return self._I0T

    @property
    def pc(self):
        """Preconditioner P * I^(-1) * E^T for iterative polar projections."""
        return self._pc

    @property
    def pc0(self):
        """Preconditioner B * P * I^(-1) * E^T * B^T for iterative polar projections."""
        return self._pc0

    @property
    def pcT(self):
        """Transposed preconditioner P * I^(-T) * E^T for iterative polar projections."""
        return self._pcT

    @property
    def pc0T(self):
        """Transposed preconditioner B * P * I^(-T) * E^T * B^T for iterative polar projections."""
        return self._pc0T

    def solve(self, rhs, transposed=False, apply_bc=False, out=None, x0=None):
        """
        Solves the linear system I * x = rhs, resp. I^T * x = rhs for x, where I is the composite inter-/histopolation matrix.

        Parameters
        ----------
        rhs : feectools.linalg.basic.vector
            The right-hand side of the linear system.

        transposed : bool, optional
            Whether to invert the transposed inter-/histopolation matrix.

        apply_bc : bool, optional
            Whether to apply essential boundary conditions to degrees of freedom and coefficients.

        out : feectools.linalg.basic.vector, optional
            If given, the result will be written into this vector in-place.

        Returns
        -------
        x : feectools.linalg.basic.vector
            Output vector (result of linear system).
        """

        assert isinstance(rhs, Vector)
        assert rhs.space == self._I.domain

        if transposed:
            if apply_bc:
                x = self.pc0T.solve(rhs, out=out)
            else:
                x = self.pcT.solve(rhs, out=out)
        else:
            if apply_bc:
                x = self.pc0.solve(rhs, out=out)
            else:
                x = self.pc.solve(rhs, out=out)

        return x

    def get_dofs(self, fun, dofs=None, apply_bc=False):
        """
        Computes the geometric degrees of freedom associated to given callable(s).

        Parameters
        ----------
        fun : callable | list
            The function for which the geometric degrees of freedom shall be computed. List of callables for vector-valued functions.

        dofs : feectools.linalg.basic.vector, optional
            If given, the dofs will be written into this vector in-place.

        apply_bc : bool, optional
            Whether to apply essential boundary conditions to degrees of freedom.

        Returns
        -------
        dofs : feectools.linalg.basic.vector
            The geometric degrees of freedom associated to given callable(s) "fun".
        """
        # get dofs on tensor-product grid + apply polar DOF extraction operator
        if dofs is None:
            dofs = self.projector_tensor(fun, dofs_only=True)
        else:
            dofs[:] = self.projector_tensor(
                fun, dofs_only=True
            )  # needs to be revisited, there is always a copy made here.

        # apply boundary operator
        if apply_bc:
            dofs = self.boundary_op.dot(dofs)

        return dofs

    def __call__(self, fun, out=None, dofs=None, apply_bc=False):
        """
        Applies projector to given callable(s).

        Parameters
        ----------
        fun : callable | list
            The function to be projected. List of three callables for vector-valued functions.

        out : feectools.linalg.basic.vector, optional
            If given, the result will be written into this vector in-place.

        dofs : feectools.linalg.basic.vector, optional
            If given, the dofs will be written into this vector in-place.

        apply_bc : bool, optional
            Whether to apply essential boundary conditions to degrees of freedom and coefficients.

        Returns
        -------
        coeffs : feectools.linalg.basic.vector
            The FEM spline coefficients after projection.
        """
        return self.solve(
            self.get_dofs(fun, dofs=dofs, apply_bc=apply_bc),
            transposed=False,
            apply_bc=apply_bc,
            out=out,
        )


class CommutingProjector:
    r"""
    A commuting projector of the 3d :class:`~struphy.feec.psydac_derham.Derham` diagram (can be polar).

    The general structure of the inter-/histopolation problem reads:
    given a function :math:`f \in V^\alpha` in one of the (continuous) de Rham spaces :math:`\alpha \in \{0,1,2,3,v\}`,
    find its projection :math:`f_h \in V_h^\alpha \subset V^\alpha` determined by
    the spline coefficients :math:`\mathbf f \in \mathbb R^{N_\alpha}` such that

    .. math::

         \mathbb B \mathbb P\, \mathcal I\, \mathbb E^T \mathbb B^T \mathbf f = \mathbb B \mathbb P\, \mathbf d(f)\,,

    where :math:`\mathbf d(f) \in \mathbb R^{N_\alpha}` are the degrees of freedom corresponding to :math:`f`,
    and with the following linear operators:

    * :math:`\mathbb B`: :class:`~struphy.feec.linear_operators.BoundaryOperator`,
    * :math:`\mathbb P`: :class:`~struphy.polar.linear_operators.PolarExtractionOperator` for degrees of freedom,
    * :math:`\mathcal I`: Kronecker product inter-/histopolation matrix, from :class:`~feectools.feec.global_geometric_projectors.GlobalGeometricProjector`
    * :math:`\mathbb E`: :class:`~struphy.polar.linear_operators.PolarExtractionOperator` for FE coefficients.

    :math:`\mathbb P` and :math:`\mathbb E` (and :math:`\mathbb B` in case of no boundary conditions) can be identity operators,
    which gives the pure tensor-product Psydac :class:`~feectools.feec.global_geometric_projectors.GlobalGeometricProjector`.

    Parameters
    ----------
    projector_tensor : GlobalGeometricProjector
        The pure tensor product projector.

    dofs_extraction_op : PolarExtractionOperator, optional
        The degrees of freedom extraction operator mapping tensor product DOFs to polar DOFs. If not given, is set to identity.

    base_extraction_op : PolarExtractionOperator, optional
        The basis extraction operator mapping tensor product basis functions to polar basis functions. If not given, is set to identity.

    boundary_op : BoundaryOperator
        The boundary operator applying essential boundary conditions to a vector. If not given, is set to identity.

    polar_rtol : float
        Relative tolerance (w.r.t. the norm of the right-hand side) of the iterative solver for polar projections
        (only used if the poloidal solver is not exact, i.e. for ``"ilu"``).

    polar_maxiter : int
        Maximum number of iterations of the iterative solver for polar projections.

    poloidal_solver : str
        Solver for the poloidal (eta1-eta2) matrices of the 2D x 1D Kronecker structure of polar projections:
        ``"schur"`` (exact, block elimination of the pole block), ``"lu"`` (exact, sparse LU) or ``"ilu"``
        (incomplete LU, used as preconditioner of an iterative solver), see :mod:`struphy.polar.kron_2dx1d`.

    poloidal_solver_kwargs : dict | None
        Further options of the poloidal solver (``drop_tol``, ``fill_factor`` of the incomplete LU factorization).
    """

    def __init__(
        self,
        projector_tensor: GlobalGeometricProjector,
        dofs_extraction_op=None,
        base_extraction_op=None,
        boundary_op=None,
        polar_rtol: float = 1e-13,
        polar_maxiter: int = 1000,
        poloidal_solver: str = "schur",
        poloidal_solver_kwargs: dict | None = None,
    ):
        self._projector_tensor = projector_tensor

        if dofs_extraction_op is not None:
            self._dofs_extraction_op = dofs_extraction_op
        else:
            self._dofs_extraction_op = IdentityOperator(
                self.space.coeff_space,
            )

        if base_extraction_op is not None:
            self._base_extraction_op = base_extraction_op
        else:
            self._base_extraction_op = IdentityOperator(
                self.space.coeff_space,
            )

        if boundary_op is not None:
            self._boundary_op = boundary_op
        else:
            self._boundary_op = IdentityOperator(self.space.coeff_space)

        self._is_polar = isinstance(self.dofs_extraction_op, PolarExtractionOperator)
        self._imat = projector_tensor.imat_kronecker
        self._imatT = self._imat.T

        # some shortcuts
        P = self._dofs_extraction_op
        E = self._base_extraction_op
        B = self._boundary_op

        self._polar_rtol = polar_rtol
        self._polar_maxiter = polar_maxiter
        self._poloidal_solver = poloidal_solver
        self._poloidal_solver_kwargs = poloidal_solver_kwargs or {}

        if self._is_polar:
            # 2D x 1D Kronecker structure (P_pol (I_1 x I_2) E_pol^T) x I_3 of the polar inter-/histopolation matrix
            polar_space = P.codomain
            groups = projector_groups(polar_space, self.space, P, E)
            bc = getattr(B, "bc", None)
            bases = spline_bases(self.space)
            masks = [bc_masks(polar_space, g.comps, bases, bc) for g in groups]

            # factors of the operators to invert, key (transposed, apply_bc); boundary conditions as D A D + I - D
            groups_bc = [g.masked(*m, True, polar_space) for g, m in zip(groups, masks)]
            self._polar_groups = {
                (False, False): groups,
                (False, True): groups_bc,
                (True, False): [g.transpose() for g in groups],
                (True, True): [g.transpose() for g in groups_bc],
            }

            # inter-/histopolation matrices I = P * I * E^T and I0 = B * P * I * E^T * B^T
            self._I = PolarKron2Dx1DOperator(polar_space, groups)
            self._I0 = PolarKron2Dx1DOperator(
                polar_space, [g.masked(*m, False, polar_space) for g, m in zip(groups, masks)]
            )
            self._IT = self._I.transpose()
            self._I0T = self._I0.transpose()

            # solvers are built on first use
            self._polar_solvers = {}
            self._polar_krylov = {}

            # transposed boundary operator and buffer for the right-hand side with boundary conditions
            self._boundary_op_T = self._boundary_op.T
            self._polar_rhs_bc = self._boundary_op_T.codomain.zeros()
        else:
            # build inter-/histopolation matrix I = ID * P * I * E^T * ID^T and I0 = B * P * I * E^T * B^T as ComposedLinearOperator
            self._I = P @ self._imat @ E.T
            self._I0 = B @ self._I @ B.T

            # transposed
            self._IT = E @ self._imatT @ P.T
            self._I0T = B @ self._IT @ B.T

            # Kronecker solvers ID * P * I^(-1) * E^T * ID^T and B * P * I^(-1) * E^T * B^T
            self._pc = ProjectorPreconditioner(self, transposed=False, apply_bc=False)
            self._pc0 = ProjectorPreconditioner(self, transposed=False, apply_bc=True)
            self._pcT = ProjectorPreconditioner(self, transposed=True, apply_bc=False)
            self._pc0T = ProjectorPreconditioner(self, transposed=True, apply_bc=True)

        self._polar_info = None

    @property
    def projector_tensor(self):
        """Tensor product projector."""
        return self._projector_tensor

    @property
    def space(self):
        """Tensor product FEM space corresponding to projector."""
        return self._projector_tensor.space

    @property
    def dofs_extraction_op(self):
        """Degrees of freedom extraction operator (tensor product DOFs --> polar DOFs)."""
        return self._dofs_extraction_op

    @property
    def base_extraction_op(self):
        """Basis functions extraction operator (tensor product basis functions --> polar basis functions)."""
        return self._base_extraction_op

    @property
    def boundary_op(self):
        """Boundary operator setting essential boundary conditions to Stencil-/BlockVector."""
        return self._boundary_op

    @property
    def is_polar(self):
        """Whether the projector maps to polar splines (True) or pure tensor product splines."""
        return self._is_polar

    @property
    def polar_info(self):
        """Info dict of the iterative solver of the last polar projection (None before the first one)."""
        return self._polar_info

    @property
    def I(self):
        """Inter-/histopolation matrix ID * P * I * E^T * ID^T as ComposedLinearOperator (ID = IdentityOperator)."""
        return self._I

    @property
    def I0(self):
        """Inter-/histopolation matrix B * P * I * E^T * B^T as ComposedLinearOperator."""
        return self._I0

    @property
    def IT(self):
        """Transposed inter-/histopolation matrix ID * E * I^T * P^T * ID^T as ComposedLinearOperator (ID = IdentityOperator)."""
        return self._IT

    @property
    def I0T(self):
        """Transposed inter-/histopolation matrix B * E * I^T * P^T * B^T as ComposedLinearOperator."""
        return self._I0T

    @property
    def pc(self):
        """(Approximate) inverse of I: Kronecker solver (tensor product), resp. 2D x 1D Kronecker solver (polar)."""
        return self._polar_solver(False, False) if self.is_polar else self._pc

    @property
    def pc0(self):
        """(Approximate) inverse of I0 (with boundary conditions)."""
        return self._polar_solver(False, True) if self.is_polar else self._pc0

    @property
    def pcT(self):
        """(Approximate) inverse of the transposed I."""
        return self._polar_solver(True, False) if self.is_polar else self._pcT

    @property
    def pc0T(self):
        """(Approximate) inverse of the transposed I0 (with boundary conditions)."""
        return self._polar_solver(True, True) if self.is_polar else self._pc0T

    @property
    def poloidal_solver(self) -> str:
        """Solver for the poloidal matrices of polar projections ("schur", "lu" or "ilu")."""
        return self._poloidal_solver

    def _polar_solver(self, transposed: bool, apply_bc: bool) -> PolarKron2Dx1DSolver:
        """2D x 1D Kronecker solver of the polar inter-/histopolation matrix (built on first use)."""
        key = (transposed, apply_bc)
        if key not in self._polar_solvers:
            self._polar_solvers[key] = PolarKron2Dx1DSolver(
                self._I.domain,
                self._polar_groups[key],
                self._poloidal_solver,
                **self._poloidal_solver_kwargs,
            )
        return self._polar_solvers[key]

    def solve(self, rhs, transposed=False, apply_bc=False, out=None, x0=None):
        """
        Solves the linear system I * x = rhs, resp. I^T * x = rhs for x, where I is the composite inter-/histopolation matrix.

        Parameters
        ----------
        rhs : feectools.linalg.basic.vector
            The right-hand side of the linear system.

        transposed : bool, optional
            Whether to invert the transposed inter-/histopolation matrix.

        apply_bc : bool, optional
            Whether to apply essential boundary conditions to degrees of freedom and coefficients.

        out : feectools.linalg.basic.vector, optional
            If given, the result will be written into this vector in-place.

        Returns
        -------
        x : feectools.linalg.basic.vector
            Output vector (result of linear system).
        """

        assert isinstance(rhs, Vector)
        assert rhs.space == self._I.domain

        # standard (tensor product) case (Kronecker solver)
        if not self.is_polar:
            if transposed:
                pc = self.pc0T if apply_bc else self.pcT
            else:
                pc = self.pc0 if apply_bc else self.pc
            return pc.solve(rhs, out=out)

        # polar case: 2D x 1D Kronecker solver
        solver = self._polar_solver(transposed, apply_bc)

        # boundary conditions are only imposed if requested (as in the tensor product case)
        if apply_bc:
            rhs = self._boundary_op_T.dot(rhs, out=self._polar_rhs_bc)

        if solver.exact:
            return solver.dot(rhs, out=out)

        # approximate poloidal solver (ILU): preconditioner of an iterative solve
        key = (transposed, apply_bc)
        if key not in self._polar_krylov:
            if transposed:
                op = self._I0T if apply_bc else self._IT
            else:
                op = self._I0 if apply_bc else self._I
            # warn=False: a non-converged solve is reported below with the polar context
            self._polar_krylov[key] = inverse(
                op, "pbicgstab", pc=solver, tol=self._polar_rtol, maxiter=self._polar_maxiter, warn=False
            )
        krylov = self._polar_krylov[key]

        # relative tolerance w.r.t. the norm of the right-hand side
        rhs_norm = float(xp.sqrt(rhs.inner(rhs)))
        krylov.set_options(x0=x0, tol=self._polar_rtol * rhs_norm if rhs_norm > 0.0 else self._polar_rtol)
        x = krylov.solve(rhs, out=out)

        info = krylov.get_info()
        self._polar_info = info
        if not info["success"]:
            logger.warning(
                f"Polar projection did not converge: {info['niter']} iterations, "
                f"residual norm {info['res_norm']:.2e} (rhs norm {rhs_norm:.2e}, rtol {self._polar_rtol:.1e}).",
            )

        return x

    def get_dofs(self, fun, dofs=None, apply_bc=False):
        """
        Computes the geometric degrees of freedom associated to given callable(s).

        Parameters
        ----------
        fun : callable | list
            The function for which the geometric degrees of freedom shall be computed. List of callables for vector-valued functions.

        dofs : feectools.linalg.basic.vector, optional
            If given, the dofs will be written into this vector in-place.

        apply_bc : bool, optional
            Whether to apply essential boundary conditions to degrees of freedom.

        Returns
        -------
        dofs : feectools.linalg.basic.vector
            The geometric degrees of freedom associated to given callable(s) "fun".
        """
        # get dofs on tensor-product grid + apply polar DOF extraction operator
        if dofs is None:
            dofs = self.dofs_extraction_op.dot(
                self.projector_tensor(fun, dofs_only=True),
            )
        else:
            self.dofs_extraction_op.dot(
                self.projector_tensor(fun, dofs_only=True),
                out=dofs,
            )

        # apply boundary operator
        if apply_bc:
            dofs = self.boundary_op.dot(dofs)

        return dofs

    def __call__(self, fun, out=None, dofs=None, apply_bc=True):
        """
        Applies projector to given callable(s).

        Parameters
        ----------
        fun : callable | list
            The function to be projected. List of three callables for vector-valued functions.

        out : feectools.linalg.basic.vector, optional
            If given, the result will be written into this vector in-place.

        dofs : feectools.linalg.basic.vector, optional
            If given, the dofs will be written into this vector in-place.

        apply_bc : bool, optional
            Whether to apply essential boundary conditions to degrees of freedom and coefficients.

        Returns
        -------
        coeffs : feectools.linalg.basic.vector
            The FEM spline coefficients after projection.
        """
        return self.solve(
            self.get_dofs(fun, dofs=dofs, apply_bc=apply_bc),
            transposed=False,
            apply_bc=apply_bc,
            out=out,
        )


class CommutingProjectorLocal:
    r"""
    A commuting projector of the 3d :class:`~struphy.feec.psydac_derham.Derham` diagram,
    based on local quasi-inter/histopolation.

    We shall describe the algortihm by means of 1d inter- and histopolation, 
    which is then combined to give the 3d projections.

    For interpolation, given a knot vector :math:`\hat{T} = \{ \eta_i \}_{0 \leq i \leq n+2p}`, 
    we perform the following steps to obtain the i-th coefficient :math:`\lambda_i(f)` 
    of the quasi-interpolant 

    .. math::

        I^p f := \sum_{i=0}^{\hat{n}_N -1} \lambda_i(f) N_i^p\,.

    1. For :math:`i` fixed, choose :math:`\nu - \mu +p` equidistant interpolation points :math:`\{ x^i_j \}_{0 \leq j < 2p -1}` in the sub-interval :math:`Q = [\eta_\mu , \eta_\nu]` given by:

       * Clamped: 

       .. math:: 

            Q = \left\{\begin{array}{lr}
            [\eta_p = 0, \eta_{p+1}], & i = 0 \,,\\
            {[\eta_p = 0, \eta_{p+i}]}, & 0 < i < p-1\,,\\
            {[\eta_{i+1}, \eta_{i+p}]}, & p-1 \leq i \leq \hat{n}_N - p\,,\\
            {[\eta_{i+1}, \eta_{\hat{n}_N} = 1]}, &  \hat{n}_N - p < i < \hat{n}_N -1\,,\\
            {[\eta_{\hat{n}_N -1}, \eta_{\hat{n}_N} = 1]}, & i = \hat{n}_N -1 \,.
            \end{array} \; \right .

       * Periodic: 

       .. math::

            Q = [\eta_{i + 1}, \eta_{i + p}] \:\:\:\:\: \forall \:\: i.

       * In the periodic case the point set :math:`\{ x^i_j \}_{0 \leq j < 2p -1}` is then the union of the :math:`p` knots in :math:`Q` plus their :math:`p-1` mid-points.

    2. Determine the "local coefficients" :math:`(f_k)_{k=\mu-p}^{\nu-1} \in \mathbb R^{\nu - \mu +p}` by solving
    the local interpolation problem

    .. math::

        \sum_{k = \mu - p}^{\nu -1} f_k N^p_k(x^i_j) = f(x^i_j),\qquad \forall j \in \{0, ..., \nu - \mu +p -1\} .


    3. Set :math:`\lambda_i(f) = f_i`.

    Solving the local interpolation problem in step 2 means that :math:`\lambda_i(f)` can be written as a 
    linear combination of :math:`f(x^i_j)`

    .. math::

        \lambda_i(f) = \sum_{j=0}^{\nu - \mu +p-1}\omega^i_j f(x^i_j)\,,

    where :math:`\omega^i` is the :math:`i`-th line of the inverse collocation matrix 
    :math:`\omega = C^{-1} \in \mathbb R^{(\nu - \mu +p)\times (\nu - \mu +p)}` with :math:`C_{jk} = N^p_k(x^i_j)`. 

    On the other hand, the histopolation operator is defined by

    .. math::

        H^{p-1}f := \sum_{i=0}^{\hat{n}_N -1} \tilde{\lambda}_i(f) D^{p-1}_i\,.

    For the periodic case the FEEC coefficients :math:`\tilde{\lambda}_i(f)` are computed with

    .. math::

        \tilde{\lambda}_i(f) = \sum_{j=0}^{2p-1}\tilde{\omega}^i_j \int_{x^i_j}^{x^i_{j+1}}f(t)dt,
        
    with the weights given by

    .. math::

        \tilde{\omega}^i_j = \left\{\begin{array}{lr}
        \omega^i_0, & j=0 \,, \\
        \omega^i_0 + \omega^i_1, & j = 1 \,, \\
        \sum_{q=0}^{j}\omega^i_q - \sum_{q=0}^{j-2}\omega^{i+1}_q, & j = 2,...,2p-2 \,, \\
        \sum_{q=0}^{2p-2}\omega^i_q - \sum_{q=0}^{2p-3}\omega^{i+1}_q, &  j= 2p-1 \,.
        \end{array} \; \right . 

    For the clamped case the FEEC coefficients :math:`\tilde{\lambda}_i(f)` are computed with

    .. math::

        \tilde{\lambda}_i(f) = \sum_{j=0}^{4p-5}\tilde{\omega}^i_j \int_{x^i_j}^{x^i_{j+1}}f(t)dt,
    
    if :math:`i=0, \hat{n}_N -2`, the weights are given by

    .. math::

        \tilde{\omega}^i_j = \left\{\begin{array}{lr}
        \sum_{q=0}^j (\omega^i_q - \omega^{i+1}_q), & j=0,...,p-1 \,, \\
        0, &  j= p, ..., 4p-5 \,.
        \end{array} \; \right . 
        
    For :math:`0<i<p-1`, they are obtained from
    
    .. math::
        \tilde{\omega}^i_j = \left\{\begin{array}{lr}
        -\sum_{k=j+1}^{p+i-1} \omega^i_k, & j\leq p+i-2 \,, \\
        0, & j = p+i-1 \,, \\
        \sum_{k=j-p-i+1}^{p+i}\omega^{i+1}_k, &  p+i \leq j \leq 2p+2i-1 \,, \\
        0, & 2p+2i-1<j \leq 4p-5 \,.
        \end{array} \; \right .
        
    For :math:`p-1 \leq i < \hat{n}_N-p`, we use
    
    .. math::
        \tilde{\omega}^i_j = \left\{\begin{array}{lr}
        \omega^i_0, & j=0 \,, \\
        \omega^i_0 + \omega^i_1, & j = 1 \,, \\
        \sum_{q=0}^{j}\omega^i_q - \sum_{q=0}^{j-2}\omega^{i+1}_q, & j = 2,...,2p-2 \,, \\
        \sum_{q=0}^{2p-2}\omega^i_q - \sum_{q=0}^{2p-3}\omega^{i+1}_q, &  j= 2p-1 \,, \\
        0, & j= 2p, ..., 4p-5 \,.
        \end{array} \; \right .
        
    Finally, for :math:`\hat{n}_N-p\leq i < \hat{n}_N-2`, we have
    
    .. math::
        \tilde{\omega}^i_j = \left\{\begin{array}{lr}
        \sum_{k=0}^{j}\omega^i_k, & j\leq \hat{n}_N+p-i-3 \,, \\
        0, & j = \hat{n}_N+p-i-2 \,, \\
        -\sum_{k=0}^{j-\hat{n}_N-p+i+1}\omega^{i+1}_k, &  \hat{n}_N+p-i-1 \leq j \leq 2\hat{n}_N+2p-2i-5 \,, \\
        0, & j= 2\hat{n}_N+2p-2i-4, ..., 4p-5 \,.
        \end{array} \; \right .

    Furthermore, in the particular case :math:`p=1`, the weights are given by

    .. math::

        \tilde{\omega}^i_j = \omega^i_0 , \:\:\:\: j=0,1.

    The integration points :math:`\{x^i_j\}` are the same as the quasi-interpolation points. 
    Except in the case :math:`p=1, n=1` with periodic boundary conditions, in which they are :math:`\{0,0.5,1\}`. 


    Parameters:
    -----------
    space_id : str
        One of "H1", "Hcurl", "Hdiv", "L2" or "H1vec".

    space_key : str
        One of "0", "1", "2", "3" or "v".

    fem_space : FemSpace
        FEEC space into which the functions shall be projected.

    pts : Tuple of xp.array
        Tuple (or nested tuple for BlockVectors) of 2D arrays with the quasi-interpolation points 
        (or Gauss-Legendre quadrature points for histopolation). 
        In format [spatial direction](B-spline index, point) for StencilVector spaces 
        or [vector component][spatial direction](B-spline index, point) for BlockVector spaces.

    wts : Tuple of xp.array
        3D (4D for BlockVectors) tuple of 2D array with the Gauss-Legendre quadrature weights 
        (full of ones for interpolation). 
        In format [spatial direction](B-spline index, point) for StencilVector spaces 
        or [vector component][spatial direction](B-spline index, point) for BlockVector spaces.

    wij : list of xp.array
        List of 2D arrays for the coefficients :math:`\omega_j^i` obtained by inverting the local collocation matrix. 
        Use for obtaining the FE coefficients of a function via interpolation. 
        In format [spatial direction](B-spline index, point).

    whij : list of xp.array
        List of 2D arrays for the coefficients :math:`\hat{\omega}_j^i` obtained from the :math:`\omega_j^i`. 
        Use for obtaining the FE coefficients of a function via histopolation. 
        In format [spatial direction](D-spline index, point).

    fem_space_B : TensorFemSpace
        FEEC space for the zero forms. 

    fem_space_D : TensorFemSpace
        FEEC space for the three forms.
    """

    def __init__(
        self,
        space_id: str,
        space_key: str,
        fem_space: FemSpace,
        pts: tuple,
        wts: tuple,
        wij: list,
        whij: list,
        fem_space_B: TensorFemSpace,
        fem_space_D: TensorFemSpace,
    ):
        assert space_id in ("H1", "Hcurl", "Hdiv", "L2", "H1vec")

        # The setup loops over points, splines and rows one by one: it runs on host arrays with the pyccel kernels,
        # also on the CuPy backend. Then the arrays the kernels take are converted to the active backend.
        with xp.use_backend("numpy"):
            self._setup(space_id, space_key, fem_space, pts, wts, wij, whij, fem_space_B, fem_space_D)
        self._create_kernel_arguments()

    def _setup(
        self,
        space_id: str,
        space_key: str,
        fem_space: FemSpace,
        pts: tuple,
        wts: tuple,
        wij: list,
        whij: list,
        fem_space_B: TensorFemSpace,
        fem_space_D: TensorFemSpace,
    ):
        """Compute everything the projector needs, as host arrays (see the class docstring for the parameters)."""

        self._space_id = space_id
        self._space_key = space_key

        # I need to transform the space_key into an int so I can pass it to pyccel kernels as an input, since it does not support strings.
        if space_key == "v":
            self._space_key_int = 4
        else:
            self._space_key_int = int(space_key)

        self._fem_space = fem_space
        # codomain
        self._coeff_space = fem_space.coeff_space

        self._pts = pts
        self._wts = wts
        self._wij = wij
        self._whij = whij

        # FE space of zero forms. That means that we have B-splines in all three spatial directions.
        Bspaces_1d = [fem_space_B.spaces]
        self._B_nbasis = xp.array([space.nbasis for space in Bspaces_1d[0]])

        # Degree of the B-spline space, not to be confused with the degrees given by fem_space.spaces.degree since depending on the situation it will give the D-spline degree instead
        self._degree = xp.zeros(3, dtype=int)
        for i, space in enumerate(fem_space_B.spaces):
            self._degree[i] = space.degree

        # FE space of three forms. That means that we have D-splines in all three spatial directions.
        Dspaces_1d = [fem_space_D.spaces]
        D_nbasis = xp.array([space.nbasis for space in Dspaces_1d[0]])

        self._periodic = []

        for space in fem_space.spaces:
            self._periodic.append(space.periodic)
        self._periodic = xp.array(self._periodic)

        if isinstance(fem_space, TensorFemSpace):
            # The comm, rank and size are only necessary for debugging. In particular, for printing stuff
            self._comm = self._coeff_space.cart.comm
            if self._comm is None:
                self._rank = 0
                self._size = 1
            else:
                self._rank = self._comm.Get_rank()
                self._size = self._comm.Get_size()

            # We get the start and endpoint for each sublist in out
            self._starts = xp.array(self.coeff_space.starts)
            self._ends = xp.array(self.coeff_space.ends)

            # We compute the number of FE coefficients the current MPI rank is responsible for
            self._loc_num_coeff = xp.array([self._ends[i] + 1 - self._starts[i] for i in range(3)], dtype=int)

            # We get the pads
            self._pds = xp.array(self.coeff_space.pads)
            # We get the number of spaces we have
            self._nsp = 1

            self._localpts = []
            self._index_translation = []
            self._inv_index_translation = []
            self._original_pts_size = xp.zeros((3), dtype=int)

        elif isinstance(fem_space, VectorFemSpace):
            # The comm, rank and size are only necessary for debugging. In particular, for printing stuff
            self._comm = self._coeff_space.spaces[0].cart.comm
            if self._comm is None:
                self._rank = 0
                self._size = 1
            else:
                self._rank = self._comm.Get_rank()
                self._size = self._comm.Get_size()

            # we collect all starts and ends in two big lists
            self._starts = xp.array([vi.starts for vi in self.coeff_space.spaces])
            self._ends = xp.array([vi.ends for vi in self.coeff_space.spaces])

            # We compute the number of FE coefficients the current MPI rank is responsible for
            self._loc_num_coeff = xp.array(
                [[self._ends[h][i] + 1 - self._starts[h][i] for i in range(3)] for h in range(3)],
                dtype=int,
            )

            # We collect the pads
            self._pds = xp.array([vi.pads for vi in self.coeff_space.spaces])
            # We get the number of space we have
            self._nsp = len(self.coeff_space.spaces)

            # We define a list in which we shall append the index_translation for each block direction
            self._index_translation = [[], [], []]
            # We define a list in which we shall append the inv_index_translation for each block direction
            self._inv_index_translation = [[], [], []]

            # We define a list in which we shall append the meshgrid for each block direction
            self._meshgrid = []

            # We define a list in which we shall append the local_pts for each block direction
            self._localpts = [[], [], []]

            # Here we will store the global number of points for each block entry and for each spatial direction.
            self._original_pts_size = [xp.zeros((3), dtype=int), xp.zeros((3), dtype=int), xp.zeros((3), dtype=int)]

            # This will be a list of three elements (the first one for the first block element, the second one for the second block element, ...), each one being a list with three arrays,
            # each array will contain the B-spline indices of the corresponding spatial direction for which this MPI rank has to store at least one non-zero FE coefficient for the storage of the
            # BasisProjectionOperator
            self._Basis_functions_indices_block_B = []
            # Same as above but for D-splines
            self._Basis_functions_indices_block_D = []
            # Each list contains three dictionaries (one per block entry), look for translation_indices_B_or_D_splines_0 to know what each one is
            self._translation_indices_block_B_or_D_splines = [[], [], []]
            # Each list contains three dictionaries (one per block entry), look for values_B_or_D_splines_0 to know what each one is.
            self._values_block_B_or_D_splines = [[], [], []]
            # Each list contains three dictionaries (one per block entry), look for rows_B_or_D_splines_0 to know what each one is.
            self._rows_block_B_or_D_splines = [[], [], []]
            # Each list contains three dictionaries (one per block entry), look for rowe_B_or_D_splines_0 to know what each one is.
            self._rowe_block_B_or_D_splines = [[], [], []]
            # Each list contains three dictionaries (one per block entry), look for are_zero_B_or_D_splines_0 to know what each one is.
            self._are_zero_block_B_or_D_splines = [[], [], []]

            # self._Basis_function_indices_agreggated_B[i][j] = -1 if the jth B-spline is not necessary for any of the three block entries in the ith spatial direction, otherwise it is 0
            self._Basis_function_indices_agreggated_B = [-1 * xp.ones(nbasis, dtype=int) for nbasis in self._B_nbasis]
            self._Basis_function_indices_agreggated_D = [-1 * xp.ones(nbasis, dtype=int) for nbasis in D_nbasis]
        else:
            raise TypeError(f"{fem_space =} is not of type FemSpace.")

        if isinstance(fem_space, TensorFemSpace):
            if space_id == "H1":
                # List of list that tell us for each spatial direction whether we have Interpolation or Histopolation.
                IoH_for_indices = ["I", "I", "I"]
                # Same list as before but with bools instead of chars
                self._IoH = xp.array([False, False, False], dtype=bool)
                # We make a list with the interpolation/histopolation weights we need for each block and each direction.
                self._geo_weights = [self._wij[0], self._wij[1], self._wij[2]]

            elif space_id == "L2":
                IoH_for_indices = ["H", "H", "H"]
                self._IoH = xp.array([True, True, True], dtype=bool)
                self._geo_weights = [self._whij[0], self._whij[1], self._whij[2]]

            lenj1, lenj2, lenj3 = get_local_problem_size(self._periodic, self._degree, self._IoH)

            lenj = [lenj1, lenj2, lenj3]

            self._shift = xp.array([0, 0, 0], dtype=int)
            compute_shifts(self._IoH, self._degree, self._B_nbasis, self._shift)

            split_points(
                IoH_for_indices,
                lenj,
                self._shift,
                self._pts[0],
                self._starts,
                self._ends,
                self._degree,
                self._B_nbasis,
                self._periodic,
                self._wij,
                self._whij,
                self._localpts,
                self._original_pts_size,
                self._index_translation,
                self._inv_index_translation,
            )

            # We want to build the meshgrid for the evaluation of the degrees of freedom so it only contains the evaluation points that each specific MPI rank is actually going to use.
            self._meshgrid = xp.meshgrid(
                *[pt for pt in self._localpts],
                indexing="ij",
            )

            #####
            # The following is only necesary for building BasisProjectionOperators
            #####

            # To facilitate the construction of BasisProjectionOperators we want to evaluate all B-splines and D-splines that are not zero at these points so we can use this information at the time of assembling the
            # BasisProjectionOperator.
            # The FE coefficients that belong to our current MPI rank tell us which rows of the StencilMatrix representing the BasisProjectionOperator will belong to this MPI rank. On top of that due to the local support
            # of B and D splines only a handful of columns will be nonzero; that is, only a handful of basis functions must be evaluated for each row. In the following code lines we write down the indices of the basis
            # functions this MPI rank will need to assemble the BasisprojectionOperator.

            # This will be a list with three arrays, each array will contain the B-spline indices of the corresponding spatial direction for which this MPI rank has to store at least one non-zero FE coefficient for the storage of the
            # BasisProjectionOperator
            self._Basis_functions_indices_B = []

            get_non_zero_B_spline_indices(
                self._periodic,
                IoH_for_indices,
                self._degree,
                self._B_nbasis,
                self._starts,
                self._ends,
                self._Basis_functions_indices_B,
            )

            # Now let us get the D-spline indices for which an MPI rank has non-zeros

            self._Basis_functions_indices_D = []

            get_non_zero_D_spline_indices(
                self._periodic,
                IoH_for_indices,
                self._degree,
                D_nbasis,
                self._starts,
                self._ends,
                self._Basis_functions_indices_D,
            )

            # We also need an index translation list that given the Basis function index tell us at which entry of self._Basis_functions_indices_B(or D) that index is found.
            (
                self._translation_indices_B_or_D_splines_0,
                self._translation_indices_B_or_D_splines_1,
                self._translation_indices_B_or_D_splines_2,
            ) = build_translation_list_for_non_zero_spline_indices(
                self._B_nbasis,
                D_nbasis,
                self._Basis_functions_indices_B,
                self._Basis_functions_indices_D,
                space_id,
            )

            # Now that we know which B and D-splines will be needed for the MPI rank to assemble its portion of the BasisProjectionOperator we must evaluate each one of them over all our evaluation
            # points. Luckily we already have all the evaluation points this MPI rank needs stored in self._localpts. Let us build three dictionaries with two lists in which we store the values of each
            # relevant B and D-spline at each relevant evaluation point.
            self._values_B_or_D_splines_0, self._values_B_or_D_splines_1, self._values_B_or_D_splines_2 = (
                evaluate_relevant_splines_at_relevant_points(
                    self._localpts,
                    Bspaces_1d,
                    Dspaces_1d,
                    self._Basis_functions_indices_B,
                    self._Basis_functions_indices_D,
                )
            )

            # We want to know exaclty for which rows (between starts and ends) each basis function found in self._Basis_functions_indices_B(D) are going to produce a non-zero entry in the BasisProjectionOperatorLocal
            # so we can save a significant amount of computations in the solve method.
            # In the following dictionaries we have two entries, one for B and one for D-splines, each entry is a list of arrays. For instance in self._rows_B_or_D_splines_0["B"]
            # the i-th array represents the start indices of rows for which the B-spline with index self._Basis_functions_indices_B[0][i] produces non-zero entries in the BasisProjectionOperatorLocal,
            # while in self._rowe_B_or_D_splines_0["B"] the ith array represents the end indices of rows.
            (
                self._rows_B_or_D_splines_0,
                self._rows_B_or_D_splines_1,
                self._rows_B_or_D_splines_2,
                self._rowe_B_or_D_splines_0,
                self._rowe_B_or_D_splines_1,
                self._rowe_B_or_D_splines_2,
            ) = determine_non_zero_rows_for_each_spline(
                self._Basis_functions_indices_B,
                self._Basis_functions_indices_D,
                self._starts,
                self._ends,
                self._degree,
                self._B_nbasis,
                D_nbasis,
                self._periodic,
                self._IoH,
            )

            if space_id == "L2":
                # Finally we want a list where each entry shall tell us if a given B or D spline evaluated at all Gauss-Legandre quadrature points that definfe one histopolation interval
                # are zero. In this way we can skip them during the dofs evaluation.
                self._are_zero_B_or_D_splines_0, self._are_zero_B_or_D_splines_1, self._are_zero_B_or_D_splines_2 = (
                    is_spline_zero_at_quadrature_points(
                        self._Basis_functions_indices_B,
                        self._Basis_functions_indices_D,
                        self._localpts,
                        self._degree,
                        [self._values_B_or_D_splines_0, self._values_B_or_D_splines_1, self._values_B_or_D_splines_2],
                        [
                            self._translation_indices_B_or_D_splines_0,
                            self._translation_indices_B_or_D_splines_1,
                            self._translation_indices_B_or_D_splines_2,
                        ],
                        self._IoH,
                    )
                )

        elif isinstance(fem_space, VectorFemSpace):
            self._shift = [xp.array([0, 0, 0], dtype=int) for _ in range(3)]
            if space_id == "H1vec":
                # List of list that tell us for each block entry and for each spatial direction whether we have Interpolation or Histopolation.
                IoH_for_indices = [["I", "I", "I"], ["I", "I", "I"], ["I", "I", "I"]]
                # Same list as before but with bools instead of chars
                self._IoH = [
                    xp.array([False, False, False], dtype=bool),
                    xp.array(
                        [False, False, False],
                        dtype=bool,
                    ),
                    xp.array([False, False, False], dtype=bool),
                ]
                # We make a list with the interpolation/histopolation weights we need for each block and each direction.
                self._geo_weights = [[self._wij[0], self._wij[1], self._wij[2]] for _ in range(3)]

            elif space_id == "Hcurl":
                IoH_for_indices = [["H", "I", "I"], ["I", "H", "I"], ["I", "I", "H"]]
                self._IoH = [
                    xp.array([True, False, False], dtype=bool),
                    xp.array(
                        [False, True, False],
                        dtype=bool,
                    ),
                    xp.array([False, False, True], dtype=bool),
                ]
                self._geo_weights = [
                    [self._whij[0], self._wij[1], self._wij[2]],
                    [
                        self._wij[0],
                        self._whij[1],
                        self._wij[2],
                    ],
                    [self._wij[0], self._wij[1], self._whij[2]],
                ]

            elif space_id == "Hdiv":
                IoH_for_indices = [["I", "H", "H"], ["H", "I", "H"], ["H", "H", "I"]]
                self._IoH = [
                    xp.array([False, True, True], dtype=bool),
                    xp.array(
                        [True, False, True],
                        dtype=bool,
                    ),
                    xp.array([True, True, False], dtype=bool),
                ]
                self._geo_weights = [
                    [self._wij[0], self._whij[1], self._whij[2]],
                    [
                        self._whij[0],
                        self._wij[1],
                        self._whij[2],
                    ],
                    [self._whij[0], self._whij[1], self._wij[2]],
                ]

            for h in range(self._nsp):
                lenj1, lenj2, lenj3 = get_local_problem_size(self._periodic[0], self._degree, self._IoH[h])

                lenj = [lenj1, lenj2, lenj3]

                compute_shifts(self._IoH[h], self._degree, self._B_nbasis, self._shift[h])

                split_points(
                    IoH_for_indices[h],
                    lenj,
                    self._shift[h],
                    self._pts[h],
                    self._starts[h],
                    self._ends[h],
                    self._degree,
                    self._B_nbasis,
                    self._periodic[0],
                    self._wij,
                    self._whij,
                    self._localpts[h],
                    self._original_pts_size[h],
                    self._index_translation[h],
                    self._inv_index_translation[h],
                )

                # meshgrid for h component
                self._meshgrid.append(
                    xp.meshgrid(
                        *[pt for pt in self._localpts[h]],
                        indexing="ij",
                    ),
                )

                #####
                # The following is only necesary for building BasisProjectionOperators
                #####

                # To facilitate the construction of BasisProjectionOperators we want to evaluate all B-splines and D-splines that produce non-zero entries in the BasisProjectionOperatorLocal matrix.
                # The FE coefficients that belong to our current MPI rank tell us which rows of the StencilMatrix representing the BasisProjectionOperator will belong to this MPI rank. On top of that
                # due to the local support of B and D splines only a handful of columns will be nonzero; that is, only a handful of basis functions must be evaluated for each row. In the following
                # code lines we write down the indices of the basis functions this MPI rank will need to assemble the BasisprojectionOperator.

                # This will be a list with three arrays, each array will contain the B-spline indices of the corresponding spatial direction for which this MPI rank has to store at least one non-zero
                # FE coefficient for the storage of the BasisProjectionOperator

                self._Basis_functions_indices_B = []
                get_non_zero_B_spline_indices(
                    self._periodic[h],
                    IoH_for_indices[h],
                    self._degree,
                    self._B_nbasis,
                    self._starts[h],
                    self._ends[h],
                    self._Basis_functions_indices_B,
                )
                self._Basis_functions_indices_block_B.append(
                    self._Basis_functions_indices_B,
                )

                # Now let us get the D-spline indices for which an MPI rank has non-zeros

                self._Basis_functions_indices_D = []
                get_non_zero_D_spline_indices(
                    self._periodic[h],
                    IoH_for_indices[h],
                    self._degree,
                    D_nbasis,
                    self._starts[h],
                    self._ends[h],
                    self._Basis_functions_indices_D,
                )
                self._Basis_functions_indices_block_D.append(
                    self._Basis_functions_indices_D,
                )

                # We also need an index translation list that given the Basis function index tell us at which entry of self._Basis_functions_indices_B(or D) that index is found.
                (
                    self._translation_indices_B_or_D_splines_0,
                    self._translation_indices_B_or_D_splines_1,
                    self._translation_indices_B_or_D_splines_2,
                ) = build_translation_list_for_non_zero_spline_indices(
                    self._B_nbasis,
                    D_nbasis,
                    self._Basis_functions_indices_B,
                    self._Basis_functions_indices_D,
                    space_id,
                    self._Basis_function_indices_agreggated_B,
                    self._Basis_function_indices_agreggated_D,
                )

                self._translation_indices_block_B_or_D_splines[0].append(
                    self._translation_indices_B_or_D_splines_0,
                )
                self._translation_indices_block_B_or_D_splines[1].append(
                    self._translation_indices_B_or_D_splines_1,
                )
                self._translation_indices_block_B_or_D_splines[2].append(
                    self._translation_indices_B_or_D_splines_2,
                )

                # Now that we know which B and D-splines will be needed for the MPI rank to assemble its portion of the BasisProjectionOperator we must evaluate each one of them over all our evaluation points.
                # Luckily we already have all the evaluation points this MPI rank needs store in self._localpts[0]. Let us build a dictionary with two lists in which we store the values of each relevant B and
                # D-spline at each relevant evaluation point.
                self._values_B_or_D_splines_0, self._values_B_or_D_splines_1, self._values_B_or_D_splines_2 = (
                    evaluate_relevant_splines_at_relevant_points(
                        self._localpts[h],
                        Bspaces_1d,
                        Dspaces_1d,
                        self._Basis_functions_indices_B,
                        self._Basis_functions_indices_D,
                    )
                )

                self._values_block_B_or_D_splines[0].append(
                    self._values_B_or_D_splines_0,
                )
                self._values_block_B_or_D_splines[1].append(
                    self._values_B_or_D_splines_1,
                )
                self._values_block_B_or_D_splines[2].append(
                    self._values_B_or_D_splines_2,
                )

                # We want to know exaclty for which rows (between starts and ends) each basis function found in self._Basis_functions_indices_B(D) are going to produce non-zero entry in the BasisProjectionOperatorLocal
                # so we can save a significant amount of computations in the solve method.
                # In the following dictionaries we have two entries, one for B and one for D-splines, each entry is a list of arrays. For instance in self._rows_B_or_D_splines_0["B"]
                # the i-th array represents the start indices of rows for which the B-spline with index self._Basis_functions_indices_B[0][i] produces non-zero entries in the BasisProjectionOperatorLocal,
                # while in self._rowe_B_or_D_splines_0["B"] the ith array represents the end indices of rows.
                (
                    self._rows_B_or_D_splines_0,
                    self._rows_B_or_D_splines_1,
                    self._rows_B_or_D_splines_2,
                    self._rowe_B_or_D_splines_0,
                    self._rowe_B_or_D_splines_1,
                    self._rowe_B_or_D_splines_2,
                ) = determine_non_zero_rows_for_each_spline(
                    self._Basis_functions_indices_B,
                    self._Basis_functions_indices_D,
                    self._starts[h],
                    self._ends[h],
                    self._degree,
                    self._B_nbasis,
                    D_nbasis,
                    self._periodic[h],
                    self._IoH[h],
                )

                self._rows_block_B_or_D_splines[0].append(
                    self._rows_B_or_D_splines_0,
                )
                self._rows_block_B_or_D_splines[1].append(
                    self._rows_B_or_D_splines_1,
                )
                self._rows_block_B_or_D_splines[2].append(
                    self._rows_B_or_D_splines_2,
                )

                self._rowe_block_B_or_D_splines[0].append(
                    self._rowe_B_or_D_splines_0,
                )
                self._rowe_block_B_or_D_splines[1].append(
                    self._rowe_B_or_D_splines_1,
                )
                self._rowe_block_B_or_D_splines[2].append(
                    self._rowe_B_or_D_splines_2,
                )

            # Similar to self._Basis_function_indices_agreggated_B but instead of marking the presence of a B-spline index with -1 or 0, we simply put on the list the present B-splines, and
            # skip those who are not present
            self._Basis_function_indices_mark_B, self._Basis_function_indices_mark_D = (
                get_splines_that_are_relevant_for_at_least_one_block(
                    self._Basis_function_indices_agreggated_B,
                    self._Basis_function_indices_agreggated_D,
                )
            )

            if space_id == "Hcurl" or space_id == "Hdiv":
                for h in range(self._nsp):
                    # Finally we want a list where each entry shall tell us if a given B or D spline evaluated at all Gauss-Legandre quadrature points that definfe one histopolation interval
                    # are zero. In this way we can skip them during the dofs evaluation.
                    # For this case we do not need to check if the quadrature points in the direction e1, e2 are all zero, since in this direction we have interpolation, and just reading
                    # the value of the basis function will suffice. Still we create the dictionary and append it to self._are_zero_block_B_or_D_splines[1] for the sake of uniformity.
                    (
                        self._are_zero_B_or_D_splines_0,
                        self._are_zero_B_or_D_splines_1,
                        self._are_zero_B_or_D_splines_2,
                    ) = is_spline_zero_at_quadrature_points(
                        self._Basis_functions_indices_block_B[h],
                        self._Basis_functions_indices_block_D[h],
                        self._localpts[h],
                        self._degree,
                        [
                            self._values_block_B_or_D_splines[0][h],
                            self._values_block_B_or_D_splines[1][h],
                            self._values_block_B_or_D_splines[2][h],
                        ],
                        [
                            self._translation_indices_block_B_or_D_splines[0][h],
                            self._translation_indices_block_B_or_D_splines[1][h],
                            self._translation_indices_block_B_or_D_splines[2][h],
                        ],
                        self._IoH[h],
                    )

                    self._are_zero_block_B_or_D_splines[0].append(
                        self._are_zero_B_or_D_splines_0,
                    )
                    self._are_zero_block_B_or_D_splines[1].append(
                        self._are_zero_B_or_D_splines_1,
                    )
                    self._are_zero_block_B_or_D_splines[2].append(
                        self._are_zero_B_or_D_splines_2,
                    )

    def _create_kernel_arguments(self):
        """Convert the arrays that kernels take from host arrays to arrays of the active backend (on NumPy these are the
        same arrays), and create the arguments for the solve and get_dofs kernels.

        The index ranges, translation lists and local points stay on the host, where Python code reads them.
        """

        def to_backend(array):
            return xp.asarray(array, order="C")

        def splines_to_backend(splines):
            # dictionary with one list of arrays for the B-splines and one for the D-splines
            for kind, arrays in splines.items():
                splines[kind] = [to_backend(array) for array in arrays]

        # pyccel class on NumPy, CUDA class on CuPy
        args_class = CudaLocalProjectorsArguments if xp.get_backend() == "cupy" else LocalProjectorsArguments

        def solve_args(
            IoH,
            shift,
            original_pts_size,
            index_translation,
            starts,
            ends,
            pds,
            periodic,
            geo_weights,
            wts,
            inv_index_translation,
        ):
            return args_class(
                self._space_key_int,
                to_backend(IoH),
                to_backend(shift),
                to_backend(original_pts_size),
                *(to_backend(index_translation[i]) for i in range(3)),
                to_backend(starts),
                to_backend(ends),
                to_backend(pds),
                to_backend(self._B_nbasis),
                to_backend(periodic),
                to_backend(self._degree),
                *(to_backend(geo_weights[i]) for i in range(3)),
                *(to_backend(wts[i]) for i in range(3)),
                *(to_backend(inv_index_translation[i]) for i in range(3)),
            )

        if isinstance(self._fem_space, TensorFemSpace):
            self._meshgrid = [to_backend(points) for points in self._meshgrid]
            self._solve_args = solve_args(
                self._IoH,
                self._shift,
                self._original_pts_size,
                self._index_translation,
                self._starts,
                self._ends,
                self._pds,
                self._periodic,
                self._geo_weights,
                self._wts[0],
                self._inv_index_translation,
            )
            for i in range(3):
                splines_to_backend(getattr(self, f"_values_B_or_D_splines_{i}"))
                splines_to_backend(getattr(self, f"_rows_B_or_D_splines_{i}"))
                splines_to_backend(getattr(self, f"_rowe_B_or_D_splines_{i}"))
                if self._space_id == "L2":
                    splines_to_backend(getattr(self, f"_are_zero_B_or_D_splines_{i}"))
        else:
            self._meshgrid = [[to_backend(points) for points in meshgrid] for meshgrid in self._meshgrid]
            # List with the LocalProjectorsArguments for each value of h = 0,1,2.
            self._solve_args = [
                solve_args(
                    self._IoH[h],
                    self._shift[h],
                    self._original_pts_size[h],
                    self._index_translation[h],
                    self._starts[h],
                    self._ends[h],
                    self._pds[h],
                    self._periodic[0],
                    self._geo_weights[h],
                    self._wts[h],
                    self._inv_index_translation[h],
                )
                for h in range(self._nsp)
            ]
            for block_splines in (
                self._values_block_B_or_D_splines,
                self._rows_block_B_or_D_splines,
                self._rowe_block_B_or_D_splines,
                self._are_zero_block_B_or_D_splines,
            ):
                # one dictionary per spatial direction and block entry
                for direction in block_splines:
                    for splines in direction:
                        splines_to_backend(splines)

    @property
    def space_id(self):
        """The ID of the space (H1, Hcurl, Hdiv, L2 or H1vec)."""
        return self._space_id

    @property
    def space_key(self):
        """The key of the space (0, 1, 2, 3 or v)."""
        return self._space_key

    @property
    def fem_space(self):
        """The Finite Elements spline space"""
        return self._fem_space

    @property
    def coeff_space(self):
        """The vector space underlying the FEM space."""
        return self._coeff_space

    @property
    def pts(self):
        """3D (4D for BlockVectors) tuple of 2D array with the quasi-interpolation points (or Gauss-Legendre quadrature points for histopolation). In format (ns, nb, np) = (spatial direction, B-spline index, point) for StencilVector spaces or (nv,ns, nb, np) = (vector entry,spatial direction, B-spline index, point) for BlockVector spaces."""
        return self._pts

    @property
    def wts(self):
        """3D (4D for BlockVectors) tuple of 2D array with the Gauss-Legendre quadrature points (full of ones for interpolation). In format (ns, nb, np) = (spatial direction, B-spline index, point) for StencilVector spaces or (nv,ns, nb, np) = (vector entry,spatial direction, B-spline index, point) for BlockVector spaces."""
        return self._wts

    @property
    def wij(self):
        r"""List of 2D arrays for the coefficients :math:`\omega_j^i` obtained by inverting the local collocation matrix. Use for obtaining the FE coefficients of a function via interpolation. In format (ns, nb, np) = (spatial direction, B-spline index, point)."""
        return self._wij

    @property
    def whij(self):
        r"""List of 2D arrays for the coefficients :math:`\hat{\omega}_j^i` obtained from the :math:`\omega_j^i`. Use for obtaining the FE coefficients of a function via histopolation. In format (ns, nb, np) = (spatial direction, D-spline index, point)."""
        return self._whij

    def solve(self, rhs, out=None):
        """
        Solves

        Parameters
        ----------
        rhs : numpy array
            The right-hand side of the linear system.

        out : feectools.linalg.basic.vector, optional
            If given, the result will be written into this vector in-place.

        Returns
        -------
        out : feectools.linalg.basic.vector
            Output vector (result of linear system).
        """
        if isinstance(self._fem_space, TensorFemSpace):
            if out is None:
                out = self.coeff_space.zeros()
            else:
                assert isinstance(out, StencilVector)

            solve_local_main_loop(self._solve_args, rhs, out._data)

            # Finally we update the ghost regions
            out.update_ghost_regions()

        elif isinstance(self._fem_space, VectorFemSpace):
            if out is None:
                out = self.coeff_space.zeros()
            else:
                assert isinstance(out, BlockVector)

            for h in range(3):
                solve_local_main_loop(self._solve_args[h], rhs[h], out[h]._data)

            # Finally we update the ghost regions
            for h in range(self._nsp):
                out[h].update_ghost_regions()

        return out

    def solve_weighted(self, rhs, out=None):
        """
        Solves

        Parameters
        ----------
        rhs : numpy array
            The right-hand side of the linear system.

        out : numpy array, optional
            If given, the result will be written into this array in-place.

        Returns
        -------
        out : numpy array
            3d numpy array containing the output vector (result of linear system), only the portion that corresponds to the current MPI rank.
        """

        if isinstance(self._fem_space, TensorFemSpace):
            if out is None:
                out = xp.zeros((self._loc_num_coeff[0], self._loc_num_coeff[1], self._loc_num_coeff[2]), dtype=float)
            else:
                assert xp.shape(out) == (self._loc_num_coeff[0], self._loc_num_coeff[1], self._loc_num_coeff[2])

            solve_local_main_loop_weighted(
                self._solve_args,
                rhs,
                self.get_rowstarts(0),
                self.get_rowstarts(1),
                self.get_rowstarts(2),
                self.get_rowends(0),
                self.get_rowends(1),
                self.get_rowends(2),
                out,
                self.get_values(0),
                self.get_values(1),
                self.get_values(2),
            )

        elif isinstance(self._fem_space, VectorFemSpace):
            if out is None:
                out = []
                for h in range(3):
                    out.append(
                        xp.zeros(
                            (
                                self._loc_num_coeff[h][0],
                                self._loc_num_coeff[h][1],
                                self._loc_num_coeff[h][2],
                            ),
                            dtype=float,
                        ),
                    )

            else:
                assert len(out) == 3
                for h in range(3):
                    assert xp.shape(out[h]) == (
                        self._loc_num_coeff[h][0],
                        self._loc_num_coeff[h][1],
                        self._loc_num_coeff[h][2],
                    )

                # In this case for the solve_local_main_loop_weighted to function properly we must make sure before hand to set to zero
                # the out block for which do_nothing tell us before hand they shall be zero.
                for h in range(3):
                    if self._do_nothing[h] == 1:
                        out[h] = xp.zeros(
                            (
                                self._loc_num_coeff[h][0],
                                self._loc_num_coeff[h][1],
                                self._loc_num_coeff[h][2],
                            ),
                            dtype=float,
                        )

            for h in range(3):
                if self._do_nothing[h] == 0:
                    solve_local_main_loop_weighted(
                        self._solve_args[h],
                        rhs[h],
                        self.get_rowstarts(
                            0,
                            h,
                        ),
                        self.get_rowstarts(1, h),
                        self.get_rowstarts(2, h),
                        self.get_rowends(0, h),
                        self.get_rowends(
                            1,
                            h,
                        ),
                        self.get_rowends(2, h),
                        out[h],
                        self.get_values(0, h),
                        self.get_values(1, h),
                        self.get_values(2, h),
                    )

        return out

    def get_dofs(self, fun, dofs=None):
        """
        Builds 3D numpy array with the evaluation of the right-hand-side
        """
        if self._space_key == "0":
            f_eval = fun(*self._meshgrid)

        elif self._space_key == "1" or self._space_key == "2":
            f_eval = []
            for h in range(3):
                # Case in which fun is one function with three outputs.
                if callable(fun):
                    # Evaluation of the function to compute the h component
                    fh = fun(*self._meshgrid[h])[h]
                # Case in which fun is a list of three functions, each one with one output.
                else:
                    assert len(fun) == 3, f"List input only for vector-valued spaces of size 3, but {len(fun) =}."
                    # Evaluation of the function to compute the h component
                    fh = fun[h](*self._meshgrid[h])

                # Array into which we will write the Dofs.
                f_eval_aux = xp.zeros(tuple(dim.shape[0] for dim in self._localpts[h]))

                # For 1-forms
                if self._space_key == "1":
                    get_dofs_local_1_form_ec_component(self._solve_args[h], fh, f_eval_aux, h)
                # For 2-forms
                else:
                    get_dofs_local_2_form_ec_component(self._solve_args[h], fh, f_eval_aux, h)

                f_eval.append(f_eval_aux)

        elif self._space_key == "3":
            f_eval = xp.zeros(tuple(dim.shape[0] for dim in self._localpts))
            # Evaluation of the function at all Gauss-Legendre quadrature points
            faux = fun(*self._meshgrid)
            get_dofs_local_3_form(self._solve_args, faux, f_eval)

        elif self._space_key == "v":
            f_eval = []
            # Case in which fun is one function with three outputs.
            if callable(fun):
                for h in range(3):
                    f0, f1, f2 = fun(*self._meshgrid[h])
                    f_eval.append((f0, f1, f2)[h])
            # Case in which fun is a list of three functions, each one with one output.
            else:
                assert (
                    len(
                        fun,
                    )
                    == 3
                ), f"List input only for vector-valued spaces of size 3, but {len(fun) =}."
                for h in range(3):
                    f_eval.append(fun[h](*self._meshgrid[h]))

        else:
            raise Exception(
                "Uknown space. It must be either H1, Hcurl, Hdiv, L2 or H1vec.",
            )

        return f_eval

    def get_dofs_weighted(self, fun, dofs=None, first_go=True, pre_computed_dofs=None):
        """
        Builds 3D numpy array with the evaluation of the right-hand-side.
        """
        if self._space_key == "0":
            if first_go:
                pre_computed_dofs = [fun(*self._meshgrid)]

        elif self._space_key == "1" or self._space_key == "2":
            assert len(fun) == 3, f"List input only for vector-valued spaces of size 3, but {len(fun) =}."

            self._do_nothing = [0, 0, 0]
            f_eval = []

            # If this is the first time this rank has to evaluate the weights degrees of freedom we declare the list where to store them.
            if first_go:
                pre_computed_dofs = []

            for h in range(3):
                # Evaluation of the function to compute the h component
                if first_go:
                    pre_computed_dofs.append(fun[h](*self._meshgrid[h]))

                # Array into which we will write the Dofs.
                f_eval_aux = xp.zeros(tuple(dim.shape[0] for dim in self._localpts[h]))

                # We check if the current set of basis functions is not one of those we have to compute in the current MPI rank.
                if (
                    self.get_translation_b(0, h) == -1
                    or self.get_translation_b(1, h) == -1
                    or self.get_translation_b(2, h) == -1
                ):
                    # We should do nothing here
                    self._do_nothing[h] = 1
                elif self._space_key == "1":
                    get_dofs_local_1_form_ec_component_weighted(
                        self._solve_args[h],
                        pre_computed_dofs[h],
                        self.get_values(
                            0,
                            h,
                        ),
                        self.get_values(1, h),
                        self.get_values(2, h),
                        self.get_are_zero(h, h),
                        f_eval_aux,
                        h,
                    )
                else:
                    # ind1 and ind2 are the indices of the two directions with histopolation, ind1 must be smaller than ind2.
                    (ind1, ind2) = [(1, 2), (0, 2), (0, 1)][h]
                    get_dofs_local_2_form_ec_component_weighted(
                        self._solve_args[h],
                        pre_computed_dofs[h],
                        self.get_values(
                            0,
                            h,
                        ),
                        self.get_values(1, h),
                        self.get_values(2, h),
                        self.get_are_zero(ind1, h),
                        self.get_are_zero(ind2, h),
                        f_eval_aux,
                        h,
                    )

                f_eval.append(f_eval_aux)

        elif self._space_key == "3":
            f_eval = xp.zeros(tuple(dim.shape[0] for dim in self._localpts))
            # Evaluation of the function at all Gauss-Legendre quadrature points
            if first_go:
                pre_computed_dofs = [fun(*self._meshgrid)]

            get_dofs_local_3_form_weighted(
                self._solve_args,
                pre_computed_dofs[0],
                self.get_values(0),
                self.get_values(
                    1,
                ),
                self.get_values(2),
                self.get_are_zero(0),
                self.get_are_zero(1),
                self.get_are_zero(2),
                f_eval,
            )

        elif self._space_key == "v":
            assert len(fun) == 3, f"List input only for vector-valued spaces of size 3, but {len(fun) =}."

            self._do_nothing = [0, 0, 0]
            for h in range(3):
                # We check if the current set of basis functions is not one of those we have to compute in the current MPI rank.
                if (
                    self.get_translation_b(0, h) == -1
                    or self.get_translation_b(1, h) == -1
                    or self.get_translation_b(2, h) == -1
                ):
                    # We should do nothing here
                    self._do_nothing[h] = 1

            if first_go:
                f_eval = []
                for h in range(3):
                    f_eval.append(fun[h](*self._meshgrid[h]))

        else:
            raise Exception(
                "Uknown space. It must be either H1, Hcurl, Hdiv, L2 or H1vec.",
            )

        if first_go:
            if self._space_key == "0":
                return pre_computed_dofs[0], pre_computed_dofs
            elif self._space_key == "v":
                return f_eval, f_eval
            else:
                return f_eval, pre_computed_dofs
        else:
            if self._space_key == "0":
                return pre_computed_dofs[0]
            elif self._space_key == "v":
                return pre_computed_dofs
            else:
                return f_eval

    def __call__(
        self,
        fun,
        out=None,
        dofs=None,
        weighted=False,
        B_or_D=None,
        basis_indices=None,
        first_go=True,
        pre_computed_dofs=None,
    ):
        """
        Applies projector to given callable(s).

        Parameters
        ----------
        fun : callable | list
            The function to be projected. List of three callables for vector-valued functions.

        out : feectools.linalg.basic.vector, optional
            If given, the result will be written into this vector in-place.

        dofs : feectools.linalg.basic.vector, optional
            If given, the dofs will be written into this vector in-place.

        weighted : bool
            Determines whether the function to be projected should be multiplied by some B or D-splines.
            Should only be used when assembling BasisprojectionOperators.

        B_or_D : list
            List with three strings, each one can be either "B" or "D". They determine if we have B or D-splines in
            each spatial direction for the weighting of the function with the basis functions.

        basis_indices : list
            List with three ints. They determine the index of each basis function with which we are weighting the function.

        first_go : bool
            This parameter is only useful for assembling BasisProjectionOperatorsLocal, that is, only if weighted is set to True.
            If this parameter is true it means we are computing the projection with this particular weights for the first time, if
            set to false it means we computed it once already and we can reuse the dofs evaluation of the weights instead of
            recomputing them.

        pre_computed_dofs : list of xp.arrays
            If we have already computed the evaluation of the weights at the dofs we can pass the arrays with their values here, so
            we do not have to compute them again.

        Returns
        -------
        coeffs : feectools.linalg.basic.vector | xp.array 3D
            The FEM spline coefficients after projection.
        """
        if not weighted:
            return self.solve(self.get_dofs(fun, dofs=dofs), out=out)
        else:
            # We set B_or_D and basis_indices as attributes of the projectors so we can easily access them in the get_rowstarts, get_rowends and get_values functions, where they are needed.
            self._B_or_D = B_or_D
            self._basis_indices = basis_indices

            if first_go:
                # rhs contains the evaluation over the degrees of freedom of the weights multiplied by the basis function
                # rhs_weights contains the evaluation over the degrees of freedom of only the weights
                rhs, rhs_weights = self.get_dofs_weighted(
                    fun,
                    dofs=dofs,
                    first_go=first_go,
                )
                return self.solve_weighted(rhs, out=out), rhs_weights
            else:
                return self.solve_weighted(
                    self.get_dofs_weighted(fun, dofs=dofs, first_go=False, pre_computed_dofs=pre_computed_dofs),
                    out=out,
                )

    def get_translation_b(self, i, h):
        """
        Selects the correct translation index value. The only real functionality of this function is to make the code easier to read by hiding from the user the
        intricate (but necessary) way of accessing this data.

        Parameters
        ----------
        i : int
            Determines for which of three spatial directions we want to get the translation index

        h : int
            Only for BlockVector spaces, determines the blockvector index.

        Returns
        -------
        self._translation_indices_block_B_or_D_splines[i][h][self._B_or_D[i]][self._basis_indices[i]] : int
            index of self._Basis_functions_indices_B(or D) where the B(or D) spline with the label self._basis_indices[i] is stored. This applies for the first i-th spatial direction
            and the h blockvector entry.

        """
        return self._translation_indices_block_B_or_D_splines[i][h][self._B_or_D[i]][self._basis_indices[i]]

    def get_rowstarts(self, i, h=None):
        """
        Selects the correct rowstarts array. The only real functionality of this function is to make the code easier to read by hiding from the user the
        intricate (but necessary) way of accessing this data.

        Parameters
        ----------
        i : int
            Determines for which of three spatial directions we want to get the rowstarts

        h : int
            Only for BlockVector spaces, determines the blockvector index.

        Returns
        -------
        self._rows_B_or_D_splines_i[self._B_or_D[i]][self._translation_indices_B_or_D_splines_i[self._B_or_D[i]][self._basis_indices[i]]] : 1d int array
            Array that tell us for which rows the basis function in the i-th direction produces non-zero entries in the BasisProjectionOperatorLocal matrix.
            This array contains the start indices of said regions.
        """
        if h is None:
            rows_splines = getattr(self, f"_rows_B_or_D_splines_{i}")
            translation_indices = getattr(self, f"_translation_indices_B_or_D_splines_{i}")
            return rows_splines[self._B_or_D[i]][translation_indices[self._B_or_D[i]][self._basis_indices[i]]]
        else:
            return self._rows_block_B_or_D_splines[i][h][self._B_or_D[i]][
                self._translation_indices_block_B_or_D_splines[i][h][self._B_or_D[i]][self._basis_indices[i]]
            ]

    def get_rowends(self, i, h=None):
        """
        Selects the correct rowends array. The only real functionality of this function is to make the code easier to read by hiding from the user the
        intricate (but necessary) way of accessing this data.

        Parameters
        ----------
        i : int
            intiger that determines for which of three spatial directions we want to get the rowends

        h : int
            Only for BlockVector spaces, determines the blockvector index.

        Returns
        -------
        self._rowe_B_or_D_splines_i[self._B_or_D[i]][self._translation_indices_B_or_D_splines_i[self._B_or_D[i]][self._basis_indices[i]]] : 1d int array
            Array that tell us for which rows the basis function in the i-th direction produces non-zero entries in the BasisProjectionOperatorLocal matrix.
            This array contains the end indices of said regions.
        """
        if h is None:
            rowe_splines = getattr(self, f"_rowe_B_or_D_splines_{i}")
            translation_indices = getattr(self, f"_translation_indices_B_or_D_splines_{i}")
            return rowe_splines[self._B_or_D[i]][translation_indices[self._B_or_D[i]][self._basis_indices[i]]]
        else:
            return self._rowe_block_B_or_D_splines[i][h][self._B_or_D[i]][
                self._translation_indices_block_B_or_D_splines[i][h][self._B_or_D[i]][self._basis_indices[i]]
            ]

    def get_values(self, i, h=None):
        """
        Returns array with the evaluated basis function for the i-th direction. The only real functionality of this function is to make the code easier to read by hiding from the user
        the intricate (but necessary) way of accessing this data.

        Parameters
        ----------
        i : int
            intiger that determines for which of three spatial directions we want to get the values.

        h : int
            Only for BlockVector spaces, determines the blockvector index.

        Returns
        -------
        self._values_B_or_D_splines_i[self._B_or_D[i]][self._translation_indices_B_or_D_splines_i[self._B_or_D[i]][self._basis_indices[i]]] : 1d float array
            Array with the evaluated basis function for the i-th direction.
        """
        if h is None:
            values_splines = getattr(self, f"_values_B_or_D_splines_{i}")
            translation_indices = getattr(self, f"_translation_indices_B_or_D_splines_{i}")
            return values_splines[self._B_or_D[i]][translation_indices[self._B_or_D[i]][self._basis_indices[i]]]
        else:
            return self._values_block_B_or_D_splines[i][h][self._B_or_D[i]][
                self._translation_indices_block_B_or_D_splines[i][h][self._B_or_D[i]][self._basis_indices[i]]
            ]

    def get_are_zero(self, i, h=None):
        """
        Selects the correct are_zero array. The only real functionality of this function is to make the code easier to read by hiding from the user the
        intricate (but necessary) way of accessing this data.

        Parameters
        ----------
        i : int
            intiger that determines for which of three spatial directions we want to get the arezero

        h : int
            Only for BlockVector spaces, determines the blockvector index.

        Returns
        -------
        self._are_zero_B_or_D_splines_i[self._B_or_D[i]][self._translation_indices_B_or_D_splines_i[self._B_or_D[i]][self._basis_indices[i]]] : 1d int array
            Array of zeros or ones. A one at index j means that for the set of quadrature points found in self._localpts[i][j] the basis function is not zero
            for at least one of them.
        """
        if h is None:
            are_zero_splines = getattr(self, f"_are_zero_B_or_D_splines_{i}")
            translation_indices = getattr(self, f"_translation_indices_B_or_D_splines_{i}")
            return are_zero_splines[self._B_or_D[i]][translation_indices[self._B_or_D[i]][self._basis_indices[i]]]
        else:
            return self._are_zero_block_B_or_D_splines[i][h][self._B_or_D[i]][
                self._translation_indices_block_B_or_D_splines[i][h][self._B_or_D[i]][self._basis_indices[i]]
            ]


class ProjectorPreconditioner(LinearOperator):
    r"""
    Preconditioner for approximately inverting a (polar) 3d inter-/histopolation matrix via

    .. math::

        (B * P * I * E^T * B^T)^{-1} \approx B * P * I^{-1} * E^T * B^T.

    In case that $P$ and $E$ are identity operators, the solution is exact (pure tensor product case).

    Parameters
    ----------
    projector : CommutingProjector
        The global commuting projector for which the inter-/histopolation matrix shall be inverted.

    transposed : bool, optional
        Whether to invert the transposed inter-/histopolation matrix.

    apply_bc : bool, optional
        Whether to include the boundary operators.
    """

    def __init__(self, projector, transposed=False, apply_bc=False):
        # vector space in tensor product case/polar case
        self._space = projector.I.domain

        self._codomain = projector.I.codomain

        self._dtype = projector.I.dtype

        self._projector = projector

        self._apply_bc = apply_bc

        # save Kronecker solver (needed in solve method)
        self._solver = projector.projector_tensor.solver
        if transposed:
            self._solver = self.solver.transpose()

        self._transposed = transposed

        # save inter-/histopolation matrix to be inverted (with boundary operators if apply_bc=True)
        if transposed:
            self._I = projector.I0T if apply_bc else projector.IT
        else:
            self._I = projector.I0 if apply_bc else projector.I

        self._is_composed = isinstance(self._I, ComposedLinearOperator)

        # temporary vectors for dot product
        if self._is_composed:
            tmp_vectors = []
            for op in self._I.multiplicands[1:]:
                tmp_vectors.append(op.codomain.zeros())

            self._tmp_vectors = tuple(tmp_vectors)
        else:
            self._tmp_vector = self._I.codomain.zeros()

    @property
    def space(self):
        """Stencil-/BlockVectorSpace or PolarDerhamSpace."""
        return self._space

    @property
    def solver(self):
        """KroneckerLinearSolver for exactly inverting tensor product inter-histopolation matrix."""
        return self._solver

    @property
    def transposed(self):
        """Whether to invert the transposed inter-/histopolation matrix."""
        return self._transposed

    @property
    def domain(self):
        """The domain of the linear operator - an element of Vectorspace"""
        return self._space

    @property
    def codomain(self):
        """The codomain of the linear operator - an element of Vectorspace"""
        return self._codomain

    @property
    def dtype(self):
        return self._dtype

    def transpose(self, conjugate=False):
        """
        Returns the transposed operator.
        """
        return ProjectorPreconditioner(self._projector, True, self._apply_bc)

    def solve(self, rhs, out=None):
        """
        Computes (B * P * I^(-1) * E^T * B^T) * rhs, resp. (B * P * I^(-T) * E^T * B^T) * rhs (transposed=True) as an approximation for an inverse inter-/histopolation matrix.

        Parameters
        ----------
        rhs : feectools.linalg.basic.Vector
            The right-hand side vector.

        out : feectools.linalg.basic.Vector, optional
            If given, the output vector will be written into this vector in-place.

        Returns
        -------
        out : feectools.linalg.basic.Vector
            The result of (B * E * M^(-1) * E^T * B^T) * rhs, resp. (B * P * I^(-T) * E^T * B^T) * rhs (transposed=True).
        """

        assert isinstance(rhs, Vector)
        assert rhs.space == self._space

        # successive dot products with all but last operator
        if self._is_composed:
            x = rhs
            for i in range(len(self._tmp_vectors)):
                y = self._tmp_vectors[-1 - i]
                A = self._I.multiplicands[-1 - i]
                if isinstance(A, (StencilMatrix, KroneckerStencilMatrix, BlockLinearOperator)):
                    self.solver.dot(x, out=y)
                else:
                    A.dot(x, out=y)
                x = y

            # last operator
            A = self._I.multiplicands[0]
            if out is None:
                out = A.dot(x)
            else:
                assert isinstance(out, Vector)
                assert out.space == self._space
                A.dot(x, out=out)

        else:
            if out is None:
                out = self.solver.dot(rhs)
            else:
                self.solver.dot(rhs, out=out)
        return out

    def dot(self, v, out=None):
        """Apply linear operator to Vector v. Result is written to Vector out, if provided."""

        assert isinstance(v, Vector)
        assert v.space == self.domain

        # newly created output vector
        if out is None:
            out = self.solve(v)

        # in-place dot-product (result is written to out)
        else:
            assert isinstance(out, Vector)
            assert out.space == self.codomain
            self.solve(v, out=out)

        return out
