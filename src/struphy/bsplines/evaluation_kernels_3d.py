# coding: utf-8

"""
Acccelerated functions for point-wise evaluation of tensor product B-splines.

S(eta1, eta2, eta3) = sum_ijk [ c_ijk * B_i(eta1) * B_j(eta2) * B_k(eta3) ] with c_ijk in R.

Possible combinations for tensor product (BBB):
* (NNN)
* (DNN)
* (NDN)
* (NND)
* (NDD)
* (DND)
* (DDN)
* (DDD)
* (dN/deta N N)
* (N dN/deta N)
* (N N dN/deta)
"""

from numpy import empty, zeros
from pyccel.decorators import stack_array

import struphy.bsplines.bsplines_kernels as bsplines_kernels
import struphy.kernel_arguments.pusher_args_kernels as pusher_args_kernels
import struphy.kernel_arguments.spline_args_kernels as spline_args_kernels  # do not remove; needed to identify dependencies
from struphy.kernel_arguments.pusher_args_kernels import DerhamArguments, DomainArguments
from struphy.kernel_arguments.spline_args_kernels import SplineArguments

#################################
### Single process evaluation ###
#################################


def evaluation_kernel_3d(
    p1: int,
    p2: int,
    p3: int,
    basis1: "float[:]",
    basis2: "float[:]",
    basis3: "float[:]",
    ind1: "int[:]",
    ind2: "int[:]",
    ind3: "int[:]",
    coeff: "float[:,:,:]",
) -> float:
    """
    Summing non-zero contributions of a spline function (serial, needs global arrays).

    Parameters
    ----------
        p1, p2, p3 : int
            Degrees of the univariate splines in each direction.

        basis1, basis2, basis3 : array[float]
            The p + 1 values of non-zero basis splines at one point (eta1, eta2, eta3) in each direction.

        ind1, ind2, ind3 : array[int]
            Global indices of non-vanishing splines in the element of the considered point.

        coeff : array[float]
            The spline coefficients c_ijk.

    Returns
    -------
        spline_value : float
            Value of tensor-product spline at point (eta1, eta2, eta3).
    """

    spline_value = 0.0

    for il1 in range(p1 + 1):
        i1 = ind1[il1]
        for il2 in range(p2 + 1):
            i2 = ind2[il2]
            for il3 in range(p3 + 1):
                i3 = ind3[il3]

                spline_value += coeff[i1, i2, i3] * basis1[il1] * basis2[il2] * basis3[il3]

    return spline_value


@stack_array("b1", "b2", "b3", "bl1", "bl2", "bl3", "br1", "br2", "br3", "tmp1", "tmp2", "tmp3")
def evaluate_3d(
    kind1: int,
    kind2: int,
    kind3: int,
    t1: "float[:]",
    t2: "float[:]",
    t3: "float[:]",
    p1: int,
    p2: int,
    p3: int,
    ind1: "int[:,:]",
    ind2: "int[:,:]",
    ind3: "int[:,:]",
    coeff: "float[:,:,:]",
    eta1: float,
    eta2: float,
    eta3: float,
) -> float:
    """
    Point-wise evaluation of a tensor-product spline (serial, needs global arrays).

    Parameters
    ----------
        kind1, kind2, kind3 : int
            Kind of univariate spline. 1 for B-spline, 2 for M-spline and 3 for derivative of B-spline.

        t1, t2, t3 : array[float]
            Knot vectors of univariate splines.

        p1, p2, p3 : int
            Degrees of univariate splines.

        ind1, ind2, ind3 : array[int]
            Global indices of non-vanishing splines in each element. Can be accessed via (element, local index).

        coeff : array[float]
            The spline coefficients c_ijk.

        eta1, eta2, eta3 : float
            Point of evaluation.

    Returns
    -------
        spline_value: float
            Value of tensor-product spline at point (eta1, eta2, eta3).
    """

    # find knot span indices
    span1 = bsplines_kernels.find_span(t1, p1, eta1)
    span2 = bsplines_kernels.find_span(t2, p2, eta2)
    span3 = bsplines_kernels.find_span(t3, p3, eta3)

    # evaluate non-vanishing basis functions
    b1 = empty(p1 + 1, dtype=float)
    b2 = empty(p2 + 1, dtype=float)
    b3 = empty(p3 + 1, dtype=float)

    bl1 = empty(p1, dtype=float)
    bl2 = empty(p2, dtype=float)
    bl3 = empty(p3, dtype=float)

    br1 = empty(p1, dtype=float)
    br2 = empty(p2, dtype=float)
    br3 = empty(p3, dtype=float)

    tmp1 = zeros(p1 + 1, dtype=int)
    tmp2 = zeros(p2 + 1, dtype=int)
    tmp3 = zeros(p3 + 1, dtype=int)

    # 1st direction
    if kind1 == 1:
        bsplines_kernels.basis_funs(t1, p1, eta1, span1, bl1, br1, b1)
    elif kind1 == 2:
        bsplines_kernels.basis_funs(t1, p1, eta1, span1, bl1, br1, b1)
        bsplines_kernels.scaling(t1, p1, span1, b1)
    elif kind1 == 3:
        bsplines_kernels.basis_funs_1st_der(t1, p1, eta1, span1, bl1, br1, b1)

    # 2nd direction
    if kind2 == 1:
        bsplines_kernels.basis_funs(t2, p2, eta2, span2, bl2, br2, b2)
    elif kind2 == 2:
        bsplines_kernels.basis_funs(t2, p2, eta2, span2, bl2, br2, b2)
        bsplines_kernels.scaling(t2, p2, span2, b2)
    elif kind2 == 3:
        bsplines_kernels.basis_funs_1st_der(t2, p2, eta2, span2, bl2, br2, b2)

    # 3rd direction
    if kind3 == 1:
        bsplines_kernels.basis_funs(t3, p3, eta3, span3, bl3, br3, b3)
    elif kind3 == 2:
        bsplines_kernels.basis_funs(t3, p3, eta3, span3, bl3, br3, b3)
        bsplines_kernels.scaling(t3, p3, span3, b3)
    elif kind3 == 3:
        bsplines_kernels.basis_funs_1st_der(t3, p3, eta3, span3, bl3, br3, b3)

    # sum up non-vanishing contributions
    tmp1[:] = ind1[span1 - p1, :]
    tmp2[:] = ind2[span2 - p2, :]
    tmp3[:] = ind3[span3 - p3, :]
    spline_value = evaluation_kernel_3d(p1, p2, p3, b1, b2, b3, tmp1, tmp2, tmp3, coeff)

    return spline_value


##############################
### Distributed evaluation ###
##############################


def eval_spline_mpi_kernel(
    p1: "int",
    p2: "int",
    p3: "int",
    basis1: "float[:]",
    basis2: "float[:]",
    basis3: "float[:]",
    span1: "int",
    span2: "int",
    span3: "int",
    _data: "float[:,:,:]",
    starts: "int[:]",
) -> float:
    """
    Summing non-zero contributions of a spline function with distributed memory (domain decomposition).

    Parameters
    ----------
        p1, p2, p3 : int
            Degrees of the univariate splines in each direction.

        basis1, basis2, basis3 : array[float]
            The p + 1 values of non-zero basis splines at one point (eta1, eta2, eta3) in each direction.

        span1, span2, span3: int
            Knot span index in each direction.

        _data : array[float]
            The spline coefficients c_ijk of the current process, ie. the _data attribute of a StencilVector.

        starts : array[int]
            Starting indices of current process.

    Returns
    -------
        spline_value : float
            Value of tensor-product spline at point (eta1, eta2, eta3).
    """

    spline_value = 0.0

    for il1 in range(p1 + 1):
        i1 = span1 + il1 - starts[0]
        for il2 in range(p2 + 1):
            i2 = span2 + il2 - starts[1]
            for il3 in range(p3 + 1):
                i3 = span3 + il3 - starts[2]

                spline_value += _data[i1, i2, i3] * basis1[il1] * basis2[il2] * basis3[il3]

    return spline_value


def eval_spline_derivative_mpi_kernel(
    p1: "int",
    p2: "int",
    p3: "int",
    basis1: "float[:]",
    basis2: "float[:]",
    basis3: "float[:]",
    span1: "int",
    span2: "int",
    span3: "int",
    _data: "float[:,:,:]",
    starts: "int[:]",
    direction: "int",
) -> float:
    """
    Kernel for the derivative of a spline in one direction (distributed, domain decomp.).

    Parameters
    ----------
        p1, p2, p3 : int
            Degrees of the univariate splines in each direction.

        basis1, basis2, basis3 : array[float]
            The p + 1 values of non-zero basis splines at one point (eta1, eta2, eta3) in each direction.

        span1, span2, span3: int
            Knot span index in each direction.

        _data : array[float]
            The spline coefficients c_ijk in current process, ie. the _data attribute of a StencilVector.

        starts : array[int]
            Starting indices of current process.

    Returns
    -------
        spline_value : float
            Derivative in one direction of tensor-product spline at point (eta1, eta2, eta3).
    """

    spline_value = 0.0

    if direction == int(1):
        for il1 in range(p1 + 1):
            i1 = span1 + il1 - starts[0]
            for il2 in range(p2 + 1):
                i2 = span2 + il2 - starts[1]
                for il3 in range(p3 + 1):
                    i3 = span3 + il3 - starts[2]

                    spline_value += (
                        (_data[i1 + 1, i2, i3] - _data[i1, i2, i3]) * basis1[il1] * basis2[il2] * basis3[il3]
                    )

    if direction == int(2):
        for il1 in range(p1 + 1):
            i1 = span1 + il1 - starts[0]
            for il2 in range(p2 + 1):
                i2 = span2 + il2 - starts[1]
                for il3 in range(p3 + 1):
                    i3 = span3 + il3 - starts[2]

                    spline_value += (
                        (_data[i1, i2 + 1, i3] - _data[i1, i2, i3]) * basis1[il1] * basis2[il2] * basis3[il3]
                    )

    if direction == int(3):
        for il1 in range(p1 + 1):
            i1 = span1 + il1 - starts[0]
            for il2 in range(p2 + 1):
                i2 = span2 + il2 - starts[1]
                for il3 in range(p3 + 1):
                    i3 = span3 + il3 - starts[2]

                    spline_value += (
                        (_data[i1, i2, i3 + 1] - _data[i1, i2, i3]) * basis1[il1] * basis2[il2] * basis3[il3]
                    )

    return spline_value


def eval_spline_mpi(
    eta1: float,
    eta2: float,
    eta3: float,
    _data: "float[:,:,:]",
    args_spline: "SplineArguments",
) -> float:
    """
    Point-wise evaluation of a tensor-product spline, distributed.

    Parameters
    ----------
        eta1, eta2, eta3 : float
            Evaluation point in [0, 1]^3.

        _data : array[float]
            The spline coefficients c_ijk.

        args_spline : SplineArguments
            Kind of 1d basis, spline degrees and knot vectors of V0, and start indices of the splines on the
            current process.

    Returns
    -------
        value : float
            Value of tensor-product spline at point (eta_1, eta_2, eta_3).
    """

    # get spline values at eta
    span1 = bsplines_kernels.find_span(args_spline.tn1, args_spline.pn[0], eta1)
    span2 = bsplines_kernels.find_span(args_spline.tn2, args_spline.pn[1], eta2)
    span3 = bsplines_kernels.find_span(args_spline.tn3, args_spline.pn[2], eta3)

    bsplines_kernels.b_d_splines_slim(args_spline.tn1, args_spline.pn[0], eta1, span1, args_spline.bn1, args_spline.bd1)
    bsplines_kernels.b_d_splines_slim(args_spline.tn2, args_spline.pn[1], eta2, span2, args_spline.bn2, args_spline.bd2)
    bsplines_kernels.b_d_splines_slim(args_spline.tn3, args_spline.pn[2], eta3, span3, args_spline.bn3, args_spline.bd3)

    if args_spline.kind[0] == 0:
        b1 = args_spline.bn1
    else:
        b1 = args_spline.bd1

    if args_spline.kind[1] == 0:
        b2 = args_spline.bn2
    else:
        b2 = args_spline.bd2

    if args_spline.kind[2] == 0:
        b3 = args_spline.bn3
    else:
        b3 = args_spline.bd3

    value = eval_spline_mpi_kernel(
        args_spline.pn[0] - args_spline.kind[0],
        args_spline.pn[1] - args_spline.kind[1],
        args_spline.pn[2] - args_spline.kind[2],
        b1,
        b2,
        b3,
        span1,
        span2,
        span3,
        _data,
        args_spline.starts,
    )

    return value


###########################################
### Distributed Derham field evaluation ###
###########################################


def get_spans(eta1: float, eta2: float, eta3: float, args_derham: "DerhamArguments"):
    """Compute the knot span index,
    the N-spline values (in bn) and the D-spline values (in bd)
    at (eta1, eta2, eta3)."""

    # find spans
    span1 = bsplines_kernels.find_span(args_derham.tn1, args_derham.pn[0], eta1)
    span2 = bsplines_kernels.find_span(args_derham.tn2, args_derham.pn[1], eta2)
    span3 = bsplines_kernels.find_span(args_derham.tn3, args_derham.pn[2], eta3)

    # get spline values at eta
    bsplines_kernels.b_d_splines_slim(
        args_derham.tn1,
        args_derham.pn[0],
        eta1,
        int(span1),
        args_derham.bn1,
        args_derham.bd1,
    )
    bsplines_kernels.b_d_splines_slim(
        args_derham.tn2,
        args_derham.pn[1],
        eta2,
        int(span2),
        args_derham.bn2,
        args_derham.bd2,
    )
    bsplines_kernels.b_d_splines_slim(
        args_derham.tn3,
        args_derham.pn[2],
        eta3,
        int(span3),
        args_derham.bn3,
        args_derham.bd3,
    )

    return span1, span2, span3


def eval_0form_spline_mpi(
    span1: int,
    span2: int,
    span3: int,
    args_derham: "DerhamArguments",
    form_coeffs: "float[:,:,:]",
) -> float:
    """Single-point evaluation of Derham 0-form spline defined by form_coeffs,
    given N-spline values (in bn) and knot span indices span."""

    out = eval_spline_mpi_kernel(
        args_derham.pn[0],
        args_derham.pn[1],
        args_derham.pn[2],
        args_derham.bn1,
        args_derham.bn2,
        args_derham.bn3,
        span1,
        span2,
        span3,
        form_coeffs,
        args_derham.starts,
    )
    return out


def eval_1form_spline_mpi(
    span1: int,
    span2: int,
    span3: int,
    args_derham: "DerhamArguments",
    form_coeffs_1: "float[:,:,:]",
    form_coeffs_2: "float[:,:,:]",
    form_coeffs_3: "float[:,:,:]",
    out: "float[:]",
):
    """Single-point evaluation of Derham 1-form spline defined by form_coeffs,
    given N-spline values (in bn), D-spline values (in bd)
    and knot span indices span."""

    out[0] = eval_spline_mpi_kernel(
        args_derham.pn[0] - 1,
        args_derham.pn[1],
        args_derham.pn[2],
        args_derham.bd1,
        args_derham.bn2,
        args_derham.bn3,
        span1,
        span2,
        span3,
        form_coeffs_1,
        args_derham.starts,
    )

    out[1] = eval_spline_mpi_kernel(
        args_derham.pn[0],
        args_derham.pn[1] - 1,
        args_derham.pn[2],
        args_derham.bn1,
        args_derham.bd2,
        args_derham.bn3,
        span1,
        span2,
        span3,
        form_coeffs_2,
        args_derham.starts,
    )

    out[2] = eval_spline_mpi_kernel(
        args_derham.pn[0],
        args_derham.pn[1],
        args_derham.pn[2] - 1,
        args_derham.bn1,
        args_derham.bn2,
        args_derham.bd3,
        span1,
        span2,
        span3,
        form_coeffs_3,
        args_derham.starts,
    )


def eval_2form_spline_mpi(
    span1: int,
    span2: int,
    span3: int,
    args_derham: "DerhamArguments",
    form_coeffs_1: "float[:,:,:]",
    form_coeffs_2: "float[:,:,:]",
    form_coeffs_3: "float[:,:,:]",
    out: "float[:]",
):
    """Single-point evaluation of Derham 2-form spline defined by form_coeffs,
    given N-spline values (in bn), D-spline values (in bd)
    and knot span indices span."""

    out[0] = eval_spline_mpi_kernel(
        args_derham.pn[0],
        args_derham.pn[1] - 1,
        args_derham.pn[2] - 1,
        args_derham.bn1,
        args_derham.bd2,
        args_derham.bd3,
        span1,
        span2,
        span3,
        form_coeffs_1,
        args_derham.starts,
    )

    out[1] = eval_spline_mpi_kernel(
        args_derham.pn[0] - 1,
        args_derham.pn[1],
        args_derham.pn[2] - 1,
        args_derham.bd1,
        args_derham.bn2,
        args_derham.bd3,
        span1,
        span2,
        span3,
        form_coeffs_2,
        args_derham.starts,
    )

    out[2] = eval_spline_mpi_kernel(
        args_derham.pn[0] - 1,
        args_derham.pn[1] - 1,
        args_derham.pn[2],
        args_derham.bd1,
        args_derham.bd2,
        args_derham.bn3,
        span1,
        span2,
        span3,
        form_coeffs_3,
        args_derham.starts,
    )


def eval_3form_spline_mpi(
    span1: int,
    span2: int,
    span3: int,
    args_derham: "DerhamArguments",
    form_coeffs: "float[:,:,:]",
) -> float:
    """Single-point evaluation of Derham 0-form spline defined by form_coeffs,
    given D-spline values (in bd) and knot span indices span."""

    out = eval_spline_mpi_kernel(
        args_derham.pn[0] - 1,
        args_derham.pn[1] - 1,
        args_derham.pn[2] - 1,
        args_derham.bd1,
        args_derham.bd2,
        args_derham.bd3,
        span1,
        span2,
        span3,
        form_coeffs,
        args_derham.starts,
    )
    return out


def eval_vectorfield_spline_mpi(
    span1: int,
    span2: int,
    span3: int,
    args_derham: "DerhamArguments",
    form_coeffs_1: "float[:,:,:]",
    form_coeffs_2: "float[:,:,:]",
    form_coeffs_3: "float[:,:,:]",
    out: "float[:]",
):
    """Single-point evaluation of vector-field spline (H^1)^3 defined by form_coeffs,
    given N-spline values (in bn) and knot span indices span."""

    out[0] = eval_spline_mpi_kernel(
        args_derham.pn[0],
        args_derham.pn[1],
        args_derham.pn[2],
        args_derham.bn1,
        args_derham.bn2,
        args_derham.bn3,
        span1,
        span2,
        span3,
        form_coeffs_1,
        args_derham.starts,
    )

    out[1] = eval_spline_mpi_kernel(
        args_derham.pn[0],
        args_derham.pn[1],
        args_derham.pn[2],
        args_derham.bn1,
        args_derham.bn2,
        args_derham.bn3,
        span1,
        span2,
        span3,
        form_coeffs_2,
        args_derham.starts,
    )

    out[2] = eval_spline_mpi_kernel(
        args_derham.pn[0],
        args_derham.pn[1],
        args_derham.pn[2],
        args_derham.bn1,
        args_derham.bn2,
        args_derham.bn3,
        span1,
        span2,
        span3,
        form_coeffs_3,
        args_derham.starts,
    )
