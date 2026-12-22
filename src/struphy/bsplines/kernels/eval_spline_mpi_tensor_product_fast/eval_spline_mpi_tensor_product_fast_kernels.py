"""Tensor-product evaluation of a distributed spline, computing spans and spline values only once per axis."""

import struphy.bsplines.bsplines_kernels as bsplines_kernels
import struphy.kernel_arguments.spline_args_kernels as spline_args_kernels  # do not remove; needed to identify dependencies
from struphy.bsplines.evaluation_kernels_3d import eval_spline_mpi_kernel
from struphy.kernel_arguments.spline_args_kernels import SplineArguments


def eval_spline_mpi_tensor_product_fast(
    eta1: "float[:]",
    eta2: "float[:]",
    eta3: "float[:]",
    _data: "float[:,:,:]",
    args_spline: "SplineArguments",
    values: "float[:,:,:]",
):
    """
    Tensor-product evaluation of a tensor-product spline, distributed,
    and optimized by computing spans and spline values only once.

    Parameters
    ----------
        eta1, eta2, eta3 : array[float]
            Evaluation points as 1d arrays; points not on local process domain must be flagged as -1.
            Spline values are obtained as S_ijk = S(eta1[i], eta2[j], eta3[k]).

        _data : array[float]
            The spline coefficients c_ijk.

        args_spline : SplineArguments
            Kind of 1d basis, spline degrees and knot vectors of V0, and start indices of the splines on the
            current process.

        values : array[float]
            Return array for spline values S_ijk = S(eta1[i], eta2[j], eta3[k]).
    """
    for i in range(len(eta1)):
        if eta1[i] == -1.0:
            continue  # point not in process domain

        span1 = bsplines_kernels.find_span(args_spline.tn1, args_spline.pn[0], eta1[i])
        bsplines_kernels.b_d_splines_slim(
            args_spline.tn1, args_spline.pn[0], eta1[i], span1, args_spline.bn1, args_spline.bd1
        )
        if args_spline.kind[0] == 0:
            b1 = args_spline.bn1
        else:
            b1 = args_spline.bd1

        for j in range(len(eta2)):
            if eta2[j] == -1.0:
                continue  # point not in process domain

            span2 = bsplines_kernels.find_span(args_spline.tn2, args_spline.pn[1], eta2[j])
            bsplines_kernels.b_d_splines_slim(
                args_spline.tn2, args_spline.pn[1], eta2[j], span2, args_spline.bn2, args_spline.bd2
            )
            if args_spline.kind[1] == 0:
                b2 = args_spline.bn2
            else:
                b2 = args_spline.bd2

            for k in range(len(eta3)):
                if eta3[k] == -1.0:
                    continue  # point not in process domain

                span3 = bsplines_kernels.find_span(args_spline.tn3, args_spline.pn[2], eta3[k])
                bsplines_kernels.b_d_splines_slim(
                    args_spline.tn3, args_spline.pn[2], eta3[k], span3, args_spline.bn3, args_spline.bd3
                )
                if args_spline.kind[2] == 0:
                    b3 = args_spline.bn3
                else:
                    b3 = args_spline.bd3

                values[i, j, k] = eval_spline_mpi_kernel(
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
