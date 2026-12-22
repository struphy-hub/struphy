"""Tensor-product evaluation of a tensor-product spline, distributed."""

import struphy.kernel_arguments.spline_args_kernels as spline_args_kernels  # do not remove; needed to identify dependencies
from struphy.bsplines.evaluation_kernels_3d import eval_spline_mpi
from struphy.kernel_arguments.spline_args_kernels import SplineArguments


def eval_spline_mpi_tensor_product(
    eta1: "float[:]",
    eta2: "float[:]",
    eta3: "float[:]",
    _data: "float[:,:,:]",
    args_spline: "SplineArguments",
    values: "float[:,:,:]",
):
    """
    Tensor-product evaluation of a tensor-product spline, distributed.

    Parameters
    ----------
        eta1, eta2, eta3 : array[float]
            Evaluation points as 1d arrays; points not on local process domain must be flagged as -1.
            The out array is global and contains the spline values as S_ijk = S(eta1[i], eta2[j], eta3[k]).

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
        for j in range(len(eta2)):
            if eta2[j] == -1.0:
                continue  # point not in process domain
            for k in range(len(eta3)):
                if eta3[k] == -1.0:
                    continue  # point not in process domain

                values[i, j, k] = eval_spline_mpi(eta1[i], eta2[j], eta3[k], _data, args_spline)
