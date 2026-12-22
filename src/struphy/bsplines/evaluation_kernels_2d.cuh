#pragma once
#include "cunumpy/array_view.cuh"
#include "struphy/bsplines/bsplines_kernels.cuh"
#include "struphy/bsplines/evaluation_kernels_1d.cuh"
namespace struphy_cuda::evaluation_kernels_2d {
/**
 * Sum the non-zero contributions of a 2d spline, as in evaluation_kernels_2d.evaluation_kernel_2d.
 *
 * @param p1 Degree of the univariate splines along the first axis.
 * @param p2 Degree of the univariate splines along the second axis.
 * @param basis1 The p1 + 1 non-zero basis values along the first axis.
 * @param basis2 The p2 + 1 non-zero basis values along the second axis.
 * @param ind1 Global indices of the p1 + 1 non-vanishing splines along the first axis.
 * @param ind2 Global indices of the p2 + 1 non-vanishing splines along the second axis.
 * @param coeff The spline coefficients c_ij (any strides).
 * @return spline_value, the value of the tensor-product spline.
 */
__device__ inline double evaluation_kernel_2d(int p1, int p2, const double* basis1, const double* basis2,
                                              Array1D<long long> ind1, Array1D<long long> ind2,
                                              Array2D<double> coeff) {
    double spline_value = 0.;
    for (int il1 = 0; il1 <= p1; ++il1) {
        long long i1 = ind1(il1);
        for (int il2 = 0; il2 <= p2; ++il2) {
            long long i2 = ind2(il2);
            spline_value += coeff(i1, i2) * basis1[il1] * basis2[il2];
        }
    }
    return spline_value;
}

/**
 * Point-wise evaluation of a 2d tensor-product spline, as in evaluation_kernels_2d.evaluate_2d.
 *
 * @param kind1 Kind of the splines along the first axis: 1 for B-splines, 2 for M-splines, 3 for first and 4 for
 *        second derivatives of B-splines.
 * @param kind2 Kind of the splines along the second axis.
 * @param t1 Knot vector along the first axis (contiguous).
 * @param nt1 Number of knots in t1; CUDA pointers do not carry the length len(t1).
 * @param t2 Knot vector along the second axis (contiguous).
 * @param nt2 Number of knots in t2.
 * @param p1 Spline degree along the first axis, at most MAX_SPLINE_DEGREE.
 * @param p2 Spline degree along the second axis, at most MAX_SPLINE_DEGREE.
 * @param ind1 Global indices of the non-vanishing splines in each element, shape (number of elements, p1 + 1).
 * @param ind2 Global indices along the second axis, shape (number of elements, p2 + 1).
 * @param coeff The spline coefficients c_ij (any strides).
 * @param eta1 First coordinate of the evaluation point.
 * @param eta2 Second coordinate of the evaluation point.
 * @return spline_value, the value of the tensor-product spline at (eta1, eta2).
 */
__device__ inline double evaluate_2d(int kind1, int kind2, const double* t1, int nt1, const double* t2, int nt2, int p1,
                                     int p2, const Array2D<long long>& ind1, const Array2D<long long>& ind2,
                                     Array2D<double> coeff, double eta1, double eta2) {
    double b1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], b2[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    long long tmp1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], tmp2[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    evaluation_kernels_1d::basis_values(kind1, t1, nt1, p1, ind1, eta1, b1, tmp1);
    evaluation_kernels_1d::basis_values(kind2, t2, nt2, p2, ind2, eta2, b2, tmp2);

    // sum up non-vanishing contributions
    double spline_value = evaluation_kernel_2d(p1, p2, b1, b2, Array1D<long long>{tmp1, {p1 + 1}, {1}},
                                               Array1D<long long>{tmp2, {p2 + 1}, {1}}, coeff);
    return spline_value;
}

/**
 * Split the kind of a 2d spline evaluation into the kinds of its two directions.
 *
 * CUDA-only helper for the kind branches of the pyccel kernels evaluate_tensor_product_2d, evaluate_matrix_2d and
 * evaluate_sparse_2d.
 *
 * @param kind 0: NN, 11: DN, 12: ND, 2: DD, 31: dN/deta N, 32: N dN/deta, 41: ddN/deta^2 N, 42: N ddN/deta^2,
 *        43: dN/deta dN/deta.
 * @param kind1 Output kind along the first axis, as evaluate_2d takes it.
 * @param kind2 Output kind along the second axis.
 * @return false for any other kind, for which the pyccel kernels write nothing.
 */
__device__ inline bool split_kind(int kind, int& kind1, int& kind2) {
    kind1 = 1;
    kind2 = 1;
    if (kind == 0) return true;
    if (kind == 11) {
        kind1 = 2;
    } else if (kind == 12) {
        kind2 = 2;
    } else if (kind == 2) {
        kind1 = 2;
        kind2 = 2;
    } else if (kind == 31) {
        kind1 = 3;
    } else if (kind == 32) {
        kind2 = 3;
    } else if (kind == 41) {
        kind1 = 4;
    } else if (kind == 42) {
        kind2 = 4;
    } else if (kind == 43) {
        kind1 = 3;
        kind2 = 3;
    } else {
        return false;
    }
    return true;
}

/**
 * Sum the non-zero contributions of a distributed 2d spline, as in evaluation_kernels_2d.eval_spline_mpi_2d.
 *
 * @param p1 Degree of the univariate splines along the first axis.
 * @param p2 Degree of the univariate splines along the second axis.
 * @param basis1 The p1 + 1 non-zero basis values along the first axis.
 * @param basis2 The p2 + 1 non-zero basis values along the second axis.
 * @param span1 Knot span index along the first axis.
 * @param span2 Knot span index along the second axis.
 * @param coeff Spline coefficients of the current process (the _data of a StencilVector), any strides.
 * @param starts Start indices of the current process (two entries).
 * @param pn B-spline degrees in each direction (= paddings); not used, as in pyccel.
 * @return spline_value, the value of the tensor-product spline.
 */
__device__ inline double eval_spline_mpi_2d(int p1, int p2, const double* basis1, const double* basis2, int span1,
                                            int span2, Array2D<double> coeff, const long long* starts,
                                            const long long* pn) {
    (void)pn;
    double spline_value = 0.;
    for (int il1 = 0; il1 <= p1; ++il1) {
        long long i1 = span1 + il1 - starts[0];
        for (int il2 = 0; il2 <= p2; ++il2) {
            long long i2 = span2 + il2 - starts[1];
            spline_value += coeff(i1, i2) * basis1[il1] * basis2[il2];
        }
    }
    return spline_value;
}
}  // namespace struphy_cuda::evaluation_kernels_2d
