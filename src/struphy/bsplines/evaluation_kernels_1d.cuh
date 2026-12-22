#pragma once
#include "cunumpy/array_view.cuh"
#include "struphy/bsplines/bsplines_kernels.cuh"
namespace struphy_cuda::evaluation_kernels_1d {
/**
 * Sum the non-zero contributions of a 1d spline, as in evaluation_kernels_1d.evaluation_kernel_1d.
 *
 * @param p1 Degree of the univariate spline.
 * @param basis1 The p1 + 1 non-zero basis values at the evaluation point.
 * @param ind1 Global indices of the p1 + 1 non-vanishing splines (a row of the pyccel array ind1).
 * @param coeff The spline coefficients c_i (any strides).
 * @return spline_value, the value of the spline.
 */
__device__ inline double evaluation_kernel_1d(int p1, const double* basis1, Array1D<long long> ind1,
                                              Array1D<double> coeff) {
    double spline_value = 0.;
    for (int il1 = 0; il1 <= p1; ++il1) {
        long long i1 = ind1(il1);
        spline_value += coeff(i1) * basis1[il1];
    }
    return spline_value;
}

/**
 * Evaluate the non-vanishing basis functions of one direction and copy their global indices.
 *
 * CUDA-only helper for the block that evaluation_kernels_1d.evaluate, evaluation_kernels_2d.evaluate_2d and
 * evaluation_kernels_3d.evaluate_3d repeat for each direction (find_span, the kind1 branches, tmp1[:] = ind1[...]).
 *
 * @param kind1 1 for B-splines, 2 for M-splines, 3 for first and 4 for second derivatives of B-splines. Any other
 *        value gives zeros (pyccel leaves b1 uninitialized).
 * @param t1 Knot vector (contiguous).
 * @param nt1 Number of knots; CUDA pointers do not carry the length len(t1).
 * @param p1 Spline degree, between 0 (kind1 = 1, 2, 4; 1 for kind1 = 3) and MAX_SPLINE_DEGREE.
 * @param ind1 Global indices of the non-vanishing splines in each element, shape (number of elements, p1 + 1).
 * @param eta1 Evaluation point.
 * @param b1 Output buffer for the p1 + 1 basis values.
 * @param tmp1 Output buffer for the p1 + 1 global indices, the row span1 - p1 of ind1.
 */
__device__ inline void basis_values(int kind1, const double* t1, int nt1, int p1, const Array2D<long long>& ind1,
                                    double eta1, double* b1, long long* tmp1) {
    // find knot span index
    int span1 = bsplines_kernels::find_span(t1, nt1, p1, eta1);

    // evaluate non-vanishing basis functions
    if (kind1 == 1) {
        bsplines_kernels::basis_funs(t1, p1, eta1, span1, b1);
    } else if (kind1 == 2) {
        bsplines_kernels::basis_funs(t1, p1, eta1, span1, b1);
        bsplines_kernels::scaling(t1, p1, span1, b1);
    } else if (kind1 == 3) {
        bsplines_kernels::basis_funs_1st_der(t1, p1, eta1, span1, b1);
    } else if (kind1 == 4) {
        double tmp2[3][bsplines_kernels::MAX_SPLINE_DEGREE + 1] = {};
        bsplines_kernels::basis_funs_all_ders(t1, p1, eta1, span1, 2, tmp2);
        for (int il1 = 0; il1 <= p1; ++il1) b1[il1] = tmp2[2][il1];
    } else {
        for (int il1 = 0; il1 <= p1; ++il1) b1[il1] = 0.;
    }

    for (int il1 = 0; il1 <= p1; ++il1) tmp1[il1] = ind1(span1 - p1, il1);
}

/**
 * Point-wise evaluation of a 1d spline, as in evaluation_kernels_1d.evaluate.
 *
 * @param kind1 1 for B-splines, 2 for M-splines, 3 for first and 4 for second derivatives of B-splines.
 * @param t1 Knot vector (contiguous).
 * @param nt1 Number of knots; CUDA pointers do not carry the length len(t1).
 * @param p1 Spline degree, at most MAX_SPLINE_DEGREE.
 * @param ind1 Global indices of the non-vanishing splines in each element, shape (number of elements, p1 + 1).
 * @param coeff The spline coefficients c_i (any strides).
 * @param eta1 Evaluation point.
 * @return spline_value, the value of the spline at eta1.
 */
__device__ inline double evaluate(int kind1, const double* t1, int nt1, int p1, const Array2D<long long>& ind1,
                                  Array1D<double> coeff, double eta1) {
    double b1[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    long long tmp1[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    basis_values(kind1, t1, nt1, p1, ind1, eta1, b1, tmp1);

    // sum up non-vanishing contributions
    double spline_value = evaluation_kernel_1d(p1, b1, Array1D<long long>{tmp1, {p1 + 1}, {1}}, coeff);
    return spline_value;
}
}  // namespace struphy_cuda::evaluation_kernels_1d
