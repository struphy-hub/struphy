#include "struphy/bsplines/evaluation_kernels_3d.cuh"

using namespace struphy_cuda;

/**
 * General evaluation of a 3d tensor-product spline with global coefficients, as in
 * evaluate_matrix_kernels.evaluate_matrix.
 *
 * One thread per entry (i1, i2, i3) of spline_values; its point is
 * (eta1[i1, i2, i3], eta2[i1, i2, i3], eta3[i1, i2, i3]).
 *
 * @param t1 Knot vector along the first axis (contiguous).
 * @param t2 Knot vector along the second axis (contiguous).
 * @param t3 Knot vector along the third axis (contiguous).
 * @param p1 Spline degree along the first axis, at most MAX_SPLINE_DEGREE (8).
 * @param p2 Spline degree along the second axis, at most MAX_SPLINE_DEGREE (8).
 * @param p3 Spline degree along the third axis, at most MAX_SPLINE_DEGREE (8).
 * @param ind1 Global indices of the non-vanishing splines in each element, shape (number of elements, p1 + 1).
 * @param ind2 Global indices of the non-vanishing splines in each element, shape (number of elements, p2 + 1).
 * @param ind3 Global indices of the non-vanishing splines in each element, shape (number of elements, p3 + 1).
 * @param coeff The spline coefficients (global array, any strides).
 * @param eta1 First coordinates of the points, shape (n1, n2, n3).
 * @param eta2 Second coordinates of the points, shape (n1, n2, n3).
 * @param eta3 Third coordinates of the points, shape (n1, n2, n3).
 * @param spline_values Output spline values, shape (n1, n2, n3).
 * @param kind Kind of spline: 0: NNN, 11: DNN, 12: NDN, 13: NND, 21: NDD, 22: DND, 23: DDN, 3: DDD, 41: dN/deta N N,
 *        42: N dN/deta N, 43: N N dN/deta; nothing is written for any other kind.
 */
extern "C" __global__ void evaluate_matrix(CArray1D<double> t1, CArray1D<double> t2, CArray1D<double> t3, int p1,
                                           int p2, int p3, Array2D<long long> ind1, Array2D<long long> ind2,
                                           Array2D<long long> ind3, Array3D<double> coeff, Array3D<double> eta1,
                                           Array3D<double> eta2, Array3D<double> eta3, Array3D<double> spline_values,
                                           int kind) {
    // CUDA-only: flat index of this thread, split into the pyccel loop variables i1, i2, i3
    long long flat = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long n1 = eta1.shape[0];
    long long n2 = eta2.shape[1];
    long long n3 = eta3.shape[2];
    if (flat >= n1 * n2 * n3) return;
    long long i3 = flat % n3;
    long long i2 = (flat / n3) % n2;
    long long i1 = flat / (n2 * n3);

    // CUDA-only: the kinds per axis that the pyccel branches of kind pass to evaluate_3d
    int kind1, kind2, kind3;
    if (!evaluation_kernels_3d::split_kind(kind, kind1, kind2, kind3)) return;

    spline_values(i1, i2, i3) =
        evaluation_kernels_3d::evaluate_3d(kind1, kind2, kind3, t1.data, t1.shape[0], t2.data, t2.shape[0], t3.data,
                                           t3.shape[0], p1, p2, p3, ind1, ind2, ind3, coeff, eta1(i1, i2, i3),
                                           eta2(i1, i2, i3), eta3(i1, i2, i3));
}
