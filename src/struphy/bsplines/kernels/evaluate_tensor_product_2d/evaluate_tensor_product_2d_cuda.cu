#include "struphy/bsplines/evaluation_kernels_2d.cuh"

using namespace struphy_cuda;

/**
 * Tensor-product evaluation of a 2d tensor-product spline, as in
 * evaluate_tensor_product_2d_kernels.evaluate_tensor_product_2d.
 *
 * One thread per entry (i1, i2) of spline_values; its point is
 * (eta1[i1], eta2[i2]).
 *
 * @param t1 Knot vector along the first axis (contiguous).
 * @param t2 Knot vector along the second axis (contiguous).
 * @param p1 Spline degree along the first axis, at most MAX_SPLINE_DEGREE (8).
 * @param p2 Spline degree along the second axis, at most MAX_SPLINE_DEGREE (8).
 * @param ind1 Global indices of the non-vanishing splines in each element, shape (number of elements, p1 + 1).
 * @param ind2 Global indices of the non-vanishing splines in each element, shape (number of elements, p2 + 1).
 * @param coeff The spline coefficients (global array, any strides).
 * @param eta1 First coordinates of the points, shape (n1,).
 * @param eta2 Second coordinates of the points, shape (n2,).
 * @param spline_values Output spline values, shape (n1, n2).
 * @param kind Kind of spline: 0: NN, 11: DN, 12: ND, 2: DD, 31: dN/deta N, 32: N dN/deta, 41: ddN/deta^2 N,
 *        42: N ddN/deta^2, 43: dN/deta dN/deta; nothing is written for any other kind.
 */
extern "C" __global__ void evaluate_tensor_product_2d(CArray1D<double> t1, CArray1D<double> t2, int p1, int p2,
                                                      Array2D<long long> ind1, Array2D<long long> ind2,
                                                      Array2D<double> coeff, Array1D<double> eta1, Array1D<double> eta2,
                                                      Array2D<double> spline_values, int kind) {
    // CUDA-only: flat index of this thread, split into the pyccel loop variables i1, i2
    long long flat = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long n1 = eta1.shape[0];
    long long n2 = eta2.shape[0];
    if (flat >= n1 * n2) return;
    long long i2 = flat % n2;
    long long i1 = flat / n2;

    // CUDA-only: the kinds per axis that the pyccel branches of kind pass to evaluate_2d
    int kind1, kind2;
    if (!evaluation_kernels_2d::split_kind(kind, kind1, kind2)) return;

    spline_values(i1, i2) =
        evaluation_kernels_2d::evaluate_2d(kind1, kind2, t1.data, t1.shape[0], t2.data, t2.shape[0], p1, p2, ind1, ind2,
                                           coeff, eta1(i1), eta2(i2));
}
