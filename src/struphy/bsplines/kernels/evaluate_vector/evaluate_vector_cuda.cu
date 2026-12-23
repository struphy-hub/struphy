#include "struphy/bsplines/evaluation_kernels_1d.cuh"

using namespace struphy_cuda;

/**
 * Vector evaluation of a 1d spline, as in
 * evaluate_vector_kernels.evaluate_vector.
 *
 * One thread per evaluation point i1, which writes spline_values[i1] = S(eta1[i1]).
 *
 * @param t1 Knot vector along the first axis (contiguous).
 * @param p1 Spline degree along the first axis, at most MAX_SPLINE_DEGREE (8).
 * @param ind1 Global indices of the non-vanishing splines in each element, shape (number of elements, p1 + 1).
 * @param coeff The spline coefficients (global array, any strides).
 * @param eta1 First coordinates of the points, shape (n1,).
 * @param spline_values Output spline values, shape (n1,).
 * @param kind Kind of spline: 0: N, 1: D, 2: dN/deta, 3: ddN/deta^2; nothing is written for any other kind.
 */
extern "C" __global__ void evaluate_vector(CArray1D<double> t1, int p1, Array2D<long long> ind1, Array1D<double> coeff,
                                           Array1D<double> eta1, Array1D<double> spline_values, int kind) {
    long long i1 = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i1 >= eta1.shape[0]) return;

    // pyccel branches kind = 0, 1, 2, 3 call evaluate with kind1 = 1, 2, 3, 4
    if (kind < 0 || kind > 3) return;
    spline_values(i1) =
        evaluation_kernels_1d::evaluate(kind + 1, t1.data, t1.shape[0], p1, ind1, coeff, eta1(i1));
}
