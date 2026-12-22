#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/kernel_arguments/spline_args.cuh"

using namespace struphy_cuda;

/**
 * Tensor-product evaluation of a distributed spline, as in
 * eval_spline_mpi_tensor_product_fast_kernels.eval_spline_mpi_tensor_product_fast.
 *
 * One thread per entry (i, j, k) of values; the point is (eta1[i], eta2[j], eta3[k]).
 *
 * Pyccel evaluates the spans and basis values of the first two axes only once per i and j; the independent threads here
 * each evaluate all three, so this kernel does the same work as eval_spline_mpi_tensor_product.
 *
 * @param eta1 First coordinates of the points, shape (n1,); -1 flags a point not on the process domain.
 * @param eta2 Second coordinates of the points, shape (n2,), flagged as eta1.
 * @param eta3 Third coordinates of the points, shape (n3,), flagged as eta1.
 * @param _data Spline coefficients of the current process, any strides.
 * @param args_spline Kind of 1d basis (0 = N-spline, 1 = D-spline), spline degrees (1 to 8) and knot vectors of V0
 *        in each direction, and start indices of the splines on the current process.
 * @param values Output values, shape (n1, n2, n3); entries of flagged points are left unchanged.
 */
extern "C" __global__ void eval_spline_mpi_tensor_product_fast(Array1D<double> eta1, Array1D<double> eta2,
                                                               Array1D<double> eta3, Array3D<double> _data,
                                                               SplineArgs args_spline, Array3D<double> values) {
    // CUDA-only: flat index of this thread, split into the pyccel loop variables i, j, k
    long long ijk = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (ijk >= eta1.shape[0] * eta2.shape[0] * eta3.shape[0]) return;
    long long k = ijk % eta3.shape[0];
    long long j = (ijk / eta3.shape[0]) % eta2.shape[0];
    long long i = ijk / (eta2.shape[0] * eta3.shape[0]);

    // point not in process domain
    if (eta1(i) == -1. || eta2(j) == -1. || eta3(k) == -1.) return;

    values(i, j, k) = evaluation_kernels_3d::eval_spline_mpi(eta1(i), eta2(j), eta3(k), _data, args_spline);
}
