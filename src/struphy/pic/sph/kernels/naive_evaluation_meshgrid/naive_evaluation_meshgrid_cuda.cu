#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * SPH evaluation on a 3d meshgrid of points as a sum over all markers (holes and ghost particles are skipped), as in
 * naive_evaluation_meshgrid_kernels.naive_evaluation_meshgrid; see sph_eval_kernels::naive_evaluation_kernel.
 *
 * One thread per evaluation point (n_threads = eta1.size), which writes its entry of out.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker).
 * @param eta1, eta2, eta3 Evaluation points in logical space (three arrays of the same 3d shape, indexing 'ij').
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param index Marker row of the coefficient that multiplies the smoothing kernel.
 * @param kernel_type Number of the smoothing kernel (or of a component of its gradient).
 * @param h1, h2, h3 Kernel width in each direction.
 * @param out Output, same shape as eta1.
 */
extern "C" __global__ void naive_evaluation_meshgrid(MarkerArgs args_markers, Array3D<double> eta1,
                                                     Array3D<double> eta2, Array3D<double> eta3, Array1D<bool> holes,
                                                     bool periodic1, bool periodic2, bool periodic3, int index,
                                                     int kernel_type, double h1, double h2, double h3,
                                                     Array3D<double> out) {
    // CUDA-only: the evaluation point of this thread replaces the pyccel loop variables i, j, k
    long long point = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long n_eval_1 = eta1.shape[0];
    long long n_eval_2 = eta1.shape[1];
    long long n_eval_3 = eta1.shape[2];
    if (point >= n_eval_1 * n_eval_2 * n_eval_3) return;
    long long i = point / (n_eval_2 * n_eval_3);
    long long j = (point / n_eval_3) % n_eval_2;
    long long k = point % n_eval_3;

    double e1 = eta1(i, j, k);
    double e2 = eta2(i, j, k);
    double e3 = eta3(i, j, k);
    out(i, j, k) = sph_eval_kernels::naive_evaluation_kernel(args_markers, e1, e2, e3, holes, periodic1, periodic2,
                                                             periodic3, index, kernel_type, h1, h2, h3);
}
