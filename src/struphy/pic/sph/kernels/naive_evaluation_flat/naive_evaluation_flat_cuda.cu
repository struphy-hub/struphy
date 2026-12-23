#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * SPH evaluation on a flat array of points as a sum over all markers (holes and ghost particles are skipped), as in
 * naive_evaluation_flat_kernels.naive_evaluation_flat; see sph_eval_kernels::naive_physical.
 *
 * One thread per evaluation point (n_threads = eta1.size), which writes its entry of out.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker).
 * @param eta1, eta2, eta3 Evaluation points in logical space (three arrays of the same length).
 * @param x1, x2, x3 The same points in physical space.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param period Period vectors (3 x 3), row i for logical direction i (zero if not periodic).
 * @param proj Projection onto the directions resolved by the kernel (3 x 3).
 * @param x_idx First of the three marker rows with the physical position.
 * @param index Marker row of the coefficient that multiplies the smoothing kernel.
 * @param kernel Kernel id, see sph_radial_kernels.
 * @param dim Number of directions resolved by the kernel.
 * @param h Kernel width in physical units.
 * @param scale Factor multiplying the kernel (1 / physical measure of the unresolved directions).
 * @param component 0 for the value, 1, 2, 3 for the physical derivative in this direction.
 * @param out Output, same shape as eta1.
 */
extern "C" __global__ void naive_evaluation_flat(MarkerArgs args_markers, Array1D<double> eta1, Array1D<double> eta2,
                                                 Array1D<double> eta3, Array1D<double> x1, Array1D<double> x2,
                                                 Array1D<double> x3, Array1D<bool> holes, bool periodic1,
                                                 bool periodic2, bool periodic3, Array2D<double> period,
                                                 Array2D<double> proj, int x_idx, int index, int kernel, int dim,
                                                 double h, double scale, int component, Array1D<double> out) {
    // CUDA-only: the evaluation point of this thread replaces the pyccel loop variable
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long n_eval = eta1.shape[0];
    if (i >= n_eval) return;

    double res[4];
    sph_eval_kernels::naive_physical(args_markers, x1(i), x2(i), x3(i), eta1(i), eta2(i), eta3(i), holes, periodic1,
                                     periodic2, periodic3, period, proj, x_idx, index, kernel, dim, h, scale, res);
    out(i) = res[component];
}
