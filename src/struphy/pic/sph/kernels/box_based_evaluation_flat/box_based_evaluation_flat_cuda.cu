#include "struphy/pic/sorting_kernels.cuh"
#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Whether a coordinate is outside of the half-open sub-domain [left, right) of this process (closed at 1), so that a
 * point on the interface of two processes is evaluated once.
 *
 * @param eta Logical coordinate.
 * @param left, right Ends of the sub-domain in this direction.
 * @return Whether another process (or none) owns the coordinate.
 */
__device__ inline bool outside(double eta, double left, double right) {
    return eta < left || (eta >= right && !(eta == 1.0 && right == 1.0));
}

/**
 * SPH evaluation on a flat array of points as a sum over the markers in the 27 boxes around the point, as in
 * box_based_evaluation_flat_kernels.box_based_evaluation_flat; see sph_eval_kernels::box_based_physical.
 *
 * One thread per evaluation point (n_threads = eta1.size), which writes its entry of out.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker).
 * @param eta1, eta2, eta3 Evaluation points in logical space (three arrays of the same length).
 * @param x1, x2, x3 The same points in physical space.
 * @param n1, n2, n3 Number of sorting boxes in each direction, without the ghost boxes.
 * @param domain_array Domain of this process (left end, right end, number of cells per direction).
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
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
 * @param out Output, same shape as eta1; 0 at points outside of the domain of this process.
 */
extern "C" __global__ void box_based_evaluation_flat(MarkerArgs args_markers, Array1D<double> eta1,
                                                     Array1D<double> eta2, Array1D<double> eta3, Array1D<double> x1,
                                                     Array1D<double> x2, Array1D<double> x3, int n1, int n2, int n3,
                                                     Array1D<double> domain_array, Array2D<long long> boxes,
                                                     Array2D<long long> neighbours, Array1D<bool> holes, bool periodic1,
                                                     bool periodic2, bool periodic3, Array2D<double> period,
                                                     Array2D<double> proj, int x_idx, int index, int kernel, int dim,
                                                     double h, double scale, int component, Array1D<double> out) {
    // CUDA-only: the evaluation point of this thread replaces the pyccel loop variable
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long n_eval = eta1.shape[0];
    if (i >= n_eval) return;

    double res[4];
    out(i) = 0.0;

    // points of other processes: 0
    if (outside(eta1(i), domain_array(0), domain_array(1))) return;
    if (outside(eta2(i), domain_array(3), domain_array(4))) return;
    if (outside(eta3(i), domain_array(6), domain_array(7))) return;

    long long loc_box = sorting_kernels::find_box(eta1(i), eta2(i), eta3(i), n1, n2, n3, domain_array);
    if (loc_box == -1) return;
    sph_eval_kernels::box_based_physical(args_markers, x1(i), x2(i), x3(i), eta1(i), eta2(i), eta3(i), loc_box, boxes,
                                         neighbours, holes, periodic1, periodic2, periodic3, period, proj, x_idx, index,
                                         kernel, dim, h, scale, res);
    out(i) = res[component];
}
