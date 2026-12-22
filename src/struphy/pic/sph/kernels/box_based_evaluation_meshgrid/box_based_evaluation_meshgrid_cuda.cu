#include "struphy/pic/sorting_kernels.cuh"
#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * SPH evaluation on a 3d meshgrid of points as a sum over the markers in the 27 boxes around the point, as in
 * box_based_evaluation_meshgrid_kernels.box_based_evaluation_meshgrid; see sph_eval_kernels::box_based_kernel.
 *
 * The coordinates are read as eta1(i, 0, 0), eta2(0, j, 0) and eta3(0, 0, k). One thread per evaluation point
 * (n_threads = eta1.size), which writes its entry of out.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker).
 * @param eta1, eta2, eta3 Evaluation points in logical space (three arrays of the same 3d shape, indexing 'ij').
 * @param n1, n2, n3 Number of sorting boxes in each direction, without the ghost boxes.
 * @param domain_array Domain of this process (left end, right end, number of cells per direction).
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param index Marker row of the coefficient that multiplies the smoothing kernel.
 * @param kernel_type Number of the smoothing kernel (or of a component of its gradient).
 * @param h1, h2, h3 Kernel width in each direction.
 * @param out Output, same shape as eta1; 0 at points outside of the domain of this process.
 */
extern "C" __global__ void box_based_evaluation_meshgrid(MarkerArgs args_markers, Array3D<double> eta1,
                                                         Array3D<double> eta2, Array3D<double> eta3, int n1, int n2,
                                                         int n3, Array1D<double> domain_array, Array2D<long long> boxes,
                                                         Array2D<long long> neighbours, Array1D<bool> holes,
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

    out(i, j, k) = 0.0;
    double e1 = eta1(i, 0, 0);
    if (e1 < domain_array(0) || (e1 >= domain_array(1) && e1 != 1.0)) return;
    double e2 = eta2(0, j, 0);
    if (e2 < domain_array(3) || (e2 >= domain_array(4) && e2 != 1.0)) return;
    double e3 = eta3(0, 0, k);
    if (e3 < domain_array(6) || (e3 >= domain_array(7) && e3 != 1.0)) return;
    long long loc_box = sorting_kernels::find_box(e1, e2, e3, n1, n2, n3, domain_array);
    if (loc_box == -1) return;
    out(i, j, k) = sph_eval_kernels::box_based_kernel(args_markers, e1, e2, e3, loc_box, boxes, neighbours, holes,
                                                      periodic1, periodic2, periodic3, index, kernel_type, h1, h2, h3);
}
