#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Store the physical positions of all markers, including ghost particles, in the marker array, as in
 * sph_physical_positions_kernels.sph_physical_positions; see sph_eval_kernels::physical_positions.
 *
 * One thread per column of the marker array (n_threads = markers.shape[1]), which writes only its own column.
 *
 * @param args_markers Marker buffer (n_cols x n_columns, one column per marker).
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param holes Hole mask, one entry per column.
 * @param x_idx First of the three marker rows for the physical position.
 */
extern "C" __global__ void sph_physical_positions(MarkerArgs args_markers, DomainArgs args_domain, Array1D<bool> holes,
                                                  int x_idx) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable in physical_positions
    long long p = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= args_markers.markers.shape[1]) return;
    sph_eval_kernels::physical_positions(p, args_markers, args_domain, holes, x_idx);
}
