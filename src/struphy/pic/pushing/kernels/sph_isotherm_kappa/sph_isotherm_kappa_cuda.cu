#include "struphy/kernel_arguments/pusher_args.cuh"

/**
 * Store a constant isothermal coefficient of one at the requested row of every marker, as in
 * sph_isotherm_kappa_kernels.sph_isotherm_kappa. One thread per marker.
 *
 * @param alpha Weights of the evaluation point (unused; part of the common signature of the evaluation kernels).
 * @param output_indices Marker row of the coefficient (one entry; negative: not stored).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments (unused; part of the common signature).
 *
 * Holes (markers(0, ip) == -1) are skipped.
 */
extern "C" __global__ void sph_isotherm_kappa(Array1D<double> alpha, Array1D<long long> output_indices,
                                              MarkerArgs args_markers, DomainArgs args_domain) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // get marker arguments
    Array2D<double>& markers = args_markers.markers;

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (markers(0, ip) == -1.0) return;

    if (output_indices(0) >= 0) markers(output_indices(0), ip) = 1.0;
}
