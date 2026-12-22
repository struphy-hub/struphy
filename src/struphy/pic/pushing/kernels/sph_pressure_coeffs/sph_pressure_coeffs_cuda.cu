#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Evaluate the SPH density rho at every marker and store rho, w / rho and w rho^(gamma-2), gamma = 5/3, as in
 * sph_pressure_coeffs_kernels.sph_pressure_coeffs. One thread per marker. The threads read the positions
 * and weights of the neighbours, which must not be among the output rows.
 *
 * @param alpha Weights of the evaluation point (unused; part of the common signature of the evaluation kernels).
 * @param output_indices Marker row of each of the three results (negative: not stored).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices; the box number is
 * in row n_cols - 2.
 * @param args_domain Mapping arguments (unused; part of the common signature).
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param kernel_type Number of the smoothing kernel (the gradient components are kernel_type + 1, 2, 3).
 * @param h1, h2, h3 Kernel width in each direction.
 *
 * Markers with valid_mks == false (holes and ghost particles) are skipped.
 */
extern "C" __global__ void sph_pressure_coeffs(Array1D<double> alpha, Array1D<long long> output_indices,
                                               MarkerArgs args_markers, DomainArgs args_domain,
                                               Array2D<long long> boxes, Array2D<long long> neighbours,
                                               Array1D<bool> holes, bool periodic1, bool periodic2, bool periodic3,
                                               int kernel_type, double h1, double h2, double h3) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // get marker arguments
    Array2D<double>& markers = args_markers.markers;
    long long n_cols = markers.shape[0];
    int weight_idx = args_markers.weight_idx;
    const bool* valid_mks = args_markers.valid_mks;

    const double gamma = 5.0 / 3.0;

    // only do something if particle is a "true" particle
    if (!valid_mks[ip]) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);
    long long loc_box = (long long)markers(n_cols - 2, ip);
    double n_at_eta = sph_eval_kernels::box_based_kernel(args_markers, eta1, eta2, eta3, loc_box, boxes, neighbours,
                                                         holes, periodic1, periodic2, periodic3, weight_idx,
                                                         kernel_type, h1, h2, h3);
    double weight = markers(weight_idx, ip);
    // save
    if (output_indices(0) >= 0) markers(output_indices(0), ip) = n_at_eta;
    if (output_indices(1) >= 0) markers(output_indices(1), ip) = weight / n_at_eta;
    if (output_indices(2) >= 0) markers(output_indices(2), ip) = weight * pow(n_at_eta, gamma - 2.0);
}
