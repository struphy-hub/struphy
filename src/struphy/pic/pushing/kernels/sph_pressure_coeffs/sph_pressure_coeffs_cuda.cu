#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Evaluate the SPH density rho at every marker and store rho, w / rho and w rho^(gamma-2), as in
 * sph_pressure_coeffs_kernels.sph_pressure_coeffs. One thread per marker. The threads read the positions
 * and weights of the neighbours, which must not be among the output rows.
 *
 * @param alpha Weights of the evaluation point (unused; part of the common signature of the evaluation kernels).
 * @param output_indices Marker row of each of the three results (negative: not stored).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices; the box number is
 * in row n_cols - 2.
 * @param args_domain Mapping arguments (unused; the physical positions are read from the markers).
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param period Period vectors (3 x 3), row i for logical direction i (zero if not periodic).
 * @param proj Projection onto the directions resolved by the kernel (3 x 3).
 * @param x_idx First of the three marker rows with the physical position.
 * @param kernel Kernel id, see sph_radial_kernels.
 * @param dim Number of directions resolved by the kernel.
 * @param h Kernel width in physical units.
 * @param scale Factor multiplying the kernel (1 / physical measure of the unresolved directions).
 * @param gamma Polytropic exponent.
 *
 * Markers with valid_mks == false (holes and ghost particles) are skipped.
 */
extern "C" __global__ void sph_pressure_coeffs(Array1D<double> alpha, Array1D<long long> output_indices,
                                               MarkerArgs args_markers, DomainArgs args_domain,
                                               Array2D<long long> boxes, Array2D<long long> neighbours,
                                               Array1D<bool> holes, bool periodic1, bool periodic2, bool periodic3,
                                               Array2D<double> period, Array2D<double> proj, int x_idx, int kernel,
                                               int dim, double h, double scale, double gamma) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    double values[1], grads[3];

    // get marker arguments
    Array2D<double>& markers = args_markers.markers;
    int weight_idx = args_markers.weight_idx;
    const bool* valid_mks = args_markers.valid_mks;
    long long n_cols = markers.shape[0];

    if (!valid_mks[ip]) return;

    // physical and logical position
    double x1 = markers(x_idx, ip);
    double x2 = markers(x_idx + 1, ip);
    double x3 = markers(x_idx + 2, ip);
    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);
    long long loc_box = (long long)markers(n_cols - 2, ip);

    sph_eval_kernels::box_based_columns(args_markers, x1, x2, x3, eta1, eta2, eta3, loc_box, boxes, neighbours, holes,
                                        periodic1, periodic2, periodic3, period, proj, x_idx, weight_idx, 1, kernel,
                                        dim, h, scale, values, grads);
    double rho = values[0];
    double weight = markers(weight_idx, ip);
    // save
    if (output_indices(0) >= 0) markers(output_indices(0), ip) = rho;
    if (output_indices(1) >= 0) markers(output_indices(1), ip) = weight / rho;
    if (output_indices(2) >= 0) markers(output_indices(2), ip) = weight * pow(rho, gamma - 2.0);
}
