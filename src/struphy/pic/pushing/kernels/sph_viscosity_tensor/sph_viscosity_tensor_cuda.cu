#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Evaluate the viscous stress sigma = -mu (grad v + grad v^T - 2/3 div v I) at every marker and store the nine
 * Cartesian coefficients w sigma_jm / rho, as in sph_viscosity_tensor_kernels.sph_viscosity_tensor. One thread per
 * marker. The threads read the positions, weights and mean velocity coefficients of the neighbours, which must not be
 * among the output rows.
 *
 * @param alpha Weights of the evaluation point (unused; part of the common signature of the evaluation kernels).
 * @param output_indices Marker row of coefficient (j, m) at entry 3 j + m (nine entries; negative: not stored).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices; the box number is
 * in row n_cols - 2 and the mean velocity coefficients (sph_mean_velocity_coeffs) are in the three rows from
 * first_free_idx.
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
 * @param mu Dynamic viscosity.
 *
 * Markers with valid_mks == false (holes and ghost particles) are skipped.
 */
extern "C" __global__ void sph_viscosity_tensor(Array1D<double> alpha, Array1D<long long> output_indices,
                                                MarkerArgs args_markers, DomainArgs args_domain,
                                                Array2D<long long> boxes, Array2D<long long> neighbours,
                                                Array1D<bool> holes, bool periodic1, bool periodic2, bool periodic3,
                                                Array2D<double> period, Array2D<double> proj, int x_idx, int kernel,
                                                int dim, double h, double scale, double mu) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    double rho_val[1], rho_grad[3], v_val[3], grad_v[9], sigma[9];

    // get marker arguments
    Array2D<double>& markers = args_markers.markers;
    int weight_idx = args_markers.weight_idx;
    int first_free_idx = args_markers.first_free_idx;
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

    // density and velocity gradient, grad_v[3 j + m] = d v_j / d x_m
    sph_eval_kernels::box_based_columns(args_markers, x1, x2, x3, eta1, eta2, eta3, loc_box, boxes, neighbours, holes,
                                        periodic1, periodic2, periodic3, period, proj, x_idx, weight_idx, 1, kernel,
                                        dim, h, scale, rho_val, rho_grad);
    sph_eval_kernels::box_based_columns(args_markers, x1, x2, x3, eta1, eta2, eta3, loc_box, boxes, neighbours, holes,
                                        periodic1, periodic2, periodic3, period, proj, x_idx, first_free_idx, 3, kernel,
                                        dim, h, scale, v_val, grad_v);

    double div_v = grad_v[0] + grad_v[4] + grad_v[8];
    double factor = -mu * markers(weight_idx, ip) / rho_val[0];
    for (int j = 0; j < 3; ++j) {
        for (int m = 0; m < 3; ++m) sigma[3 * j + m] = grad_v[3 * j + m] + grad_v[3 * m + j];
        sigma[3 * j + j] -= 2.0 / 3.0 * div_v;
    }

    // save
    for (int j = 0; j < 3; ++j) {
        for (int m = 0; m < 3; ++m) {
            if (output_indices(3 * j + m) >= 0) markers(output_indices(3 * j + m), ip) = factor * sigma[3 * j + m];
        }
    }
}
