#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Evaluate the deviatoric strain rate at every marker and store the nine coefficients
 * -w sqrt(g) sigma_jm (DF^-1)_km / rho(eta) (sum over m) of the viscosity tensor in Piola form, as in
 * sph_viscosity_tensor_kernels.sph_viscosity_tensor. One thread per marker. The threads read the positions,
 * weights and mean velocity coefficients of the neighbours, which must not be among the output rows.
 *
 * @param alpha Weights of the evaluation point (unused; part of the common signature of the evaluation kernels).
 * @param output_indices Marker row of coefficient (j, k) at entry 3 j + k (nine entries; negative: not stored).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices; the box number is
 * in row n_cols - 2 and the mean velocity coefficients (sph_mean_velocity_coeffs) are in the three rows from
 * first_free_idx.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param kernel_type Number of the smoothing kernel (the gradient components are kernel_type + 1, 2, 3).
 * @param h1, h2, h3 Kernel width in each direction.
 * @param mu Viscosity.
 *
 * Markers with valid_mks == false (holes and ghost particles) are skipped.
 */
extern "C" __global__ void sph_viscosity_tensor(Array1D<double> alpha, Array1D<long long> output_indices,
                                                MarkerArgs args_markers, DomainArgs args_domain,
                                                Array2D<long long> boxes, Array2D<long long> neighbours,
                                                Array1D<bool> holes, bool periodic1, bool periodic2, bool periodic3,
                                                int kernel_type, double h1, double h2, double h3, double mu) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // get marker arguments
    Array2D<double>& markers = args_markers.markers;
    long long n_cols = markers.shape[0];
    int weight_idx = args_markers.weight_idx;
    const bool* valid_mks = args_markers.valid_mks;
    int first_free_idx = args_markers.first_free_idx;

    double grad_v_at_eta[9], grad_v_cart[9], d_dev[9], d_piola[9], df_mat[9], dfinv[9], dfinvT[9];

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
    for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) {
            grad_v_at_eta[3 * j + k] = sph_eval_kernels::box_based_kernel(
                args_markers, eta1, eta2, eta3, loc_box, boxes, neighbours, holes, periodic1, periodic2, periodic3,
                first_free_idx + j, kernel_type + 1 + k, h1, h2, h3);
        }
    }

    // Cartesian velocity gradient: d v_j / d x_m = sum_k d v_j / d eta_k * (DF^{-1})_km
    evaluation_kernels::df_inv(eta1, eta2, eta3, args_domain, df_mat, false, dfinv);
    double detdf = linalg_kernels::det(df_mat);
    linalg_kernels::matrix_matrix(grad_v_at_eta, dfinv, grad_v_cart);

    for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k) d_dev[3 * j + k] = 0.5 * (grad_v_cart[3 * j + k] + grad_v_cart[3 * k + j]);

    double mean_trace = (d_dev[0] + d_dev[4] + d_dev[8]) / 3.0;

    d_dev[0] -= mean_trace;
    d_dev[4] -= mean_trace;
    d_dev[8] -= mean_trace;

    for (int j = 0; j < 9; ++j) d_dev[j] *= -2.0 * mu * (weight / n_at_eta);

    // Piola form for the divergence in logical coordinates: sqrt(g) * sigma_jm * (DF^{-1})_km
    linalg_kernels::transpose(dfinv, dfinvT);
    linalg_kernels::matrix_matrix(d_dev, dfinvT, d_piola);
    for (int j = 0; j < 9; ++j) d_piola[j] *= detdf;

    for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) {
            if (output_indices(3 * j + k) >= 0) markers(output_indices(3 * j + k), ip) = d_piola[3 * j + k];
        }
    }
}
