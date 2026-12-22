#include "struphy/bsplines/evaluation_kernels_3d.cuh"

using namespace struphy_cuda;

/**
 * Evaluate B* as a 2-form, as in bstar_2form_kernels.bstar_2form.
 *
 * B^{*2}(Z_p) = B^2(eta_p) + epsilon v_parallel,p curl b_0(eta_p) at the weighted average Z_{p,i} = alpha_i
 * Z^{n+1,k}_{p,i} + (1 - alpha_i) Z^n_{p,i} (i = 1, ..., 4); one thread per marker.
 *
 * @param alpha Weights of the average (at least four entries): alpha[0:3] for eta, alpha[3] for v_parallel.
 * @param output_indices Marker columns of the three components (three entries); -1 skips a component.
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments (unused; part of the common evaluation signature).
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param epsilon Scaling parameter epsilon.
 * @param b2_1 Coefficients of the first component of the magnetic field as a 2-form.
 * @param b2_2 Coefficients of the second component of the magnetic field as a 2-form.
 * @param b2_3 Coefficients of the third component of the magnetic field as a 2-form.
 * @param curl_unit_b2_1 Coefficients of the first component of curl b_0 as a 2-form.
 * @param curl_unit_b2_2 Coefficients of the second component of curl b_0 as a 2-form.
 * @param curl_unit_b2_3 Coefficients of the third component of curl b_0 as a 2-form.
 *
 * Holes (markers[0, ip] == -1) are skipped, as in pyccel (which does not use valid_mks here).
 */
extern "C" __global__ void bstar_2form(
    const double* alpha, const long long* output_indices, MarkerArgs args_markers, DomainArgs args_domain,
    DerhamArgs args_derham, double epsilon, Array3D<double> b2_1, Array3D<double> b2_2, Array3D<double> b2_3,
    Array3D<double> curl_unit_b2_1, Array3D<double> curl_unit_b2_2, Array3D<double> curl_unit_b2_3) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    int n_markers = args_markers.n_markers;
    if (ip >= n_markers) return;

    // allocate stack arrays
    double eta_k[3], eta_n[3], eta[3], b2[3], b_star[3];

    // get marker arguments
    int first_pusher_idx = args_markers.first_pusher_idx;
    int first_shift_idx = args_markers.first_shift_idx;

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    for (int j = 0; j < 3; ++j) {
        eta_k[j] = args_markers.markers(j, ip) + args_markers.markers(first_shift_idx + j, ip);
        eta_n[j] = args_markers.markers(first_pusher_idx + j, ip);

        eta[j] = alpha[j] * eta_k[j] + (1.0 - alpha[j]) * eta_n[j];
        // numpy.mod(eta, 1.0) (Fortran MODULO): the result has the sign of the divisor
        eta[j] = eta[j] - floor(eta[j]);
    }

    double v_k = args_markers.markers(3, ip);
    double v_n = args_markers.markers(first_pusher_idx + 3, ip);
    double v = alpha[3] * v_k + (1.0 - alpha[3]) * v_n;

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta[0], eta[1], eta[2], args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // compute B*
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, b2_1, b2_2, b2_3, b2);

    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_unit_b2_1,
                                                 curl_unit_b2_2, curl_unit_b2_3, b_star);

    for (int j = 0; j < 3; ++j) {
        b_star[j] *= epsilon * v;
        b_star[j] += b2[j];
    }

    // save
    for (int j = 0; j < 3; ++j)
        if (output_indices[j] >= 0) args_markers.markers(output_indices[j], ip) = b_star[j];
}
