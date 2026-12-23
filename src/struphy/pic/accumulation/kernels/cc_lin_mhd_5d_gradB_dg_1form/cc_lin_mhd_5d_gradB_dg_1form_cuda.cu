#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Vector accumulation of CurrentCoupling5DGradB1form with the discrete-gradient algorithm (fixed-point iteration), as
 * in cc_lin_mhd_5d_gradB_dg_1form_kernels.cc_lin_mhd_5d_gradB_dg_1form (cc_lin_mhd_5d_gradB_dg with the magnetic fields
 * as 1-forms).
 *
 * B_p = 1 / B*_parallel ((bv + bv_eq) x)(b_0 x) [w_p mu_p (grad B_parallel + grad B_parallel,eq) ep_scale +
 * const_factor (eta_p - eta_p^n)] (/ sqrt(g) for basis_u = 2) at the midpoint eta_mid = (eta_p + eta_p^n) / 2,
 * wrapped into [0, 1) in periodic directions and folded (mirrored) into [0, 1] in non-periodic directions, where
 * eta_p^n is in the marker columns first_pusher_idx to first_pusher_idx + 2, with bv = G^{-1} B^1, bv_eq = G^{-1} B^1_eq
 * and B*_parallel = b_0 . (bv + bv_eq + epsilon v_parallel curl b_0 / sqrt(g)). One thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column 5,
 *     v_parallel in column 3 and mu in column mu_idx.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param vec1 First component of the vector data (V2 or H1vec); written with atomic additions.
 * @param vec2 Second component of the vector data; written with atomic additions.
 * @param vec3 Third component of the vector data; written with atomic additions.
 * @param epsilon Scaling parameter epsilon.
 * @param ep_scale Scaling factor of the coupling.
 * @param b1 Coefficients of the first component of the magnetic perturbation as a 1-form.
 * @param b2 Coefficients of the second component of the magnetic perturbation as a 1-form.
 * @param b3 Coefficients of the third component of the magnetic perturbation as a 1-form.
 * @param beq1 Coefficients of the first component of the equilibrium magnetic field as a 1-form.
 * @param beq2 Coefficients of the second component of the equilibrium magnetic field as a 1-form.
 * @param beq3 Coefficients of the third component of the equilibrium magnetic field as a 1-form.
 * @param norm_b11 Coefficients of the first component of the unit vector b_0 as a 1-form.
 * @param norm_b12 Coefficients of the second component of the unit vector b_0 as a 1-form.
 * @param norm_b13 Coefficients of the third component of the unit vector b_0 as a 1-form.
 * @param curl_norm_b1 Coefficients of the first component of curl b_0 as a 2-form.
 * @param curl_norm_b2 Coefficients of the second component of curl b_0 as a 2-form.
 * @param curl_norm_b3 Coefficients of the third component of curl b_0 as a 2-form.
 * @param grad_PB1 Coefficients of the first component of grad B_parallel as a 1-form.
 * @param grad_PB2 Coefficients of the second component of grad B_parallel as a 1-form.
 * @param grad_PB3 Coefficients of the third component of grad B_parallel as a 1-form.
 * @param grad_PBeq1 Coefficients of the first component of the equilibrium grad B_parallel as a 1-form.
 * @param grad_PBeq2 Coefficients of the second component of the equilibrium grad B_parallel as a 1-form.
 * @param grad_PBeq3 Coefficients of the third component of the equilibrium grad B_parallel as a 1-form.
 * @param basis_u Space of U: 0 (H1vec) or 2 (H(div)); other values deposit nothing.
 * @param const_factor Factor of the discrete-gradient correction along eta_p - eta_p^n.
 * @param periodic Whether each direction is periodic.
 *
 * Holes (markers[0, ip] == -1) are skipped; refilled markers
 * (first_pusher_idx == -1) are not, as in the pyccel kernel.
 */
extern "C" __global__ void cc_lin_mhd_5d_gradB_dg_1form(
    MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain, Array3D<double> vec1,
    Array3D<double> vec2, Array3D<double> vec3, double epsilon, double ep_scale, Array3D<double> b1,
    Array3D<double> b2, Array3D<double> b3, Array3D<double> beq1, Array3D<double> beq2, Array3D<double> beq3,
    Array3D<double> norm_b11, Array3D<double> norm_b12, Array3D<double> norm_b13, Array3D<double> curl_norm_b1,
    Array3D<double> curl_norm_b2, Array3D<double> curl_norm_b3, Array3D<double> grad_PB1, Array3D<double> grad_PB2,
    Array3D<double> grad_PB3, Array3D<double> grad_PBeq1, Array3D<double> grad_PBeq2, Array3D<double> grad_PBeq3,
    int basis_u, double const_factor, const bool* periodic) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    int mu_idx = args_markers.mu_idx;
    int first_pusher_idx = args_markers.first_pusher_idx;

    // allocate for magnetic field evaluation (3 x 3 matrices as nine row-major entries)
    double eta_diff[3], eta_mid[3];
    double b[3], bv[3], beq[3], beqv[3], bfull_star[3], curl_norm_b[3], norm_b1[3], grad_PB[3], grad_PBeq[3];
    double b_prod[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    double beq_prod[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    double norm_b_prod[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};

    // allocate for metric coeffs
    double dfm[9], df_inv[9], df_inv_t[9], g_inv[9];

    // allocate for filling
    double filling_v[3], tmp[9], tmp_v[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    // marker positions, mid point; numpy.mod (Fortran MODULO): the result has the sign of the divisor
    for (int j = 0; j < 3; ++j) {
        eta_mid[j] = (args_markers.markers(j, ip) + args_markers.markers(first_pusher_idx + j, ip)) / 2.0;
        if (periodic[j]) {
            eta_mid[j] = eta_mid[j] - floor(eta_mid[j]);
        } else {
            eta_mid[j] = eta_mid[j] - 2.0 * floor(eta_mid[j] / 2.0);
            if (eta_mid[j] > 1.0) eta_mid[j] = 2.0 - eta_mid[j];
        }

        eta_diff[j] = args_markers.markers(j, ip) - args_markers.markers(first_pusher_idx + j, ip);
    }

    // marker weight and velocity
    double weight = args_markers.markers(5, ip);
    double v = args_markers.markers(3, ip);
    double mu = args_markers.markers(mu_idx, ip);

    // b-field evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta_mid[0], eta_mid[1], eta_mid[2], args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta_mid[0], eta_mid[1], eta_mid[2], args_domain, dfm);

    double det_df = linalg_kernels::det(dfm);

    // needed metric coefficients
    linalg_kernels::matrix_inv_with_det(dfm, det_df, df_inv);
    linalg_kernels::transpose(df_inv, df_inv_t);
    linalg_kernels::matrix_matrix(df_inv, df_inv_t, g_inv);

    // b; 1form, and its vector-field components bv = G^{-1} b (the 2-form is det_df * bv)
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, b1, b2, b3, b);
    linalg_kernels::matrix_vector(g_inv, b, bv);

    // beq; 1form, and its vector-field components beqv = G^{-1} beq
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, beq1, beq2, beq3, beq);
    linalg_kernels::matrix_vector(g_inv, beq, beqv);

    // norm_b1; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, norm_b11, norm_b12,
                                                 norm_b13, norm_b1);

    // curl_norm_b; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_norm_b1,
                                                 curl_norm_b2, curl_norm_b3, curl_norm_b);

    // grad_PB; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_PB1, grad_PB2,
                                                 grad_PB3, grad_PB);

    // grad_PBeq; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_PBeq1, grad_PBeq2,
                                                 grad_PBeq3, grad_PBeq);

    // b_star; vector-field components (2-form divided by det_df)
    for (int j = 0; j < 3; ++j) bfull_star[j] = bv[j] + beqv[j] + curl_norm_b[j] * v * epsilon / det_df;

    // calculate abs_b_star_para (divided by det_df, which cancels with the det_df of the 2-form b)
    double abs_b_star_para = linalg_kernels::scalar_dot(norm_b1, bfull_star);

    // operator bvx() as matrix (row-major)
    b_prod[1] = -bv[2];
    b_prod[2] = +bv[1];
    b_prod[3] = +bv[2];
    b_prod[5] = -bv[0];
    b_prod[6] = -bv[1];
    b_prod[7] = +bv[0];

    beq_prod[1] = -beqv[2];
    beq_prod[2] = +beqv[1];
    beq_prod[3] = +beqv[2];
    beq_prod[5] = -beqv[0];
    beq_prod[6] = -beqv[1];
    beq_prod[7] = +beqv[0];

    norm_b_prod[1] = -norm_b1[2];
    norm_b_prod[2] = +norm_b1[1];
    norm_b_prod[3] = +norm_b1[2];
    norm_b_prod[5] = -norm_b1[0];
    norm_b_prod[6] = -norm_b1[1];
    norm_b_prod[7] = +norm_b1[0];

    if (basis_u == 0) {
        // beq * gradPBeq contribution
        linalg_kernels::matrix_matrix(beq_prod, norm_b_prod, tmp);
        linalg_kernels::matrix_vector(tmp, grad_PBeq, tmp_v);
        for (int j = 0; j < 3; ++j)
            filling_v[j] = weight * tmp_v[j] * mu / abs_b_star_para * ep_scale;

        // beq * gradPB contribution
        linalg_kernels::matrix_vector(tmp, grad_PB, tmp_v);
        for (int j = 0; j < 3; ++j)
            filling_v[j] += weight * tmp_v[j] * mu / abs_b_star_para * ep_scale;

        // beq * dg term contribution
        linalg_kernels::matrix_vector(tmp, eta_diff, tmp_v);
        for (int j = 0; j < 3; ++j) filling_v[j] += tmp_v[j] / abs_b_star_para * const_factor;

        // b * gradPBeq contribution
        linalg_kernels::matrix_matrix(b_prod, norm_b_prod, tmp);
        linalg_kernels::matrix_vector(tmp, grad_PBeq, tmp_v);
        for (int j = 0; j < 3; ++j)
            filling_v[j] += weight * tmp_v[j] * mu / abs_b_star_para * ep_scale;

        // b * gradPB contribution
        linalg_kernels::matrix_vector(tmp, grad_PB, tmp_v);
        for (int j = 0; j < 3; ++j)
            filling_v[j] += weight * tmp_v[j] * mu / abs_b_star_para * ep_scale;

        // b * dg term contribution
        linalg_kernels::matrix_vector(tmp, eta_diff, tmp_v);
        for (int j = 0; j < 3; ++j) filling_v[j] += tmp_v[j] / abs_b_star_para * const_factor;

        // call the appropriate matvec filler
        particle_to_mat_kernels::vec_fill_v0vec(args_derham, scratch, span1, span2, span3, vec1, vec2, vec3,
                                                filling_v[0], filling_v[1], filling_v[2]);
    } else if (basis_u == 2) {
        // beq * gradPBeq contribution
        linalg_kernels::matrix_matrix(beq_prod, norm_b_prod, tmp);
        linalg_kernels::matrix_vector(tmp, grad_PBeq, tmp_v);
        for (int j = 0; j < 3; ++j)
            filling_v[j] = weight * tmp_v[j] * mu / abs_b_star_para / det_df * ep_scale;

        // beq * gradPB contribution
        linalg_kernels::matrix_vector(tmp, grad_PB, tmp_v);
        for (int j = 0; j < 3; ++j)
            filling_v[j] += weight * tmp_v[j] * mu / abs_b_star_para / det_df * ep_scale;

        // beq * dg term contribution
        linalg_kernels::matrix_vector(tmp, eta_diff, tmp_v);
        for (int j = 0; j < 3; ++j) filling_v[j] += tmp_v[j] / abs_b_star_para / det_df * const_factor;

        // b * gradPBeq contribution
        linalg_kernels::matrix_matrix(b_prod, norm_b_prod, tmp);
        linalg_kernels::matrix_vector(tmp, grad_PBeq, tmp_v);
        for (int j = 0; j < 3; ++j)
            filling_v[j] += weight * tmp_v[j] * mu / abs_b_star_para / det_df * ep_scale;

        // b * gradPB contribution
        linalg_kernels::matrix_vector(tmp, grad_PB, tmp_v);
        for (int j = 0; j < 3; ++j)
            filling_v[j] += weight * tmp_v[j] * mu / abs_b_star_para / det_df * ep_scale;

        // b * dg term contribution
        linalg_kernels::matrix_vector(tmp, eta_diff, tmp_v);
        for (int j = 0; j < 3; ++j) filling_v[j] += tmp_v[j] / abs_b_star_para / det_df * const_factor;

        // call the appropriate matvec filler
        particle_to_mat_kernels::vec_fill_v2(args_derham, scratch, span1, span2, span3, vec1, vec2, vec3,
                                             filling_v[0], filling_v[1], filling_v[2]);
    }
}
