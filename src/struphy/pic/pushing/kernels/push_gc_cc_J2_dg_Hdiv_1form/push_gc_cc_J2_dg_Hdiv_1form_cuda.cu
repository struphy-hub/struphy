#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * One fixed-point iteration of the discrete-gradient position push of CurrentCoupling5DGradB1form with U in H(div), as
 * in push_gc_cc_J2_dg_Hdiv_1form_kernels.push_gc_cc_J2_dg_Hdiv_1form.
 *
 * eta_p <- alpha (eta_p^n - dt (b_0 x)(bv x) (U^2 + const_factor Ud^2) / (sqrt(g) (B*_parallel / sqrt(g)))) + (1 - alpha)
 * eta_p,
 * evaluated at the mid-point mod((eta_p + eta_p^n) / 2, 1), with eta_p^n in the marker rows from first_pusher_idx; one
 * thread per marker.
 *
 * 1-form version of push_gc_cc_J2_dg_Hdiv: the kernel uses the vector-field components bv = G^{-1} B^1 of the
 * magnetic field (the 2-form is sqrt(g) bv) and B*_parallel / sqrt(g); the factor sqrt(g) cancels in their ratio.
 *
 * @param dt Time step.
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param epsilon Scaling parameter epsilon.
 * @param b1 Coefficients of the first component of the magnetic field as a 1-form.
 * @param b2 Coefficients of the second component of the magnetic field as a 1-form.
 * @param b3 Coefficients of the third component of the magnetic field as a 1-form.
 * @param norm_b11 Coefficients of the first component of the unit vector b_0 as a 1-form.
 * @param norm_b12 Coefficients of the second component of b_0 as a 1-form.
 * @param norm_b13 Coefficients of the third component of b_0 as a 1-form.
 * @param curl_norm_b1 Coefficients of the first component of curl b_0 as a 2-form.
 * @param curl_norm_b2 Coefficients of the second component of curl b_0 as a 2-form.
 * @param curl_norm_b3 Coefficients of the third component of curl b_0 as a 2-form.
 * @param u1 Coefficients of the first component of U as a 2-form.
 * @param u2 Coefficients of the second component of U as a 2-form.
 * @param u3 Coefficients of the third component of U as a 2-form.
 * @param ud1 Coefficients of the first component of the difference Ud = U^(n+1,k) - U^n as a 2-form.
 * @param ud2 Coefficients of the second component of the difference Ud = U^(n+1,k) - U^n as a 2-form.
 * @param ud3 Coefficients of the third component of the difference Ud = U^(n+1,k) - U^n as a 2-form.
 * @param const_factor Discrete-gradient factor of Ud (energy defect divided by the squared distance).
 * @param alpha Relaxation factor of the fixed-point iteration (1: no relaxation).
 *
 * Holes (markers[0, ip] == -1) are skipped. The kernel applies no boundary conditions, as in pyccel.
 */
extern "C" __global__ void push_gc_cc_J2_dg_Hdiv_1form(
    double dt, MarkerArgs args_markers, DomainArgs args_domain, DerhamArgs args_derham, double epsilon,
    Array3D<double> b1, Array3D<double> b2, Array3D<double> b3, Array3D<double> norm_b11, Array3D<double> norm_b12,
    Array3D<double> norm_b13, Array3D<double> curl_norm_b1, Array3D<double> curl_norm_b2,
    Array3D<double> curl_norm_b3, Array3D<double> u1, Array3D<double> u2, Array3D<double> u3,
    Array3D<double> ud1, Array3D<double> ud2, Array3D<double> ud3, double const_factor, double alpha) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    int n_markers = args_markers.n_markers;
    if (ip >= n_markers) return;

    // allocate metric coeffs
    double dfm[9], df_inv[9], df_inv_t[9], g_inv[9];

    // containers for fields
    double tmp1[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    double tmp2[3] = {0., 0., 0.};
    double b_prod[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    double norm_b_prod[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    double e[3], u[3], ud[3], bb[3], bv[3], b_star[3], norm_b1[3], curl_norm_b[3];
    double eta_old[3], eta_mid[3];

    // get marker arguments
    int first_pusher_idx = args_markers.first_pusher_idx;

    // check if marker is a hole
    if (args_markers.markers(0, ip) == -1.0) return;

    // marker positions, mid point
    for (int j = 0; j < 3; ++j) {
        eta_old[j] = args_markers.markers(j, ip);
        eta_mid[j] = (args_markers.markers(j, ip) + args_markers.markers(first_pusher_idx + j, ip)) / 2.0;
        // numpy.mod(eta_mid, 1.0) (Fortran MODULO): the result has the sign of the divisor
        eta_mid[j] = eta_mid[j] - floor(eta_mid[j]);
    }

    double v = args_markers.markers(3, ip);

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta_mid[0], eta_mid[1], eta_mid[2], args_domain, dfm);

    // metric coeffs
    double det_df = linalg_kernels::det(dfm);
    linalg_kernels::matrix_inv_with_det(dfm, det_df, df_inv);
    linalg_kernels::transpose(df_inv, df_inv_t);
    linalg_kernels::matrix_matrix(df_inv, df_inv_t, g_inv);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta_mid[0], eta_mid[1], eta_mid[2], args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // b; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, b1, b2, b3, bb);

    // u; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, u1, u2, u3, u);

    // ud; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, ud1, ud2, ud3, ud);

    // norm_b1; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, norm_b11, norm_b12,
                                                 norm_b13, norm_b1);

    // curl_norm_b; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_norm_b1,
                                                 curl_norm_b2, curl_norm_b3, curl_norm_b);

    // vector-field components bv = G^{-1} b (the 2-form is det_df * bv)
    linalg_kernels::matrix_vector(g_inv, bb, bv);

    // operator bvx() as matrix (row-major)
    b_prod[1] = -bv[2];
    b_prod[2] = +bv[1];
    b_prod[3] = +bv[2];
    b_prod[5] = -bv[0];
    b_prod[6] = -bv[1];
    b_prod[7] = +bv[0];

    norm_b_prod[1] = -norm_b1[2];
    norm_b_prod[2] = +norm_b1[1];
    norm_b_prod[3] = +norm_b1[2];
    norm_b_prod[5] = -norm_b1[0];
    norm_b_prod[6] = -norm_b1[1];
    norm_b_prod[7] = +norm_b1[0];

    // b_star; vector-field components (2-form divided by det_df)
    for (int j = 0; j < 3; ++j) b_star[j] = bv[j] + curl_norm_b[j] * v * epsilon / det_df;

    // calculate abs_b_star_para (divided by det_df, which cancels with the det_df of the 2-form b)
    double abs_b_star_para = linalg_kernels::scalar_dot(norm_b1, b_star);

    linalg_kernels::matrix_matrix(norm_b_prod, b_prod, tmp1);
    linalg_kernels::matrix_vector(tmp1, u, e);
    linalg_kernels::matrix_vector(tmp1, ud, tmp2);

    for (int j = 0; j < 3; ++j) {
        tmp2[j] *= const_factor;
        e[j] += tmp2[j];
        e[j] /= abs_b_star_para;
        e[j] /= det_df;
    }

    for (int j = 0; j < 3; ++j) {
        args_markers.markers(j, ip) = args_markers.markers(first_pusher_idx + j, ip) - dt * e[j];
        args_markers.markers(j, ip) *= alpha;
        args_markers.markers(j, ip) += eta_old[j] * (1.0 - alpha);
    }
}
