#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the symmetric matrix and the vector of CurrentCoupling5DCurlb1form, as in
 * cc_lin_mhd_5d_curlb_1form_kernels.cc_lin_mhd_5d_curlb_1form (cc_lin_mhd_5d_curlb with the magnetic field as a
 * 1-form).
 *
 * With bv = G^{-1} B^1 (the 2-form is sqrt(g) bv), c = curl b_0 (2-form) and B*_parallel = b_0 . (bv + epsilon
 * v_parallel c / sqrt(g)), the fillings are A_p = w_p v_parallel^2 / B*_parallel^2 (bv x) c c^T (bv x)^T ep_scale (/ g
 * for basis_u = 2) and B_p = w_p v_parallel^2 / B*_parallel (bv x c) ep_scale (/ sqrt(g) for basis_u = 2). One thread
 * per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column 5.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param mat11 Block (mu, nu) = (1, 1) of the stencil matrix data; written with atomic additions.
 * @param mat12 Block (mu, nu) = (1, 2) of the stencil matrix data; written with atomic additions.
 * @param mat13 Block (mu, nu) = (1, 3) of the stencil matrix data; written with atomic additions.
 * @param mat22 Block (mu, nu) = (2, 2) of the stencil matrix data; written with atomic additions.
 * @param mat23 Block (mu, nu) = (2, 3) of the stencil matrix data; written with atomic additions.
 * @param mat33 Block (mu, nu) = (3, 3) of the stencil matrix data; written with atomic additions.
 * @param vec1 First component of the vector data (V2 or H1vec); written with atomic additions.
 * @param vec2 Second component of the vector data; written with atomic additions.
 * @param vec3 Third component of the vector data; written with atomic additions.
 * @param epsilon Scaling parameter epsilon.
 * @param ep_scale Scaling factor of the coupling.
 * @param b1 Coefficients of the first component of the magnetic field as a 1-form.
 * @param b2 Coefficients of the second component of the magnetic field as a 1-form.
 * @param b3 Coefficients of the third component of the magnetic field as a 1-form.
 * @param norm_b11 Coefficients of the first component of the unit vector b_0 as a 1-form.
 * @param norm_b12 Coefficients of the second component of the unit vector b_0 as a 1-form.
 * @param norm_b13 Coefficients of the third component of the unit vector b_0 as a 1-form.
 * @param curl_norm_b1 Coefficients of the first component of curl b_0 as a 2-form.
 * @param curl_norm_b2 Coefficients of the second component of curl b_0 as a 2-form.
 * @param curl_norm_b3 Coefficients of the third component of curl b_0 as a 2-form.
 * @param basis_u Space of U: 0 (H1vec) or 2 (H(div)); other values deposit nothing.
 *
 * Holes (markers[0, ip] == -1) are skipped.
 */
extern "C" __global__ void cc_lin_mhd_5d_curlb_1form(
    MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain, Array6D<double> mat11,
    Array6D<double> mat12, Array6D<double> mat13, Array6D<double> mat22, Array6D<double> mat23,
    Array6D<double> mat33, Array3D<double> vec1, Array3D<double> vec2, Array3D<double> vec3, double epsilon,
    double ep_scale, Array3D<double> b1, Array3D<double> b2, Array3D<double> b3, Array3D<double> norm_b11,
    Array3D<double> norm_b12, Array3D<double> norm_b13, Array3D<double> curl_norm_b1, Array3D<double> curl_norm_b2,
    Array3D<double> curl_norm_b3, int basis_u) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate for magnetic field evaluation (3 x 3 matrices as nine row-major entries)
    double b[3], bv[3], bfull_star[3], norm_b1[3], curl_norm_b[3];
    double b_prod[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    double b_prod_neg[9];

    // allocate for metric coeffs
    double dfm[9], df_inv[9], df_inv_t[9], g_inv[9];

    // allocate for filling
    double filling_m[9], filling_v[3];
    double tmp[9], tmp1[9], tmp_m[9], tmp_v[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    // marker positions
    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    // marker weight and velocity
    double weight = args_markers.markers(5, ip);
    double v = args_markers.markers(3, ip);

    // b-field evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    double det_df = linalg_kernels::det(dfm);

    // needed metric coefficients
    linalg_kernels::matrix_inv_with_det(dfm, det_df, df_inv);
    linalg_kernels::transpose(df_inv, df_inv_t);
    linalg_kernels::matrix_matrix(df_inv, df_inv_t, g_inv);

    // b; 1form, and its vector-field components bv = G^{-1} b (the 2-form is det_df * bv)
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, b1, b2, b3, b);
    linalg_kernels::matrix_vector(g_inv, b, bv);

    // norm_b1; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, norm_b11, norm_b12,
                                                 norm_b13, norm_b1);

    // curl_norm_b; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_norm_b1,
                                                 curl_norm_b2, curl_norm_b3, curl_norm_b);

    // b_star; vector-field components (2-form divided by det_df)
    for (int j = 0; j < 3; ++j) bfull_star[j] = bv[j] + curl_norm_b[j] * v * epsilon / det_df;

    // calculate abs_b_star_para (divided by det_df, which cancels with the det_df of the 2-form b)
    double abs_b_star_para = linalg_kernels::scalar_dot(norm_b1, bfull_star);

    // calculate tensor product of two curl_norm_b
    linalg_kernels::outer(curl_norm_b, curl_norm_b, tmp);

    // operator bvx() as matrix
    b_prod[1] = -bv[2];
    b_prod[2] = +bv[1];
    b_prod[3] = +bv[2];
    b_prod[5] = -bv[0];
    b_prod[6] = -bv[1];
    b_prod[7] = +bv[0];

    for (int j = 0; j < 9; ++j) b_prod_neg[j] = -1.0 * b_prod[j];

    if (basis_u == 0) {
        linalg_kernels::matrix_matrix(b_prod, tmp, tmp1);
        linalg_kernels::matrix_matrix(tmp1, b_prod_neg, tmp_m);
        linalg_kernels::matrix_vector(b_prod, curl_norm_b, tmp_v);

        for (int j = 0; j < 9; ++j)
            filling_m[j] = weight * tmp_m[j] * (v * v) / (abs_b_star_para * abs_b_star_para) *
                           ep_scale;
        for (int j = 0; j < 3; ++j)
            filling_v[j] = weight * tmp_v[j] * (v * v) / abs_b_star_para * ep_scale;

        // call the appropriate matvec filler
        particle_to_mat_kernels::m_v_fill_v0vec_symm(args_derham, scratch, span1, span2, span3, mat11, mat12, mat13,
                                                     mat22, mat23, mat33, filling_m[0], filling_m[1], filling_m[2],
                                                     filling_m[4], filling_m[5], filling_m[8], vec1, vec2, vec3,
                                                     filling_v[0], filling_v[1], filling_v[2]);
    } else if (basis_u == 2) {
        linalg_kernels::matrix_matrix(b_prod, tmp, tmp1);
        linalg_kernels::matrix_matrix(tmp1, b_prod_neg, tmp_m);
        linalg_kernels::matrix_vector(b_prod, curl_norm_b, tmp_v);

        for (int j = 0; j < 9; ++j)
            filling_m[j] = weight * tmp_m[j] * (v * v) / (abs_b_star_para * abs_b_star_para) / (det_df * det_df) *
                           ep_scale;
        for (int j = 0; j < 3; ++j)
            filling_v[j] = weight * tmp_v[j] * (v * v) / abs_b_star_para / det_df * ep_scale;

        // call the appropriate matvec filler
        particle_to_mat_kernels::m_v_fill_v2_symm(args_derham, scratch, span1, span2, span3, mat11, mat12, mat13,
                                                  mat22, mat23, mat33, filling_m[0], filling_m[1], filling_m[2],
                                                  filling_m[4], filling_m[5], filling_m[8], vec1, vec2, vec3,
                                                  filling_v[0], filling_v[1], filling_v[2]);
    }
}
