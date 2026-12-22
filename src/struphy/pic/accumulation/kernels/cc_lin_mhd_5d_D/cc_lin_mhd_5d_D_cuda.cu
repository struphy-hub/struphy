#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the antisymmetric CurrentCoupling5DDensity matrix, as in cc_lin_mhd_5d_D_kernels.cc_lin_mhd_5d_D.
 *
 * The filling matrix is fac (B x) for basis_u = 0, fac G^{-1} (B x) G^{-1} for basis_u = 1 and fac (B x) / det(DF)^2
 * for basis_u = 2, with fac = -w_p (1 - B_parallel / B*_parallel) ep_scale / epsilon; its upper blocks 12, 13 and 23
 * are deposited. One thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column 5.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param mat12 Block (mu, nu) = (1, 2) of the stencil matrix data; written with atomic additions.
 * @param mat13 Block (mu, nu) = (1, 3) of the stencil matrix data; written with atomic additions.
 * @param mat23 Block (mu, nu) = (2, 3) of the stencil matrix data; written with atomic additions.
 * @param epsilon Scaling parameter epsilon.
 * @param ep_scale Scaling factor of the coupling.
 * @param b2_1 Coefficients of the first component of the magnetic field as a 2-form.
 * @param b2_2 Coefficients of the second component of the magnetic field as a 2-form.
 * @param b2_3 Coefficients of the third component of the magnetic field as a 2-form.
 * @param norm_b11 Coefficients of the first component of the unit vector b_0 as a 1-form.
 * @param norm_b12 Coefficients of the second component of the unit vector b_0 as a 1-form.
 * @param norm_b13 Coefficients of the third component of the unit vector b_0 as a 1-form.
 * @param curl_norm_b1 Coefficients of the first component of curl b_0 as a 2-form.
 * @param curl_norm_b2 Coefficients of the second component of curl b_0 as a 2-form.
 * @param curl_norm_b3 Coefficients of the third component of curl b_0 as a 2-form.
 * @param basis_u Space of U: 0 (H1vec), 1 (H(curl)) or 2 (H(div)); other values deposit nothing.
 *
 * Holes (markers[0, ip] == -1) are skipped.
 */
extern "C" __global__ void cc_lin_mhd_5d_D(
    MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain, Array6D<double> mat12,
    Array6D<double> mat13, Array6D<double> mat23, double epsilon, double ep_scale, Array3D<double> b2_1,
    Array3D<double> b2_2, Array3D<double> b2_3, Array3D<double> norm_b11, Array3D<double> norm_b12,
    Array3D<double> norm_b13, Array3D<double> curl_norm_b1, Array3D<double> curl_norm_b2,
    Array3D<double> curl_norm_b3, int basis_u) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate for magnetic field evaluation (3 x 3 matrices as nine row-major entries)
    double b[3], b_prod[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};

    // allocate for metric coefficients
    double dfm[9], df_inv[9], df_inv_t[9], g_inv[9];

    // containers for fields
    double curl_norm_b[3], norm_b1[3], b_star[3];

    // allocate some temporary buffers for filling
    double tmp1[9], tmp2[9];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    // marker positions
    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    double v = args_markers.markers(3, ip);

    // b-field evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // b; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, b2_1, b2_2, b2_3, b);

    // norm_b1; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, norm_b11, norm_b12,
                                                 norm_b13, norm_b1);

    // curl_norm_b; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_norm_b1,
                                                 curl_norm_b2, curl_norm_b3, curl_norm_b);

    // operator bx() as matrix
    b_prod[1] = -b[2];
    b_prod[2] = +b[1];
    b_prod[3] = +b[2];
    b_prod[5] = -b[0];
    b_prod[6] = -b[1];
    b_prod[7] = +b[0];

    // evaluate Jacobian matrix and Jacobian determinant
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    double det_df = linalg_kernels::det(dfm);

    // calculate Bstar and transform to H1vec
    for (int j = 0; j < 3; ++j) b_star[j] = b[j] + epsilon * v * curl_norm_b[j];

    // calculate b_para and b_star_para
    double b_para = linalg_kernels::scalar_dot(norm_b1, b);

    double b_star_para = linalg_kernels::scalar_dot(norm_b1, b_star);

    // calculate scaling constant
    double density_const = 1 - b_para / b_star_para;

    // marker weight
    double weight = args_markers.markers(5, ip);

    if (basis_u == 0) {
        // filling functions
        double filling_m12 = -weight * density_const * b_prod[1] * ep_scale / epsilon;
        double filling_m13 = -weight * density_const * b_prod[2] * ep_scale / epsilon;
        double filling_m23 = -weight * density_const * b_prod[5] * ep_scale / epsilon;

        // call the appropriate matvec filler
        particle_to_mat_kernels::mat_fill_v0vec_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                     filling_m12, filling_m13, filling_m23);
    } else if (basis_u == 1) {
        // filling functions
        linalg_kernels::matrix_inv_with_det(dfm, det_df, df_inv);
        linalg_kernels::transpose(df_inv, df_inv_t);
        linalg_kernels::matrix_matrix(df_inv, df_inv_t, g_inv);
        linalg_kernels::matrix_matrix(g_inv, b_prod, tmp1);
        linalg_kernels::matrix_matrix(tmp1, g_inv, tmp2);

        double filling_m12 = -weight * density_const * tmp2[1] * ep_scale / epsilon;
        double filling_m13 = -weight * density_const * tmp2[2] * ep_scale / epsilon;
        double filling_m23 = -weight * density_const * tmp2[5] * ep_scale / epsilon;

        // call the appropriate matvec filler
        particle_to_mat_kernels::mat_fill_v1_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                  filling_m12, filling_m13, filling_m23);
    } else if (basis_u == 2) {
        // filling functions
        double filling_m12 = -weight * density_const * b_prod[1] * ep_scale / epsilon / (det_df * det_df);
        double filling_m13 = -weight * density_const * b_prod[2] * ep_scale / epsilon / (det_df * det_df);
        double filling_m23 = -weight * density_const * b_prod[5] * ep_scale / epsilon / (det_df * det_df);

        // call the appropriate matvec filler
        particle_to_mat_kernels::mat_fill_v2_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                  filling_m12, filling_m13, filling_m23);
    }
}
