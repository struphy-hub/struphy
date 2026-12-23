#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the antisymmetric CurrentCoupling5DDensity1form matrix, as in
 * cc_lin_mhd_5d_D_1form_kernels.cc_lin_mhd_5d_D_1form (cc_lin_mhd_5d_D with the magnetic field as a 1-form B^1).
 *
 * With bv = G^{-1} B^1 and fac = -w_p (1 - B_parallel / B*_parallel) ep_scale / epsilon, the filling matrix is fac
 * sqrt(g) (bv x) for basis_u = 0, fac (B^1 x) / sqrt(g) for basis_u = 1 and fac (bv x) / sqrt(g) for basis_u = 2
 * (sqrt(g) = det(DF)); its upper blocks 12, 13 and 23 are deposited. One thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column 5.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param mat12 Block (mu, nu) = (1, 2) of the stencil matrix data; written with atomic additions.
 * @param mat13 Block (mu, nu) = (1, 3) of the stencil matrix data; written with atomic additions.
 * @param mat23 Block (mu, nu) = (2, 3) of the stencil matrix data; written with atomic additions.
 * @param epsilon Scaling parameter epsilon.
 * @param ep_scale Scaling factor of the coupling.
 * @param b1_1 Coefficients of the first component of the magnetic field as a 1-form.
 * @param b1_2 Coefficients of the second component of the magnetic field as a 1-form.
 * @param b1_3 Coefficients of the third component of the magnetic field as a 1-form.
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
extern "C" __global__ void cc_lin_mhd_5d_D_1form(
    MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain, Array6D<double> mat12,
    Array6D<double> mat13, Array6D<double> mat23, double epsilon, double ep_scale, Array3D<double> b1_1,
    Array3D<double> b1_2, Array3D<double> b1_3, Array3D<double> norm_b11, Array3D<double> norm_b12,
    Array3D<double> norm_b13, Array3D<double> curl_norm_b1, Array3D<double> curl_norm_b2,
    Array3D<double> curl_norm_b3, int basis_u) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate for magnetic field evaluation (1-form and vector-field components)
    double b1[3], bv[3];

    // allocate for metric coefficients (3 x 3 matrices as nine row-major entries)
    double dfm[9], df_inv[9], df_inv_t[9], g_inv[9];

    // containers for fields
    double curl_norm_b[3], norm_b1[3], b_star[3];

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

    // b1; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, b1_1, b1_2, b1_3, b1);

    // norm_b1; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, norm_b11, norm_b12,
                                                 norm_b13, norm_b1);

    // curl_norm_b; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_norm_b1,
                                                 curl_norm_b2, curl_norm_b3, curl_norm_b);

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    double det_df = linalg_kernels::det(dfm);

    // needed metric coefficients
    linalg_kernels::matrix_inv_with_det(dfm, det_df, df_inv);
    linalg_kernels::transpose(df_inv, df_inv_t);
    linalg_kernels::matrix_matrix(df_inv, df_inv_t, g_inv);

    // vector-field components bv = G^{-1} b1 (the 2-form is det_df * bv)
    linalg_kernels::matrix_vector(g_inv, b1, bv);

    // Bstar in vector-field components (2-form Bstar divided by det_df)
    for (int j = 0; j < 3; ++j) b_star[j] = bv[j] + epsilon * v * curl_norm_b[j] / det_df;

    // calculate b_para and b_star_para (both divided by det_df, which cancels in the ratio)
    double b_para = linalg_kernels::scalar_dot(norm_b1, bv);

    double b_star_para = linalg_kernels::scalar_dot(norm_b1, b_star);

    // calculate scaling constant
    double density_const = 1 - b_para / b_star_para;

    // marker weight
    double weight = args_markers.markers(5, ip);

    // common factor of the filling functions
    double fac = -weight * density_const * ep_scale / epsilon;

    if (basis_u == 0) {
        // filling functions: 2-form bx() = det_df * bvx()
        double filling_m12 = -fac * bv[2] * det_df;
        double filling_m13 = +fac * bv[1] * det_df;
        double filling_m23 = -fac * bv[0] * det_df;

        // call the appropriate matvec filler
        particle_to_mat_kernels::mat_fill_v0vec_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                     filling_m12, filling_m13, filling_m23);
    } else if (basis_u == 1) {
        // filling functions: G^{-1} (2-form bx()) G^{-1} = b1x() / det_df
        double filling_m12 = -fac * b1[2] / det_df;
        double filling_m13 = +fac * b1[1] / det_df;
        double filling_m23 = -fac * b1[0] / det_df;

        // call the appropriate matvec filler
        particle_to_mat_kernels::mat_fill_v1_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                  filling_m12, filling_m13, filling_m23);
    } else if (basis_u == 2) {
        // filling functions: (2-form bx()) / det_df**2 = bvx() / det_df
        double filling_m12 = -fac * bv[2] / det_df;
        double filling_m13 = +fac * bv[1] / det_df;
        double filling_m23 = -fac * bv[0] / det_df;

        // call the appropriate matvec filler
        particle_to_mat_kernels::mat_fill_v2_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                  filling_m12, filling_m13, filling_m23);
    }
}
