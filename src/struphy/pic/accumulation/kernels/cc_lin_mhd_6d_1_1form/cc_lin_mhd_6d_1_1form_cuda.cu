#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the antisymmetric density matrix of CurrentCoupling6DDensity1form, as in
 * cc_lin_mhd_6d_1_1form_kernels.cc_lin_mhd_6d_1_1form (cc_lin_mhd_6d_1 with the magnetic field as a 1-form).
 *
 * Filling functions (upper blocks (1,2), (1,3), (2,3) only), with B^v = G^{-1} B1:
 *     basis_u = 0: A_p = -w_p s det(DF) B^v_x,
 *     basis_u = 1: A_p = -w_p s B1_x / det(DF),
 *     basis_u = 2: A_p = -w_p s B^v_x / det(DF),
 * where a_x c = a x c and s = scale_mat; one thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column 6.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param mat12 (1,2)-block data of the u-space block matrix; written with atomic additions.
 * @param mat13 (1,3)-block data; written atomically.
 * @param mat23 (2,3)-block data; written atomically.
 * @param b1_1 Coefficients of the first component of the magnetic field as a 1-form.
 * @param b1_2 Coefficients of the second component of the magnetic field as a 1-form.
 * @param b1_3 Coefficients of the third component of the magnetic field as a 1-form.
 * @param basis_u Space of u: 0 (H1vec), 1 (H(curl)) or 2 (H(div)); other values accumulate nothing.
 * @param scale_mat Scaling factor of the matrix.
 * @param boundary_cut Markers with eta1 < boundary_cut or eta1 > 1 - boundary_cut are not accumulated.
 *
 * Holes (markers[0, ip] == -1) are skipped. Many threads add to the same entries, so the summation order (and the
 * last bits of the result) differs from the pyccel loop.
 */
extern "C" __global__ void cc_lin_mhd_6d_1_1form(MarkerArgs args_markers, DerhamArgs args_derham,
                                                 DomainArgs args_domain, Array6D<double> mat12, Array6D<double> mat13,
                                                 Array6D<double> mat23, Array3D<double> b1_1, Array3D<double> b1_2,
                                                 Array3D<double> b1_3, int basis_u, double scale_mat,
                                                 double boundary_cut) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate for magnetic field evaluation (1-form and vector-field components; 3 x 3 matrices as nine row-major
    // entries)
    double b[3], b_vec[3], b_prod[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // allocate for metric coefficients
    double dfm[9], df_inv[9], df_inv_t[9], g_inv[9];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    // boundary cut
    if (args_markers.markers(0, ip) < boundary_cut || args_markers.markers(0, ip) > 1.0 - boundary_cut) return;

    // marker positions
    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    // b-field evaluation (1-form components); CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, b1_1, b1_2, b1_3, b);

    // evaluate Jacobian matrix and Jacobian determinant
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    double det_df = linalg_kernels::det(dfm);

    // marker weight
    double weight = args_markers.markers(6, ip);

    double fac;
    if (basis_u == 1) {
        // F_p = [b1]_x / det_df
        for (int j = 0; j < 3; ++j) b_vec[j] = b[j];
        fac = -weight * scale_mat / det_df;
    } else {
        // vector-field components b^v = G^(-1) b1
        linalg_kernels::matrix_inv_with_det(dfm, det_df, df_inv);
        linalg_kernels::transpose(df_inv, df_inv_t);
        linalg_kernels::matrix_matrix(df_inv, df_inv_t, g_inv);
        linalg_kernels::matrix_vector(g_inv, b, b_vec);

        // F_p = det_df * [b^v]_x (H1vec) or [b^v]_x / det_df (Hdiv)
        if (basis_u == 0)
            fac = -weight * scale_mat * det_df;
        else
            fac = -weight * scale_mat / det_df;
    }

    // operator bx() as matrix
    b_prod[1] = -b_vec[2];
    b_prod[2] = +b_vec[1];
    b_prod[3] = +b_vec[2];
    b_prod[5] = -b_vec[0];
    b_prod[6] = -b_vec[1];
    b_prod[7] = +b_vec[0];

    // filling functions
    double filling_m12 = fac * b_prod[1];
    double filling_m13 = fac * b_prod[2];
    double filling_m23 = fac * b_prod[5];

    // call the appropriate matvec filler
    if (basis_u == 0) {
        particle_to_mat_kernels::mat_fill_v0vec_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                     filling_m12, filling_m13, filling_m23);
    } else if (basis_u == 1) {
        particle_to_mat_kernels::mat_fill_v1_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                  filling_m12, filling_m13, filling_m23);
    } else if (basis_u == 2) {
        particle_to_mat_kernels::mat_fill_v2_asym(args_derham, scratch, span1, span2, span3, mat12, mat13, mat23,
                                                  filling_m12, filling_m13, filling_m23);
    }
}
