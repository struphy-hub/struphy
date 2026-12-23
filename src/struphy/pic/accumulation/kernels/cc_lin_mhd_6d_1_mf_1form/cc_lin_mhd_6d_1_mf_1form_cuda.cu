#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Store the upper entries (F_12, F_13, F_23) of the antisymmetric filling F_p of the density matrix of
 * CurrentCoupling6DDensity1form per marker, as in cc_lin_mhd_6d_1_mf_1form_kernels.cc_lin_mhd_6d_1_mf_1form (the
 * filling of cc_lin_mhd_6d_1_1form, for marker_operator_asym_dot); one thread per marker.
 *
 * With B^v = G^{-1} B1, F_p = -w_p s det(DF) B^v_x (basis_u = 0), -w_p s B1_x / det(DF) (basis_u = 1) or
 * -w_p s B^v_x / det(DF) (otherwise), where a_x c = a x c and s = scale_mat.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column 6.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param b1_1 Coefficients of the first component of the magnetic field as a 1-form.
 * @param b1_2 Coefficients of the second component of the magnetic field as a 1-form.
 * @param b1_3 Coefficients of the third component of the magnetic field as a 1-form.
 * @param basis_u Space of u: 0 (H1vec), 1 (H(curl)) or 2 (H(div)).
 * @param scale_mat Scaling factor of the matrix.
 * @param boundary_cut Markers with eta1 < boundary_cut or eta1 > 1 - boundary_cut get zero fillings.
 * @param column First of the three marker columns that receive F_12, F_13, F_23.
 *
 * Holes (markers[0, ip] == -1) are skipped. Each thread writes only its own marker, so no atomics are needed.
 */
extern "C" __global__ void cc_lin_mhd_6d_1_mf_1form(MarkerArgs args_markers, DerhamArgs args_derham,
                                                    DomainArgs args_domain, Array3D<double> b1_1, Array3D<double> b1_2,
                                                    Array3D<double> b1_3, int basis_u, double scale_mat,
                                                    double boundary_cut, int column) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // magnetic field and metric coefficients (3 x 3 matrices as nine row-major entries)
    double b[3], b_vec[3];
    double dfm[9], df_inv[9], df_inv_t[9], g_inv[9];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    // boundary cut
    if (args_markers.markers(0, ip) < boundary_cut || args_markers.markers(0, ip) > 1.0 - boundary_cut) {
        args_markers.markers(column, ip) = 0.0;
        args_markers.markers(column + 1, ip) = 0.0;
        args_markers.markers(column + 2, ip) = 0.0;
        return;
    }

    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    // CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);

    // magnetic field: 1-form components
    evaluation_kernels_3d::eval_1form_spline_mpi(scratch.span1, scratch.span2, scratch.span3, args_derham, scratch,
                                                 b1_1, b1_2, b1_3, b);

    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);
    double det_df = linalg_kernels::det(dfm);

    double fac;
    if (basis_u == 1) {
        // F_p = [b1]_x / det_df
        for (int j = 0; j < 3; ++j) b_vec[j] = b[j];
        fac = -args_markers.markers(6, ip) * scale_mat / det_df;
    } else {
        // vector-field components b^v = G^(-1) b1
        linalg_kernels::matrix_inv_with_det(dfm, det_df, df_inv);
        linalg_kernels::transpose(df_inv, df_inv_t);
        linalg_kernels::matrix_matrix(df_inv, df_inv_t, g_inv);
        linalg_kernels::matrix_vector(g_inv, b, b_vec);

        // F_p = det_df * [b^v]_x (H1vec) or [b^v]_x / det_df (Hdiv)
        if (basis_u == 0)
            fac = -args_markers.markers(6, ip) * scale_mat * det_df;
        else
            fac = -args_markers.markers(6, ip) * scale_mat / det_df;
    }

    // entries 12, 13, 23 of the operator bx() as matrix
    args_markers.markers(column, ip) = -fac * b_vec[2];
    args_markers.markers(column + 1, ip) = fac * b_vec[1];
    args_markers.markers(column + 2, ip) = -fac * b_vec[0];
}
