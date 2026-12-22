#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Guiding-center phase space coordinates of each marker, as in
 * eval_guiding_center_from_6d_kernels.eval_guiding_center_from_6d; one thread per marker.
 *
 * With b = DF B^2 / (sqrt(g) |B|), v_parallel = v . b and v_perp = b x (v x b) at eta_p, the guiding center is
 * X = x - epsilon (b x v_perp) / |B| and the magnetic moment mu = |v_perp|^2 / (2 |B|).
 *
 * @param markers Marker buffer (n_cols x n_markers, one column per marker); one thread per column.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param first_diagnostics_idx First diagnostics column d: columns d to d + 2 hold the Cartesian position x on entry
 * and X on exit; mu goes to column d + 4 and v_parallel to column d + 6.
 * @param epsilon Inverse normalized cyclotron frequency.
 * @param b21 Coefficients of the first component of the magnetic field as a 2-form.
 * @param b22 Coefficients of the second component of the magnetic field as a 2-form.
 * @param b23 Coefficients of the third component of the magnetic field as a 2-form.
 * @param absB Coefficients of |B| as a 0-form (with ghost regions).
 *
 * Holes (markers[0, ip] == -1) are skipped.
 */
extern "C" __global__ void eval_guiding_center_from_6d(Array2D<double> markers, DerhamArgs args_derham,
                                                       DomainArgs args_domain, int first_diagnostics_idx,
                                                       double epsilon, Array3D<double> b21, Array3D<double> b22,
                                                       Array3D<double> b23, Array3D<double> absB) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    long long ip = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= markers.shape[1]) return;

    double v[3], dfm[9], b2[3], norm_b_cart[3], temp[3], v_perp[3], Larmor_r[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (markers(0, ip) == -1.0) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);
    double x = markers(first_diagnostics_idx, ip);
    double y = markers(first_diagnostics_idx + 1, ip);
    double z = markers(first_diagnostics_idx + 2, ip);
    for (int j = 0; j < 3; ++j) v[j] = markers(3 + j, ip);

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    // metric coeffs
    double det_df = linalg_kernels::det(dfm);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // magnetic field; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, b21, b22, b23, b2);

    // magnitude of the magnetic field; 0form
    double abs_B = evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, absB);

    // calculate normalized magnetic field; cartesian
    for (int j = 0; j < 3; ++j) b2[j] /= abs_B;
    linalg_kernels::matrix_vector(dfm, b2, norm_b_cart);
    for (int j = 0; j < 3; ++j) norm_b_cart[j] /= det_df;

    // calculate parallel velocity
    double v_parallel = linalg_kernels::scalar_dot(norm_b_cart, v);

    // extract perpendicular velocity
    linalg_kernels::cross(v, norm_b_cart, temp);
    linalg_kernels::cross(norm_b_cart, temp, v_perp);

    double v_perp_square = v_perp[0] * v_perp[0] + v_perp[1] * v_perp[1] + v_perp[2] * v_perp[2];

    // parallel velocity
    markers(first_diagnostics_idx + 6, ip) = v_parallel;

    // magnetic moment
    markers(first_diagnostics_idx + 4, ip) = 0.5 * v_perp_square / abs_B;

    // calculate Larmor radius vector
    linalg_kernels::cross(norm_b_cart, v_perp, Larmor_r);
    for (int j = 0; j < 3; ++j) {
        Larmor_r[j] /= abs_B;
        Larmor_r[j] *= epsilon;
    }

    // calculate cartesian guiding center positions
    markers(first_diagnostics_idx, ip) = x - Larmor_r[0];
    markers(first_diagnostics_idx + 1, ip) = y - Larmor_r[1];
    markers(first_diagnostics_idx + 2, ip) = z - Larmor_r[2];
}
