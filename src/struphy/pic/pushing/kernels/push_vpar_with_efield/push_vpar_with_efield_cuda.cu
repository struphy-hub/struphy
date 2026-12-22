#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Update of the parallel velocities of guiding centers in an electric field, as in
 * push_vpar_with_efield_kernels.push_vpar_with_efield.
 *
 * v_p += dt const_factor (B*^2 . E^1) / B*_parallel^3 at eta_p, with B*^2 = B^2 + epsilon v_p curl(b_0)^2 and
 * B*_parallel^3 = sqrt(g) (B . b_0 + epsilon v_p curl(b_0) . b_0); one thread per marker.
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker), validity mask and column indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param epsilon Inverse normalized cyclotron frequency.
 * @param e1_1 Coefficients of the first component of the electric field as a 1-form.
 * @param e1_2 Coefficients of the second component of the electric field as a 1-form.
 * @param e1_3 Coefficients of the third component of the electric field as a 1-form.
 * @param b2_1 Coefficients of the first component of the magnetic field as a 2-form.
 * @param b2_2 Coefficients of the second component of the magnetic field as a 2-form.
 * @param b2_3 Coefficients of the third component of the magnetic field as a 2-form.
 * @param curl_unit_b2_1 Coefficients of the first component of curl b_0 as a 2-form.
 * @param curl_unit_b2_2 Coefficients of the second component of curl b_0 as a 2-form.
 * @param curl_unit_b2_3 Coefficients of the third component of curl b_0 as a 2-form.
 * @param B_dot_b_coeffs Coefficients of B . b_0 as a 0-form.
 * @param curl_unit_b_dot_b0 Coefficients of (curl b_0) . b_0 as a 0-form.
 * @param const_factor Constant factor of the electric field.
 *
 * Markers that are not valid (holes and ghosts) are skipped.
 */
extern "C" __global__ void push_vpar_with_efield(double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain,
                                                 DerhamArgs args_derham, double epsilon, Array3D<double> e1_1,
                                                 Array3D<double> e1_2, Array3D<double> e1_3, Array3D<double> b2_1,
                                                 Array3D<double> b2_2, Array3D<double> b2_3,
                                                 Array3D<double> curl_unit_b2_1, Array3D<double> curl_unit_b2_2,
                                                 Array3D<double> curl_unit_b2_3, Array3D<double> B_dot_b_coeffs,
                                                 Array3D<double> curl_unit_b_dot_b0, double const_factor) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    double dfm[9], b2[3], b_star[3], e_form[3];

    // only do something if particle is valid (i.e. not a hole or ghost)
    if (!args_markers.valid_mks[ip]) return;

    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);
    double v = args_markers.markers(3, ip);

    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);
    double det_df = linalg_kernels::det(dfm);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // B* (2-form) and B*_parallel (3-form)
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, b2_1, b2_2, b2_3, b2);
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_unit_b2_1,
                                                 curl_unit_b2_2, curl_unit_b2_3, b_star);
    for (int j = 0; j < 3; ++j) {
        b_star[j] *= epsilon * v;
        b_star[j] += b2[j];
    }

    double b_star_parallel =
        evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_unit_b_dot_b0);
    b_star_parallel *= epsilon * v;
    b_star_parallel +=
        evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, B_dot_b_coeffs);
    b_star_parallel *= det_df;

    // electric field (1-form)
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, e1_1, e1_2, e1_3, e_form);

    args_markers.markers(3, ip) += dt * const_factor * linalg_kernels::scalar_dot(b_star, e_form) / b_star_parallel;
}
