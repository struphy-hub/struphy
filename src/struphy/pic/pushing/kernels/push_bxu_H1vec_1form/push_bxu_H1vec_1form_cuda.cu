#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Velocity update of CurrentCoupling6DCurrent1form with U in (H^1)^3, the magnetic field as a 1-form, as in
 * push_bxu_H1vec_1form_kernels.push_bxu_H1vec_1form.
 *
 * v_p += dt DF (B^1 x G U) / sqrt(g) at eta_p, with G = DF^T DF; one thread per marker.
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param b1_1 Coefficients of the first component of the magnetic field as a 1-form.
 * @param b1_2 Coefficients of the second component of the magnetic field as a 1-form.
 * @param b1_3 Coefficients of the third component of the magnetic field as a 1-form.
 * @param uv_1 Coefficients of the first component of U as a vector field.
 * @param uv_2 Coefficients of the second component of U as a vector field.
 * @param uv_3 Coefficients of the third component of U as a vector field.
 * @param boundary_cut Markers with eta1 < boundary_cut or eta1 > 1 - boundary_cut are not pushed.
 *
 * Holes (markers[0, ip] == -1) are skipped, as in pyccel.
 */
extern "C" __global__ void push_bxu_H1vec_1form(double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain,
                                                DerhamArgs args_derham, Array3D<double> b1_1, Array3D<double> b1_2,
                                                Array3D<double> b1_3, Array3D<double> uv_1, Array3D<double> uv_2,
                                                Array3D<double> uv_3, double boundary_cut) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate metric coeffs
    double dfm[9], dft[9], gm[9];

    // allocate for field evaluations (form components)
    double b_form[3], u_form[3], u_1form[3];

    // b1 x G uv and Cartesian components of the electric field
    double e_form[3], e_cart[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    // boundary cut
    if (args_markers.markers(0, ip) < boundary_cut || args_markers.markers(0, ip) > 1.0 - boundary_cut) return;

    // marker data
    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    // metric coeffs
    double det_df = linalg_kernels::det(dfm);
    linalg_kernels::transpose(dfm, dft);
    linalg_kernels::matrix_matrix(dft, dfm, gm);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // magnetic field: 1-form components
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, b1_1, b1_2, b1_3, b_form);

    // velocity field: vector field components
    evaluation_kernels_3d::eval_vectorfield_spline_mpi(span1, span2, span3, args_derham, scratch, uv_1, uv_2, uv_3,
                                                       u_form);

    // G uv (1-form components of the velocity field)
    linalg_kernels::matrix_vector(gm, u_form, u_1form);

    // electric field E = B x U = DF (b1 x G uv) / det_df
    linalg_kernels::cross(b_form, u_1form, e_form);
    linalg_kernels::matrix_vector(dfm, e_form, e_cart);

    // update velocities
    for (int j = 0; j < 3; ++j) args_markers.markers(3 + j, ip) += dt * e_cart[j] / det_df;
}
