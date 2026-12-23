#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Velocity update in an electric field and by the magnetic-moment force, as in
 * push_v_with_efield_mu_kernels.push_v_with_efield_mu.
 *
 * v_p += dt DF^{-T}(eta_p) (const_factor e(eta_p) - mu_p g(eta_p)), with the 1-form spline fields e (electric field)
 * and g = grad |B_0|; one thread per marker.
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker), validity mask and column
 * indices (mu_idx holds mu_p).
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param e1_1 Coefficients of the first component of the electric field as a 1-form.
 * @param e1_2 Coefficients of the second component of the electric field as a 1-form.
 * @param e1_3 Coefficients of the third component of the electric field as a 1-form.
 * @param gradb1_1 Coefficients of the first component of grad |B_0| as a 1-form.
 * @param gradb1_2 Coefficients of the second component of grad |B_0| as a 1-form.
 * @param gradb1_3 Coefficients of the third component of grad |B_0| as a 1-form.
 * @param const_factor Constant factor of the electric field, usually related to the charge-to-mass ratio.
 *
 * Markers that are not valid (holes and ghosts) are skipped.
 */
extern "C" __global__ void push_v_with_efield_mu(double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain,
                                                 DerhamArgs args_derham, Array3D<double> e1_1, Array3D<double> e1_2,
                                                 Array3D<double> e1_3, Array3D<double> gradb1_1,
                                                 Array3D<double> gradb1_2, Array3D<double> gradb1_3,
                                                 double const_factor) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate metric coeffs
    double dfm[9], dfinv[9], dfinvt[9];

    // allocate for field evaluations (1-form and Cartesian components)
    double e_form[3], e_cart[3], gradb_form[3], gradb_cart[3];

    int mu_idx = args_markers.mu_idx;

    // only do something if particle is valid (i.e. not a hole or ghost)
    if (!args_markers.valid_mks[ip]) return;

    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    // metric coeffs
    linalg_kernels::matrix_inv(dfm, dfinv);
    linalg_kernels::transpose(dfinv, dfinvt);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // electric field and grad |B0|: 1-form components
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, e1_1, e1_2, e1_3, e_form);
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, gradb1_1, gradb1_2,
                                                 gradb1_3, gradb_form);

    // Cartesian components
    linalg_kernels::matrix_vector(dfinvt, e_form, e_cart);
    linalg_kernels::matrix_vector(dfinvt, gradb_form, gradb_cart);

    // update velocities
    for (int j = 0; j < 3; ++j)
        args_markers.markers(3 + j, ip) +=
            dt * (const_factor * e_cart[j] - args_markers.markers(mu_idx, ip) * gradb_cart[j]);
}
