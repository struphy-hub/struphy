#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Implicit (Crank-Nicolson) rotation of the velocity, the magnetic field as a 1-form, as in
 * push_vxb_implicit_1form_kernels.push_vxb_implicit_1form.
 *
 * Solves (I - dt/2 B_x) v^{n+1} = (I + dt/2 B_x) v^n, where B_x is the cross-product matrix of DF^{-T} B^1 at the
 * marker position, one thread per marker.
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param b1_1 Coefficients of the first component of the magnetic field as a 1-form.
 * @param b1_2 Coefficients of the second component of the magnetic field as a 1-form.
 * @param b1_3 Coefficients of the third component of the magnetic field as a 1-form.
 *
 * Holes (first_pusher_idx == -1) are skipped (boundary particles are pushed, as in the pyccel kernel).
 */
extern "C" __global__ void push_vxb_implicit_1form(double dt, int stage, MarkerArgs args_markers,
                                                   DomainArgs args_domain, DerhamArgs args_derham, Array3D<double> b1_1,
                                                   Array3D<double> b1_2, Array3D<double> b1_3) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate metric coeffs
    double dfm[9], dfinv[9], dfinvt[9];

    // allocate for field evaluations (1-form and Cartesian components, rotation matrix such that vxB = B_prod.v)
    double b_form[3], b_cart[3];
    double b_prod[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // particle velocity
    double v[3];

    // identity matrix
    double identity[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

    // right-hand side and left-hand side of Crank-Nicolson scheme
    double rhs[9], lhs[9], lhs_inv[9], vec[3], res[3];

    int first_pusher_idx = args_markers.first_pusher_idx;

    // check if marker is a hole
    if (args_markers.markers(first_pusher_idx, ip) == -1.0) return;

    double e1 = args_markers.markers(0, ip);
    double e2 = args_markers.markers(1, ip);
    double e3 = args_markers.markers(2, ip);
    for (int j = 0; j < 3; ++j) v[j] = args_markers.markers(3 + j, ip);

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(e1, e2, e3, args_domain, dfm);

    // inverse transposed Jacobian
    linalg_kernels::matrix_inv(dfm, dfinv);
    linalg_kernels::transpose(dfinv, dfinvt);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(e1, e2, e3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // magnetic field 1-form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, b1_1, b1_2, b1_3, b_form);

    // magnetic field: Cartesian components
    linalg_kernels::matrix_vector(dfinvt, b_form, b_cart);

    // magnetic field: rotation matrix (row-major)
    b_prod[1] = b_cart[2];
    b_prod[2] = -b_cart[1];

    b_prod[3] = -b_cart[2];
    b_prod[5] = b_cart[0];

    b_prod[6] = b_cart[1];
    b_prod[7] = -b_cart[0];

    // solve 3x3 system
    for (int j = 0; j < 9; ++j) {
        rhs[j] = identity[j] + dt / 2 * b_prod[j];
        lhs[j] = identity[j] - dt / 2 * b_prod[j];
    }

    linalg_kernels::matrix_inv(lhs, lhs_inv);

    linalg_kernels::matrix_vector(rhs, v, vec);
    linalg_kernels::matrix_vector(lhs_inv, vec, res);

    for (int j = 0; j < 3; ++j) args_markers.markers(3 + j, ip) = res[j];
}
