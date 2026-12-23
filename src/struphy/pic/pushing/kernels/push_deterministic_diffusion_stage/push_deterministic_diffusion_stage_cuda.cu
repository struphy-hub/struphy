#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/pushing/pusher_utilities_kernels.cuh"

using namespace struphy_cuda;

/**
 * One stage of an explicit Runge-Kutta solve of the deterministic diffusion, as in
 * push_deterministic_diffusion_stage_kernels.push_deterministic_diffusion_stage.
 *
 * Solves d eta_p / dt = -D G^{-1}(eta_p) (grad u / u)(eta_p) with a constant density u, one thread per marker.
 *
 * @param dt Time step.
 * @param stage Index of the current stage, 0 <= stage < n_stages.
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param pi_u Coefficients of the density u as a 0-form.
 * @param pi_grad_u1 Coefficients of the first component of grad u as a 1-form.
 * @param pi_grad_u2 Coefficients of the second component of grad u as a 1-form.
 * @param pi_grad_u3 Coefficients of the third component of grad u as a 1-form.
 * @param diffusion_coeff Diffusion coefficient D.
 * @param a Butcher coefficients a_stage (n_stages entries).
 * @param b Butcher weights b; n_stages is its length.
 * @param c Butcher nodes c (unused, as in the pyccel kernel).
 *
 * Holes and markers reflected in an earlier stage (first_pusher_idx == -1) and boundary particles (last column
 * == -2) are skipped, as in pyccel. The kinetic boundary conditions are applied after the update.
 */
extern "C" __global__ void push_deterministic_diffusion_stage(double dt, int stage, MarkerArgs args_markers,
                                                              DomainArgs args_domain, DerhamArgs args_derham,
                                                              Array3D<double> pi_u, Array3D<double> pi_grad_u1,
                                                              Array3D<double> pi_grad_u2, Array3D<double> pi_grad_u3,
                                                              double diffusion_coeff, Array1D<double> a,
                                                              Array1D<double> b, Array1D<double> c) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate arrays
    double tmp1[9], tmp2[9], tmp3[9], ginv[9];

    // intermediate k-vector
    double k[3], tmp[3];

    // get marker arguments
    int first_pusher_idx = args_markers.first_pusher_idx;
    int first_free_idx = args_markers.first_free_idx;

    // get number of stages
    int n_stages = b.shape[0];

    double last = stage == n_stages - 1 ? 1.0 : 0.0;

    double pi_du_value[3];

    // skip holes, markers reflected in an earlier stage (their start position is overwritten) and boundary particles
    if (args_markers.markers(first_pusher_idx, ip) == -1.0 ||
        args_markers.markers(args_markers.markers.shape[0] - 1, ip) == -2.0)
        return;

    double e1 = args_markers.markers(0, ip);
    double e2 = args_markers.markers(1, ip);
    double e3 = args_markers.markers(2, ip);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(e1, e2, e3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // density function: 0-form components
    double pi_u_value =
        evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, pi_u);

    // gradient of the density function: 1-form components
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, pi_grad_u1, pi_grad_u2,
                                                 pi_grad_u3, pi_du_value);

    // evaluate inverse metric tensor, result in ginv
    evaluation_kernels::g_inv(e1, e2, e3, args_domain, tmp1, tmp2, tmp3, false, ginv);

    // updating k
    for (int j = 0; j < 3; ++j) tmp[j] = -diffusion_coeff * pi_du_value[j] / pi_u_value;
    linalg_kernels::matrix_vector(ginv, tmp, k);

    for (int j = 0; j < 3; ++j) {
        // accumulation for last stage
        args_markers.markers(first_free_idx + j, ip) += dt * b(stage) * k[j];
        // update positions for intermediate stages or last stage
        args_markers.markers(j, ip) = args_markers.markers(first_pusher_idx + j, ip) + dt * a(stage) * k[j] +
                                      last * args_markers.markers(first_free_idx + j, ip);
    }

    // apply kinetic boundary conditions
    pusher_utilities_kernels::apply_kinetic_bc_marker(ip, args_markers, args_domain, false);
}
