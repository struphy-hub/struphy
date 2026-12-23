#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/pushing/pusher_utilities_kernels.cuh"

using namespace struphy_cuda;

/**
 * One stage of an explicit Runge-Kutta push of electromagnetic guiding centers in the mixed variables of the
 * pullback scheme, as in push_gc_em_pullback_stage_kernels.push_gc_em_pullback_stage.
 *
 * With u the parallel momentum variable, A^s and A^h the two parts of the parallel vector potential,
 * v = u - A^h / epsilon, B* = B + epsilon u curl b_0 + grad A^s x b_0 and
 * E* = -epsilon mu grad |B_0| - grad phi + u grad A^h:
 * d eta / dt = (v B* + E* x b_0) / (sqrt(g) B*_parallel) and
 * d u / dt = (B* . E* / (sqrt(g) B*_parallel) - d_t A^s) / epsilon; one thread per marker.
 *
 * @param dt Time step.
 * @param stage Index of the current stage, 0 <= stage < n_stages.
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param epsilon Scaling parameter epsilon.
 * @param b2_1, b2_2, b2_3 Coefficients of the magnetic field as a 2-form.
 * @param curl_unit_b2_1, curl_unit_b2_2, curl_unit_b2_3 Coefficients of curl b_0 as a 2-form.
 * @param unit_b1_1, unit_b1_2, unit_b1_3 Coefficients of b_0 as a 1-form.
 * @param grad_b_1, grad_b_2, grad_b_3 Coefficients of grad |B_0| as a 1-form.
 * @param abs_b0 Coefficients of the 0-form |B_0|.
 * @param curl_unit_b_dot_b0 Coefficients of the 0-form (curl b_0) . b_0.
 * @param grad_phi_1, grad_phi_2, grad_phi_3 Coefficients of grad phi as a 1-form.
 * @param grad_a_s_1, grad_a_s_2, grad_a_s_3 Coefficients of grad A^s as a 1-form.
 * @param a_h Coefficients of the 0-form A^h.
 * @param grad_a_h_1, grad_a_h_2, grad_a_h_3 Coefficients of grad A^h as a 1-form.
 * @param dt_a_s Coefficients of the 0-form d_t A^s.
 * @param a Butcher coefficients a_stage (n_stages entries).
 * @param b Butcher weights b; n_stages is its length.
 * @param c Butcher nodes c (unused, as in the pyccel kernel).
 *
 * Holes (first_pusher_idx == -1) are skipped. The kinetic boundary conditions are applied after the update.
 */
extern "C" __global__ void push_gc_em_pullback_stage(
    double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain, DerhamArgs args_derham, double epsilon,
    Array3D<double> b2_1, Array3D<double> b2_2, Array3D<double> b2_3, Array3D<double> curl_unit_b2_1,
    Array3D<double> curl_unit_b2_2, Array3D<double> curl_unit_b2_3, Array3D<double> unit_b1_1,
    Array3D<double> unit_b1_2, Array3D<double> unit_b1_3, Array3D<double> grad_b_1, Array3D<double> grad_b_2,
    Array3D<double> grad_b_3, Array3D<double> abs_b0, Array3D<double> curl_unit_b_dot_b0, Array3D<double> grad_phi_1,
    Array3D<double> grad_phi_2, Array3D<double> grad_phi_3, Array3D<double> grad_a_s_1, Array3D<double> grad_a_s_2,
    Array3D<double> grad_a_s_3, Array3D<double> a_h, Array3D<double> grad_a_h_1, Array3D<double> grad_a_h_2,
    Array3D<double> grad_a_h_3, Array3D<double> dt_a_s, Array1D<double> a, Array1D<double> b, Array1D<double> c) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // containers for metric and fields
    double dfm[9], unit_b1[3], e_star[3], tmp[3], b_star[3], exb[3], k[3];

    Array2D<double>& markers = args_markers.markers;
    int mu_idx = args_markers.mu_idx;
    int first_pusher_idx = args_markers.first_pusher_idx;
    int first_free_idx = args_markers.first_free_idx;

    // get number of stages
    int n_stages = b.shape[0];

    double last = stage == n_stages - 1 ? 1.0 : 0.0;

    // check if marker is a hole
    if (markers(first_pusher_idx, ip) == -1.0) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);
    double u = markers(3, ip);
    double mu = markers(mu_idx, ip);

    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);
    double det_df = linalg_kernels::det(dfm);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, unit_b1_1, unit_b1_2,
                                                 unit_b1_3, unit_b1);

    // E* = -epsilon mu grad |B_0| - grad phi + u grad A^h
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_b_1, grad_b_2,
                                                 grad_b_3, e_star);
    for (int j = 0; j < 3; ++j) e_star[j] *= -epsilon * mu;
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_phi_1, grad_phi_2,
                                                 grad_phi_3, tmp);
    for (int j = 0; j < 3; ++j) e_star[j] -= tmp[j];
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_a_h_1, grad_a_h_2,
                                                 grad_a_h_3, tmp);
    for (int j = 0; j < 3; ++j) e_star[j] += u * tmp[j];

    // B* = B + epsilon u curl b_0 + grad A^s x b_0
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_unit_b2_1,
                                                 curl_unit_b2_2, curl_unit_b2_3, b_star);
    for (int j = 0; j < 3; ++j) b_star[j] *= epsilon * u;
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, b2_1, b2_2, b2_3, tmp);
    for (int j = 0; j < 3; ++j) b_star[j] += tmp[j];
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_a_s_1, grad_a_s_2,
                                                 grad_a_s_3, tmp);
    linalg_kernels::cross(tmp, unit_b1, exb);
    for (int j = 0; j < 3; ++j) b_star[j] += exb[j];

    // B*_parallel times det DF
    double b_star_parallel =
        evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_unit_b_dot_b0);
    b_star_parallel *= epsilon * u;
    b_star_parallel += evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, abs_b0);
    b_star_parallel *= det_df;

    // parallel velocity
    double v =
        u - evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, a_h) / epsilon;

    // position
    linalg_kernels::cross(e_star, unit_b1, exb);
    for (int j = 0; j < 3; ++j) k[j] = (v * b_star[j] + exb[j]) / b_star_parallel;

    // parallel momentum
    double k_u = linalg_kernels::scalar_dot(b_star, e_star) / b_star_parallel;
    k_u -= evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, dt_a_s);
    k_u /= epsilon;

    // accumulation for last stage and update of positions (regular at a pole)
    pusher_utilities_kernels::update_position_stage(ip, k, dt, a(stage), b(stage), last, args_markers);

    markers(first_free_idx + 3, ip) += dt * b(stage) * k_u;
    markers(3, ip) = markers(first_pusher_idx + 3, ip) + dt * a(stage) * k_u + last * markers(first_free_idx + 3, ip);

    // apply kinetic boundary conditions
    pusher_utilities_kernels::apply_kinetic_bc_marker(ip, args_markers, args_domain, false);
}
