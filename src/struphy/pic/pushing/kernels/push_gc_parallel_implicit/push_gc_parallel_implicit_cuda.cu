#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/pushing/pusher_utilities_kernels.cuh"

using namespace struphy_cuda;

/**
 * Marker part of the implicit parallel guiding-center step, as in
 * push_gc_parallel_implicit_kernels.push_gc_parallel_implicit; one thread per marker.
 *
 * Stage 0 predicts the position eta^n + dt v^n c(eta^n) with c = B* / (sqrt(g) B*_parallel). Stage 1 reads c and the
 * mid-point stored by dk_parallel_implicit (mode 0), computes the mid-point velocity
 * v_bar = v^n - (dt/2 c . grad x_phi + x_b) / epsilon - dt/2 mu c . grad |B_0| and sets
 * v^(n+1) = 2 v_bar - v^n and eta^(n+1) = eta^n + dt v_bar c.
 *
 * @param dt Time step.
 * @param stage 0 for the predictor, 1 for the update.
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param epsilon Scaling parameter epsilon.
 * @param column First of the six marker rows with c and the mid-point.
 * @param b2_1, b2_2, b2_3 Coefficients of the magnetic field as a 2-form.
 * @param curl_unit_b2_1, curl_unit_b2_2, curl_unit_b2_3 Coefficients of curl b_0 as a 2-form.
 * @param abs_b0 Coefficients of the 0-form |B_0|.
 * @param curl_unit_b_dot_b0 Coefficients of the 0-form (curl b_0) . b_0.
 * @param grad_b_1, grad_b_2, grad_b_3 Coefficients of grad |B_0| as a 1-form.
 * @param x_phi Coefficients of the mid-point potential (0-form).
 * @param x_b Coefficients of half the increment of the parallel vector potential (0-form).
 *
 * Holes (first_pusher_idx == -1) are skipped. The kinetic boundary conditions are applied after each stage.
 */
extern "C" __global__ void push_gc_parallel_implicit(
    double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain, DerhamArgs args_derham, double epsilon,
    int column, Array3D<double> b2_1, Array3D<double> b2_2, Array3D<double> b2_3, Array3D<double> curl_unit_b2_1,
    Array3D<double> curl_unit_b2_2, Array3D<double> curl_unit_b2_3, Array3D<double> abs_b0,
    Array3D<double> curl_unit_b_dot_b0, Array3D<double> grad_b_1, Array3D<double> grad_b_2, Array3D<double> grad_b_3,
    Array3D<double> x_phi, Array3D<double> x_b) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // containers for metric and fields
    double dfm[9], b2[3], b_star[3], grad_b[3];

    Array2D<double>& markers = args_markers.markers;
    int mu_idx = args_markers.mu_idx;
    int first_pusher_idx = args_markers.first_pusher_idx;

    // spline degrees; N-splines and their derivatives
    int pn1 = args_derham.pn[0];
    int pn2 = args_derham.pn[1];
    int pn3 = args_derham.pn[2];
    double n1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], n2[bsplines_kernels::MAX_SPLINE_DEGREE + 1],
        n3[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    double d1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], d2[bsplines_kernels::MAX_SPLINE_DEGREE + 1],
        d3[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    const long long* starts = args_derham.starts;

    // check if marker is a hole
    if (markers(first_pusher_idx, ip) == -1.0) return;

    // CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;

    double v0 = markers(first_pusher_idx + 3, ip);

    if (stage == 0) {
        double eta1 = markers(0, ip);
        double eta2 = markers(1, ip);
        double eta3 = markers(2, ip);
        evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
        int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;
        evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);
        double det_df = linalg_kernels::det(dfm);
        evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, b2_1, b2_2, b2_3, b2);
        evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_unit_b2_1,
                                                     curl_unit_b2_2, curl_unit_b2_3, b_star);
        for (int j = 0; j < 3; ++j) {
            b_star[j] *= epsilon * v0;
            b_star[j] += b2[j];
        }
        double b_star_parallel =
            evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_unit_b_dot_b0);
        b_star_parallel *= epsilon * v0;
        b_star_parallel +=
            evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, abs_b0);
        b_star_parallel *= det_df;
        markers(0, ip) = eta1 + dt * v0 * b_star[0] / b_star_parallel;
        markers(1, ip) = eta2 + dt * v0 * b_star[1] / b_star_parallel;
        markers(2, ip) = eta3 + dt * v0 * b_star[2] / b_star_parallel;
    } else {
        double c1 = markers(column, ip);
        double c2 = markers(column + 1, ip);
        double c3 = markers(column + 2, ip);
        double eta1 = markers(column + 3, ip);
        double eta2 = markers(column + 4, ip);
        double eta3 = markers(column + 5, ip);
        evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
        int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;
        evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_b_1, grad_b_2,
                                                     grad_b_3, grad_b);
        double mirror = markers(mu_idx, ip) * (c1 * grad_b[0] + c2 * grad_b[1] + c3 * grad_b[2]);

        bsplines_kernels::b_der_splines_slim(args_derham.tn1, pn1, eta1, span1, n1, d1);
        bsplines_kernels::b_der_splines_slim(args_derham.tn2, pn2, eta2, span2, n2, d2);
        bsplines_kernels::b_der_splines_slim(args_derham.tn3, pn3, eta3, span3, n3, d3);
        double s = 0.0;
        for (int il1 = 0; il1 <= pn1; ++il1) {
            long long i1 = span1 + il1 - starts[0];
            for (int il2 = 0; il2 <= pn2; ++il2) {
                long long i2 = span2 + il2 - starts[1];
                for (int il3 = 0; il3 <= pn3; ++il3) {
                    long long i3 = span3 + il3 - starts[2];
                    double lam = n1[il1] * n2[il2] * n3[il3];
                    double g = c1 * d1[il1] * n2[il2] * n3[il3] + c2 * n1[il1] * d2[il2] * n3[il3] +
                               c3 * n1[il1] * n2[il2] * d3[il3];
                    s += 0.5 * dt * g * x_phi(i1, i2, i3) + lam * x_b(i1, i2, i3);
                }
            }
        }

        double v_bar = v0 - s / epsilon - 0.5 * dt * mirror;
        markers(3, ip) = 2.0 * v_bar - v0;
        markers(0, ip) = markers(first_pusher_idx, ip) + dt * v_bar * c1;
        markers(1, ip) = markers(first_pusher_idx + 1, ip) + dt * v_bar * c2;
        markers(2, ip) = markers(first_pusher_idx + 2, ip) + dt * v_bar * c3;
    }

    // apply kinetic boundary conditions
    pusher_utilities_kernels::apply_kinetic_bc_marker(ip, args_markers, args_domain, false);
}
