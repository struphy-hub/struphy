#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "cunumpy/atomic.cuh"

using namespace struphy_cuda;

/**
 * Matrix-free marker part of the implicit parallel drift-kinetic step, as in
 * dk_parallel_implicit_kernels.dk_parallel_implicit; one thread per marker.
 *
 * With H_p = (dt/2 g_p, Lambda_p), g_p = c_p . grad Lambda^0 and c_p = B* / (sqrt(g) B*_parallel) at the mid-point:
 * mode 0 stores c_p and the mid-point in six marker rows and accumulates the right-hand side
 * sum_p m / epsilon w_p v_p H_p^T; mode 1 reads them and accumulates sum_p m / epsilon^2 w0_p H_p^T (H_p x).
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param vec_phi Stencil vector data of the first block (V0); written with atomic additions.
 * @param vec_b Stencil vector data of the second block (V0); written with atomic additions.
 * @param mode 0 for the right-hand side, 1 for the matrix-vector product.
 * @param x_phi Coefficients of the first block of x (mode 1).
 * @param x_b Coefficients of the second block of x (mode 1).
 * @param half_dt Half the time step.
 * @param epsilon Scaling parameter epsilon.
 * @param mass Mass of the species.
 * @param column First of the six marker rows with c and the mid-point.
 * @param b2_1, b2_2, b2_3 Coefficients of the magnetic field as a 2-form.
 * @param curl_unit_b2_1, curl_unit_b2_2, curl_unit_b2_3 Coefficients of curl b_0 as a 2-form.
 * @param abs_b0 Coefficients of the 0-form |B_0|.
 * @param curl_unit_b_dot_b0 Coefficients of the 0-form (curl b_0) . b_0.
 *
 * Holes (markers[0, ip] == -1) are skipped. The summation order of the vectors differs from the pyccel loop.
 */
extern "C" __global__ void dk_parallel_implicit(MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain,
                                                Array3D<double> vec_phi, Array3D<double> vec_b, int mode,
                                                Array3D<double> x_phi, Array3D<double> x_b, double half_dt,
                                                double epsilon, double mass, int column, Array3D<double> b2_1,
                                                Array3D<double> b2_2, Array3D<double> b2_3,
                                                Array3D<double> curl_unit_b2_1, Array3D<double> curl_unit_b2_2,
                                                Array3D<double> curl_unit_b2_3, Array3D<double> abs_b0,
                                                Array3D<double> curl_unit_b_dot_b0) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // containers for metric and fields
    double dfm[9], b2[3], b_star[3];

    Array2D<double>& markers = args_markers.markers;
    int weight_idx = args_markers.weight_idx;
    int first_pusher_idx = args_markers.first_pusher_idx;
    int first_shift_idx = args_markers.first_shift_idx;

    // spline degrees; N-splines and their derivatives
    int pn1 = args_derham.pn[0];
    int pn2 = args_derham.pn[1];
    int pn3 = args_derham.pn[2];
    double n1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], n2[bsplines_kernels::MAX_SPLINE_DEGREE + 1],
        n3[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    double d1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], d2[bsplines_kernels::MAX_SPLINE_DEGREE + 1],
        d3[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    const long long* starts = args_derham.starts;

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (markers(0, ip) == -1.0) return;

    double c1, c2, c3, eta1, eta2, eta3;
    int span1, span2, span3;

    if (mode == 0) {
        // mid-point; the shift undoes the periodic wrap of the new position
        eta1 = 0.5 * (markers(first_pusher_idx, ip) + markers(0, ip) + markers(first_shift_idx, ip));
        eta2 = 0.5 * (markers(first_pusher_idx + 1, ip) + markers(1, ip) + markers(first_shift_idx + 1, ip));
        eta3 = 0.5 * (markers(first_pusher_idx + 2, ip) + markers(2, ip) + markers(first_shift_idx + 2, ip));
        eta1 = eta1 - floor(eta1);
        eta2 = eta2 - floor(eta2);
        eta3 = eta3 - floor(eta3);
        double v = markers(first_pusher_idx + 3, ip);

        // CUDA-only scratch holds the spline values pyccel keeps in args_derham
        evaluation_kernels_3d::SplineScratch scratch;
        evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
        span1 = scratch.span1;
        span2 = scratch.span2;
        span3 = scratch.span3;
        evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);
        double det_df = linalg_kernels::det(dfm);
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
            evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, abs_b0);
        b_star_parallel *= det_df;
        c1 = b_star[0] / b_star_parallel;
        c2 = b_star[1] / b_star_parallel;
        c3 = b_star[2] / b_star_parallel;
        markers(column, ip) = c1;
        markers(column + 1, ip) = c2;
        markers(column + 2, ip) = c3;
        markers(column + 3, ip) = eta1;
        markers(column + 4, ip) = eta2;
        markers(column + 5, ip) = eta3;
    } else {
        c1 = markers(column, ip);
        c2 = markers(column + 1, ip);
        c3 = markers(column + 2, ip);
        eta1 = markers(column + 3, ip);
        eta2 = markers(column + 4, ip);
        eta3 = markers(column + 5, ip);
        span1 = bsplines_kernels::find_span(args_derham.tn1, args_derham.nt1, pn1, eta1);
        span2 = bsplines_kernels::find_span(args_derham.tn2, args_derham.nt2, pn2, eta2);
        span3 = bsplines_kernels::find_span(args_derham.tn3, args_derham.nt3, pn3, eta3);
    }

    bsplines_kernels::b_der_splines_slim(args_derham.tn1, pn1, eta1, span1, n1, d1);
    bsplines_kernels::b_der_splines_slim(args_derham.tn2, pn2, eta2, span2, n2, d2);
    bsplines_kernels::b_der_splines_slim(args_derham.tn3, pn3, eta3, span3, n3, d3);

    double filling;
    if (mode == 0) {
        filling = mass / epsilon * markers(weight_idx, ip) * markers(first_pusher_idx + 3, ip);
    } else {
        // H_p x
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
                    s += half_dt * g * x_phi(i1, i2, i3) + lam * x_b(i1, i2, i3);
                }
            }
        }
        filling = mass / (epsilon * epsilon) * markers(args_markers.w0_idx, ip) * s;
    }

    // H_p^T times filling
    for (int il1 = 0; il1 <= pn1; ++il1) {
        long long i1 = span1 + il1 - starts[0];
        for (int il2 = 0; il2 <= pn2; ++il2) {
            long long i2 = span2 + il2 - starts[1];
            for (int il3 = 0; il3 <= pn3; ++il3) {
                long long i3 = span3 + il3 - starts[2];
                double lam = n1[il1] * n2[il2] * n3[il3];
                double g = c1 * d1[il1] * n2[il2] * n3[il3] + c2 * n1[il1] * d2[il2] * n3[il3] +
                           c3 * n1[il1] * n2[il2] * d3[il3];
                cunumpy_atomic_add(&vec_phi(i1, i2, i3), filling * half_dt * g);
                cunumpy_atomic_add(&vec_b(i1, i2, i3), filling * lam);
            }
        }
    }
}
