#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Shift of the parallel velocity by a potential, as in push_gc_pullback_kernels.push_gc_pullback.
 *
 * v_parallel,p -= (c(eta_p) + dt b_0^2 . g^1(eta_p) / det DF(eta_p)) / epsilon; one thread per marker.
 *
 * @param dt Time step.
 * @param stage Unused (part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param epsilon Scaling parameter epsilon.
 * @param c Coefficients of the 0-form c.
 * @param grad_1, grad_2, grad_3 Coefficients of the 1-form g; not evaluated for dt = 0.
 * @param unit_b2_1, unit_b2_2, unit_b2_3 Coefficients of b_0 as a 2-form; not evaluated for dt = 0.
 *
 * Holes (first_pusher_idx == -1) are skipped. The position of the marker is not changed.
 */
extern "C" __global__ void push_gc_pullback(double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain,
                                            DerhamArgs args_derham, double epsilon, Array3D<double> c,
                                            Array3D<double> grad_1, Array3D<double> grad_2, Array3D<double> grad_3,
                                            Array3D<double> unit_b2_1, Array3D<double> unit_b2_2,
                                            Array3D<double> unit_b2_3) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // containers for metric and fields
    double dfm[9], grad[3], unit_b2[3];

    Array2D<double>& markers = args_markers.markers;

    // check if marker is a hole
    if (markers(args_markers.first_pusher_idx, ip) == -1.0) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    double shift = evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, c);

    if (dt != 0.0) {
        evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);
        double det_df = linalg_kernels::det(dfm);
        evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_1, grad_2, grad_3,
                                                     grad);
        evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, unit_b2_1, unit_b2_2,
                                                     unit_b2_3, unit_b2);
        shift += dt * linalg_kernels::scalar_dot(unit_b2, grad) / det_df;
    }

    markers(3, ip) -= shift / epsilon;
}
