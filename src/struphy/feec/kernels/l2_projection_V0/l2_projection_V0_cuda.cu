#include "cunumpy/index.cuh"
#include "struphy/bsplines/bsplines_kernels.cuh"
#include "struphy/pic/accumulation/filler_kernels.cuh"

using namespace struphy_cuda;

/**
 * Integrate a function times the basis functions of V0, as in l2_projection_V0_kernels.l2_projection_V0.
 *
 * One thread per quadrature point (i, j, k), nr_points_1 * nr_points_2 * nr_points_3 threads (see __init__.py), k
 * varying fastest. Each thread evaluates the B-splines at its point and adds the weighted function value times every
 * non-vanishing basis function to vec, atomically: neighbouring points contribute to the same entries, so only the
 * summation order differs from pyccel (round-off).
 *
 * @param pn Spline degrees in each direction (three entries, each at most 8).
 * @param tn1, tn2, tn3 Spline knot vectors in each direction (contiguous).
 * @param starts0 Start indices of the current process in space V0 (three entries).
 * @param vec Vector (with ghost regions) to which the integrals are added.
 * @param quad_locs_1, quad_locs_2, quad_locs_3 Quadrature points in each direction.
 * @param scaled_wts_1, scaled_wts_2, scaled_wts_3 Quadrature weights, scaled by the cell size, in each direction.
 * @param fun_vals Function values at the quadrature points, shape (nr_points_1, nr_points_2, nr_points_3).
 */
extern "C" __global__ void l2_projection_V0(const long long* pn, Array1D<double> tn1, Array1D<double> tn2,
                                            Array1D<double> tn3, const long long* starts0, Array3D<double> vec,
                                            Array1D<double> quad_locs_1, Array1D<double> quad_locs_2,
                                            Array1D<double> quad_locs_3, Array1D<double> scaled_wts_1,
                                            Array1D<double> scaled_wts_2, Array1D<double> scaled_wts_3,
                                            Array3D<double> fun_vals) {
    const long long nr_points_1 = quad_locs_1.size();
    const long long nr_points_2 = quad_locs_2.size();
    const long long nr_points_3 = quad_locs_3.size();

    CUNUMPY_THREAD_1D(thread, nr_points_1 * nr_points_2 * nr_points_3);

    // CUDA-only: split the thread index into the pyccel loop variables, k fastest
    const long long k = thread % nr_points_3;
    const long long j = (thread / nr_points_3) % nr_points_2;
    const long long i = thread / (nr_points_2 * nr_points_3);

    // degrees of the basis functions : B-splines (pn)
    const int pn1 = pn[0];
    const int pn2 = pn[1];
    const int pn3 = pn[2];

    // non-vanishing B-splines at the quadrature point
    double bn1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], bn2[bsplines_kernels::MAX_SPLINE_DEGREE + 1],
        bn3[bsplines_kernels::MAX_SPLINE_DEGREE + 1];

    const double eta1 = quad_locs_1(i);
    const int span1 = bsplines_kernels::find_span(tn1.data, tn1.shape[0], pn1, eta1);
    bsplines_kernels::b_splines_slim(tn1.data, pn1, eta1, span1, bn1);

    const double eta2 = quad_locs_2(j);
    const int span2 = bsplines_kernels::find_span(tn2.data, tn2.shape[0], pn2, eta2);
    bsplines_kernels::b_splines_slim(tn2.data, pn2, eta2, span2, bn2);

    const double eta3 = quad_locs_3(k);
    const int span3 = bsplines_kernels::find_span(tn3.data, tn3.shape[0], pn3, eta3);
    bsplines_kernels::b_splines_slim(tn3.data, pn3, eta3, span3, bn3);

    const double fill = fun_vals(i, j, k) * scaled_wts_1(i) * scaled_wts_2(j) * scaled_wts_3(k);

    filler_kernels::fill_vec(pn1, pn2, pn3, bn1, bn2, bn3, span1, span2, span3, starts0, vec, fill);
}
