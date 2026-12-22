// CUDA version of are_quadrature_points_zero (are_quadrature_points_zero_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Mark the intervals on which a spline is zero at all quadrature points, as in
 * are_quadrature_points_zero_kernels.are_quadrature_points_zero.
 *
 * One thread per interval, i.e. per entry of aux, the first array argument (the default launch size).
 *
 * @param aux One entry per interval, passed as ones; set to 0 if the spline is zero at all p quadrature points.
 * @param p Degree of the B-splines, the number of quadrature points per interval.
 * @param basis Values of the spline at the quadrature points, p consecutive points per interval.
 */
extern "C" __global__ void are_quadrature_points_zero(Array1D<long long> aux, int p, Array1D<double> basis)
{
    CUNUMPY_THREAD_1D(i, aux.size());

    const long long in_start = i * p;
    bool all_zero = true;
    for (int ii = 0; ii < p; ++ii) {
        if (basis(in_start + ii) != 0.0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) aux(i) = 0;
}
