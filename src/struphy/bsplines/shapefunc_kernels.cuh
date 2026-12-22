#pragma once
// Device versions of the shape functions in bsplines/shapefunc_kernels.py. That module repeats four functions of
// bsplines/bsplines_kernels.py with the same bodies, so each function here calls its counterpart in bsplines_kernels.
#include "struphy/bsplines/bsplines_kernels.cuh"
namespace struphy_cuda::shapefunc_kernels {
/**
 * Evaluate a hat function (B-spline) on a uniform mesh, as in shapefunc_kernels.piecewise.
 *
 * @param p Degree of the hat function (0, 1 or 2).
 * @param delta Cell size of the uniform mesh.
 * @param eta Distance of the evaluation point from the centre of the support.
 * @return The value of the hat function; -1 for p > 2.
 */
__device__ inline double piecewise(int p, double delta, double eta) {
    return bsplines_kernels::piecewise(p, delta, eta);
}

/**
 * Evaluate the derivative of a hat function (B-spline) on a uniform mesh, as in shapefunc_kernels.piecewise_der.
 *
 * @param p Degree of the hat function (0, 1 or 2).
 * @param delta Cell size of the uniform mesh.
 * @param eta Distance of the evaluation point from the centre of the support.
 * @return The value of the derivative of the hat function; -1 for p > 2.
 */
__device__ inline double piecewise_der(int p, double delta, double eta) {
    return bsplines_kernels::piecewise_der(p, delta, eta);
}

/**
 * Evaluate a hat function (B-spline) by its convolution definition, as in shapefunc_kernels.convolution.
 *
 * @param p Degree of the hat function, at most bsplines_kernels::MAX_SPLINE_DEGREE.
 * @param grids The p + 2 (uniform) grid points that define the B-spline.
 * @param eta Evaluation point.
 * @return The value of the hat function at eta, zero outside [grids[0], grids[p + 1]).
 */
__device__ inline double convolution(int p, const double* grids, double eta) {
    return bsplines_kernels::convolution(p, grids, eta);
}

/**
 * Evaluate the derivative of a hat function (B-spline) by its convolution definition, as in
 * shapefunc_kernels.convolution_der.
 *
 * @param p Degree of the hat function, at least 1 and at most bsplines_kernels::MAX_SPLINE_DEGREE.
 * @param grids The p + 2 (uniform) grid points that define the B-spline.
 * @param eta Evaluation point.
 * @return The value of the derivative at eta, zero outside [grids[0], grids[p + 1]).
 */
__device__ inline double convolution_der(int p, const double* grids, double eta) {
    return bsplines_kernels::convolution_der(p, grids, eta);
}
}  // namespace struphy_cuda::shapefunc_kernels
