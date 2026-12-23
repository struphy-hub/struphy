"""Integration of a function times the basis functions of V0."""

from numpy import empty
from pyccel.decorators import pure, stack_array

import struphy.bsplines.bsplines_kernels as bsplines_kernels
import struphy.pic.accumulation.filler_kernels as filler_kernels


@pure
@stack_array("bn1", "bn2", "bn3")
def l2_projection_V0(
    pn: "int[:]",
    tn1: "float[:]",
    tn2: "float[:]",
    tn3: "float[:]",
    starts0: "int[:]",
    vec: "float[:,:,:]",
    quad_locs_1: "float[:]",
    quad_locs_2: "float[:]",
    quad_locs_3: "float[:]",
    scaled_wts_1: "float[:]",
    scaled_wts_2: "float[:]",
    scaled_wts_3: "float[:]",
    fun_vals: "float[:,:,:]",
):
    """Kernel for integration of a function times basis functions in V0.

    Do integration using quadrature points and weights from Gauss-Legendre quadrature.

    Parameters
    ----------
    pn : array[int]
        Spline degrees in each direction.

    tn1, tn2, tn3 : array[float]
        Spline knot vectors in each direction.

    starts0 : array[int]
        Start indices of the current process in space V0.

    vec : array[float]
        Vector in which the basis functions times the function values is to be written.

    quad_locs_1, _2, _3 : array[float]
        quadrature points in each direction.

    scaled_wts_1, _2, _3 : array[float]
        Quadrature weights scaled by the cell size in each direction.

    fun_vals : array[float]
        Function values, each axis is a direction in space.
    """

    nr_points_1 = len(quad_locs_1)
    nr_points_2 = len(quad_locs_2)
    nr_points_3 = len(quad_locs_3)

    # degrees of the basis functions : B-splines (pn) and D-splines (pd)
    pn1 = pn[0]
    pn2 = pn[1]
    pn3 = pn[2]

    # non-vanishing B-splines at particle position
    bn1 = empty(pn[0] + 1, dtype=float)
    bn2 = empty(pn[1] + 1, dtype=float)
    bn3 = empty(pn[2] + 1, dtype=float)

    for i in range(nr_points_1):
        eta1 = quad_locs_1[i]
        span1 = bsplines_kernels.find_span(tn1, pn1, eta1)
        bsplines_kernels.b_splines_slim(tn1, pn1, eta1, span1, bn1)

        for j in range(nr_points_2):
            eta2 = quad_locs_2[j]
            span2 = bsplines_kernels.find_span(tn2, pn2, eta2)
            bsplines_kernels.b_splines_slim(tn2, pn2, eta2, span2, bn2)

            for k in range(nr_points_3):
                eta3 = quad_locs_3[k]
                span3 = bsplines_kernels.find_span(tn3, pn3, eta3)
                bsplines_kernels.b_splines_slim(tn3, pn3, eta3, span3, bn3)

                fill = fun_vals[i, j, k] * scaled_wts_1[i] * scaled_wts_2[j] * scaled_wts_3[k]

                filler_kernels.fill_vec(pn1, pn2, pn3, bn1, bn2, bn3, span1, span2, span3, starts0, vec, fill)
