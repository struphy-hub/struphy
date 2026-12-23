"""Vector evaluation of a uni-variate spline."""

from typing import Final

from pyccel.decorators import pure

from struphy.bsplines.evaluation_kernels_1d import evaluate


@pure
def evaluate_vector(
    t1: "Final[float[:]]",
    p1: int,
    ind1: "Final[int[:,:]]",
    coeff: "Final[float[:]]",
    eta1: "float[:]",
    spline_values: "float[:]",
    kind: int,
):
    """
    Vector evaluation of a uni-variate spline.

    Parameters
    ----------
        t1 : array[float]
            Knot vector of univariate spline.

        p1 : int
            Degree of univariate spline.

        ind1 : array[int]
            Global indices of non-vanishing splines in each element. Can be accessed via (element, local index).

        coeff : array[float]
            The spline coefficients c_i.

        eta1 : array[float]
            Points of evaluation in a 1d array.

        spline_values : array[float]
            Splines evaluated at points S_ij = S(eta1_i, eta2_j).

        kind : int
            Kind of spline to evaluate.
                * 0 : N
                * 1 : D
                * 2 : dN/deta
                * 3 : ddN/deta^2
    """

    for i1 in range(len(eta1)):
        if kind == 0:
            spline_values[i1] = evaluate(1, t1, p1, ind1, coeff, eta1[i1])
        elif kind == 1:
            spline_values[i1] = evaluate(2, t1, p1, ind1, coeff, eta1[i1])
        elif kind == 2:
            spline_values[i1] = evaluate(3, t1, p1, ind1, coeff, eta1[i1])
        elif kind == 3:
            spline_values[i1] = evaluate(4, t1, p1, ind1, coeff, eta1[i1])
