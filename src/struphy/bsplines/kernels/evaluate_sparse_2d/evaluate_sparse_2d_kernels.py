"""Evaluation of a 2d tensor-product spline using sparse meshgrids."""

from typing import Final

from pyccel.decorators import pure

from struphy.bsplines.evaluation_kernels_2d import evaluate_2d


@pure
def evaluate_sparse_2d(
    t1: "Final[float[:]]",
    t2: "Final[float[:]]",
    p1: int,
    p2: int,
    ind1: "int[:,:]",
    ind2: "int[:,:]",
    coeff: "Final[float[:,:]]",
    eta1: "Final[float[:,:]]",
    eta2: "Final[float[:,:]]",
    spline_values: "float[:,:]",
    kind: int,
):
    """
    Evaluation of a tensor-product spline using sparse meshgrids.

    Parameters
    ----------
        t1, t2 : array[float]
            Knot vectors of univariate splines.

        p1, p2 : int
            Degrees of univariate splines.

        ind1, ind2 : array[int]
            Global indices of non-vanishing splines in each element. Can be accessed via (element, local index).

        coeff : array[float]
            The spline coefficients c_ij.

        eta1, eta2 : array[float]
            Points of evaluation in 3d arrays such that shape(eta1) = (:,1), shape(eta2) = (1,:).

        spline_values : array[float]
            Splines evaluated at points S_ij = S(eta1_i, eta2_j).

        kind : int
            Kind of spline to evaluate.
                * 0  : NN
                * 11 : DN
                * 12 : ND
                * 2  : DD
                * 31 : dN/deta N
                * 32 : N dN/deta
                * 41 : ddN/deta^2 N
                * 42 : n ddN/deta^3
                * 43 : dN/deta dN/deta
    """

    from numpy import shape

    n1 = shape(eta1)[0]
    n2 = shape(eta2)[1]

    for i1 in range(n1):
        for i2 in range(n2):
            if kind == 0:
                spline_values[i1, i2] = evaluate_2d(1, 1, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
            elif kind == 11:
                spline_values[i1, i2] = evaluate_2d(2, 1, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
            elif kind == 12:
                spline_values[i1, i2] = evaluate_2d(1, 2, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
            elif kind == 2:
                spline_values[i1, i2] = evaluate_2d(2, 2, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
            elif kind == 31:
                spline_values[i1, i2] = evaluate_2d(3, 1, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
            elif kind == 32:
                spline_values[i1, i2] = evaluate_2d(1, 3, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
            elif kind == 41:
                spline_values[i1, i2] = evaluate_2d(4, 1, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
            elif kind == 42:
                spline_values[i1, i2] = evaluate_2d(1, 4, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
            elif kind == 43:
                spline_values[i1, i2] = evaluate_2d(3, 3, t1, t2, p1, p2, ind1, ind2, coeff, eta1[i1, 0], eta2[0, i2])
