"""General evaluation of a tensor-product spline (serial, needs global arrays)."""

from numpy import shape

from struphy.bsplines.evaluation_kernels_3d import evaluate_3d


def evaluate_matrix(
    t1: "float[:]",
    t2: "float[:]",
    t3: "float[:]",
    p1: int,
    p2: int,
    p3: int,
    ind1: "int[:,:]",
    ind2: "int[:,:]",
    ind3: "int[:,:]",
    coeff: "float[:,:,:]",
    eta1: "float[:,:,:]",
    eta2: "float[:,:,:]",
    eta3: "float[:,:,:]",
    spline_values: "float[:,:,:]",
    kind: int,
):
    """
    General evaluation of a tensor-product spline (serial, needs global arrays).

    Parameters
    ----------
        t1, t2, t3 : array[float]
            Knot vectors of univariate splines.

        p1, p2, p3 : int
            Degrees of univariate splines.

        ind1, ind2, ind3 : array[int]
            Global indices of non-vanishing splines in each element. Can be accessed via (element, local index).

        coeff : array[float]
            The spline coefficients c_ijk.

        eta1, eta2, eta3 : array[float]
            Points of evaluation in 3d arrays such that shape(eta1) == shape(eta2) == shape(eta3).

        spline_values : array[float]
            Splines evaluated at points S_ijk = S(eta1_i, eta2_j, eta3_k).

        kind : int
            Kind of spline to evaluate.
                * 0  : NNN
                * 11 : DNN
                * 12 : NDN
                * 13 : NND
                * 21 : NDD
                * 22 : DND
                * 23 : DDN
                * 3  : DDD
                * 41 : dN/deta N N
                * 42 : N dN/deta N
                * 43 : N N dN/deta
    """

    n1 = shape(eta1)[0]
    n2 = shape(eta2)[1]
    n3 = shape(eta3)[2]

    for i1 in range(n1):
        for i2 in range(n2):
            for i3 in range(n3):
                if kind == 0:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        1,
                        1,
                        1,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 11:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        2,
                        1,
                        1,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 12:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        1,
                        2,
                        1,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 13:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        1,
                        1,
                        2,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 21:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        1,
                        2,
                        2,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 22:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        2,
                        1,
                        2,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 23:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        2,
                        2,
                        1,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 3:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        2,
                        2,
                        2,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 41:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        3,
                        1,
                        1,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 42:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        1,
                        3,
                        1,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
                elif kind == 43:
                    spline_values[i1, i2, i3] = evaluate_3d(
                        1,
                        1,
                        3,
                        t1,
                        t2,
                        t3,
                        p1,
                        p2,
                        p3,
                        ind1,
                        ind2,
                        ind3,
                        coeff,
                        eta1[i1, i2, i3],
                        eta2[i1, i2, i3],
                        eta3[i1, i2, i3],
                    )
