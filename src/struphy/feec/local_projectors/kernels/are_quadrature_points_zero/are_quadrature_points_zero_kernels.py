"""Kernel for determinig if a given spline is zero for all quadrature points of one integral."""

from numpy import shape


def are_quadrature_points_zero(aux: "int[:]", p: int, basis: "float[:]"):
    """Kernel for determinig if a given spline is zero for all quadrature points that together are used to compute one integral.

    Parameters
    ----------
        aux : 1d int array
            Must be given as an array full of ones. After the kernel is done it shall have zeros at the points for which the basis function was zero at all p Gauss-Legandre quadrature points.

        p : int
            Degree of the B-splines in the current dirtection of work.

        basis : 1d float array
            Array with the evaluated basis functions for the current direction of work.
    """

    for i in range(shape(aux)[0]):
        in_start = i * p
        all_zero = True
        for ii in range(p):
            if basis[in_start + ii] != 0.0:
                all_zero = False
                break
        if all_zero:
            aux[i] = 0
