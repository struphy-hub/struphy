"""Kernel for getting the list of rows that are non-zero for the current BasisProjectionLocal column."""

from struphy.feec.local_projectors_kernels import get_rows_periodic


def get_rows(
    col: int,
    starts: int,
    ends: int,
    p: int,
    Nbasis: int,
    periodic: bool,
    IoH: bool,
    BoD: bool,
    aux: "int[:]",
):
    """Kernel for getting the list of rows that are non-zero for the current BasisProjectionLocal column, within the start and end indices of the current MPI rank.

    Parameters
    ----------
        col : int
            The index of the B or D-spline.

        starts : int
            The start index for the current MPI rank.

        ends : int
            The end index for the current MPI rank

        p : int
            The B-spline degree for the dimension of interest.

        Nbasis : int
            The number of basis functions in the direction of interest.

        periodic : bool
            Whether we have periodic boundary conditions in this direction.

        IoH : bool
            False means we are dealing with interpolation, True means we are dealing with histopolation.

        BoD : bool
            False means we are dealing with B-splines, True means we are dealing with D-splines.

        aux : 1d int array
            Array where we put a one if the current row could have a non-zero FE coefficient for the column given by col.
    """
    # Periodic boundary conditions
    if periodic:
        # Histopolation
        if IoH:
            # D-splines
            if BoD:
                get_rows_periodic(starts, ends, -p + 1, p, Nbasis, col, aux)
            # B-splines
            if not BoD:
                get_rows_periodic(starts, ends, -p + 1, p + 1, Nbasis, col, aux)
        # Interpolation
        if not IoH:
            # D-splines
            if BoD:
                # Special case p = 1
                if p == 1:
                    get_rows_periodic(starts, ends, -1, 1, Nbasis, col, aux)
                if p != 1:
                    get_rows_periodic(starts, ends, -p + 1, p - 1, Nbasis, col, aux)
            # B-splines
            if not BoD:
                get_rows_periodic(starts, ends, -p + 1, p, Nbasis, col, aux)
    # Clamped boundary conditions
    if not periodic:
        # Histopolation
        if IoH:
            # D-splines
            if BoD:
                count = 0
                for row in range(starts, ends + 1):
                    if row >= 0 and row <= (p - 2) and col >= 0 and col <= row + p - 1:
                        aux[count] = 1
                    elif row >= (p - 1) and row < (Nbasis + 1 - p) and col >= (row - p + 1) and col <= (row + p - 1):
                        aux[count] = 1
                    elif (
                        row >= (Nbasis + 1 - p) and row <= (Nbasis - 1) and col >= (row - p + 1) and col <= (Nbasis - 1)
                    ):
                        aux[count] = 1
                    count += 1
            # B-splines
            if not BoD:
                count = 0
                for row in range(starts, ends + 1):
                    if row >= 0 and row <= (p - 2) and col >= 0 and col <= (row + p):
                        aux[count] = 1
                    elif row >= (p - 1) and row < (Nbasis - p) and col >= (row - p + 1) and col <= (row + p):
                        aux[count] = 1
                    elif row >= (Nbasis - p) and row <= (Nbasis - 2) and col >= (row - p + 1) and col <= (Nbasis - 1):
                        aux[count] = 1
                    count += 1
        # Interpolation
        if not IoH:
            # D-splines
            if BoD:
                count = 0
                for row in range(starts, ends + 1):
                    if row == 0 and col <= (p - 1):
                        aux[count] = 1
                    elif row > 0 and row < (p - 1) and col <= (row + p - 2):
                        aux[count] = 1
                    elif row >= (p - 1) and row <= (Nbasis + 1 - p) and col >= (row - p + 1) and col <= (row + p - 2):
                        aux[count] = 1
                    elif row > (Nbasis + 1 - p) and row < Nbasis and col >= (row - p + 1) and col <= (Nbasis - 1):
                        aux[count] = 1
                    elif row == Nbasis and col >= (Nbasis - p) and col <= (Nbasis - 1):
                        aux[count] = 1
                    count += 1
            # B-splines
            if not BoD:
                count = 0
                for row in range(starts, ends + 1):
                    if row == 0 and col <= p:
                        aux[count] = 1
                    elif row > 0 and row < (p - 1) and col <= (row + p - 1):
                        aux[count] = 1
                    elif row >= (p - 1) and row <= (Nbasis - p) and col >= (row - p + 1) and col <= (row + p - 1):
                        aux[count] = 1
                    elif row > (Nbasis - p) and row < (Nbasis - 1) and col >= (row - p + 1) and col <= (Nbasis - 1):
                        aux[count] = 1
                    elif row == (Nbasis - 1) and col >= (Nbasis - p - 1) and col <= (Nbasis - 1):
                        aux[count] = 1
                    count += 1
