from numpy import zeros


def compute_shifts(IoH: "bool[:]", p: "int[:]", B_nbasis: "int[:]", shift: "int[:]"):
    """This function computes by how much we must shift the indices in case we loop over the evaluation points.

    Parameters
    ----------
    IoH : 1d bool array
        Determines if we have interpolation or histopolation in each spatial direction. False means interpolation, True means histopolation.

    p : 1d int array
        array of 3 ints, they denote the degree of the B-splines (not the D-splines) for each one of the three spatial directions.

    B_nbasis: 1d int array
        Array with the number of B-splines in each direction.

    shifts : 1d int array
        array of 3 ints, each one denotes the amout by which we must shift the indices to loop around the quasi-points for each spatial direction.
    """
    for i, ioh in enumerate(IoH):
        # Histopolation
        if ioh:
            if p[i] == 1 and B_nbasis[i] != 1:
                shift[i] = -2 * B_nbasis[i] + 1
            else:
                shift[i] = -2 * B_nbasis[i]
        # Interpolation
        else:
            shift[i] = -2 * B_nbasis[i]


def get_local_problem_size(periodic: "bool[:]", p: "int[:]", IoH: "bool[:]"):
    """Determines the number of interpolation or histopolation weights present for a fixed index i.

    Parameters
    ----------
        periodic: 1d bool array
            Array that tell us if the splines are periodic or clamped in each dimension.

        p : 1d int array
            Degree of the B-splines in each direction.

        IoH : bool array
            Array with three bool entries, one per spatial direction. False means we are dealing with interpolation, True means we are dealing with histopolation.

    Returns
    -------
        lenj[0] : int
            The number of interpolation (or histopolation) weights we have in the first spatial direction for a given value of i.

        lenj[1] : int
            The number of interpolation (or histopolation) weights we have in the second spatial direction for a given value of i.

        lenj[2] : int
            The number of interpolation (or histopolation) weights we have in the third spatial direction for a given value of i.
    """
    lenj = zeros(3, dtype=int)

    for h in range(3):
        # Interpolation
        if not IoH[h]:
            lenj[h] = 2 * p[h] - 1
        # Histopolation
        else:
            if periodic[h]:
                lenj[h] = 2 * p[h]
            else:
                lenj[h] = 4 * p[h] - 4

    return lenj[0], lenj[1], lenj[2]


# We need a functions that tell us which of the quasi-interpolation points to take for a any given i
def select_quasi_points(i: int, p: int, Nbasis: int, periodic: bool):
    """Determines the start and end indices of the quasi-interpolation points that must be taken to get the ith FEEC coefficient.

    Parameters
    ----------
    i : int
        Index of the FEEC coefficient that must be computed.

    p : int
        B-spline degree.

    Nbasis: int
        Number of B-splines.

    periodic: bool
        Whether we have periodic boundary conditions.

    Returns
    -------
    start : int
        Start index of the quasi-interpolation points that must be consider to obtain the ith FEEC coefficient. This is an inclusive index.

    end : int
        End index of the quasi-interpolation points that must be consider to obtain the ith FEEC coefficient. This is an exclusive index.
    """
    if periodic:
        start = 2 * i
        end = int(2 * p) - 1 + 2 * i
        return start, end
    else:
        # Special case p = 1
        if p == 1:
            # raise Exception("The case clamped splines with p = 1 is not implemented at the moment. Please choose p > 1.")
            return 0, 0
        # Case p > 1
        else:
            if i <= 1:
                start = int((p + 1) * i)
                end = int((p + 1) * (i + 1))
            elif 1 < i and i <= (p - 2):
                start = int(i * p + ((i - 1) * i) / 2 + 1)
                end = int(start + p + i)
            elif (p - 1) <= i and i <= (Nbasis - p):
                start = int(p * p + ((p - 3) * (p - 2)) / 2 - 1)
                start += int(2 * (i - p + 1))
                end = int(start + 2 * p - 1)
            elif (Nbasis - p) < i and i < (Nbasis - 1):
                start = int((p - 2) * p + ((p - 3) * (p - 2)) / 2 + 2 * Nbasis)
                start += int(2 * (i + p - Nbasis - 1) * (p - 1) - ((i - Nbasis + p - 2) * (i - Nbasis + p - 1)) / 2)
                end = int(start + Nbasis + p - i - 1)
            elif i == (Nbasis - 1):
                # start, end = select_quasi_points(Nbasis-2, p, Nbasis, periodic)
                # While I figure out how to make a recursive call I will do it by hand
                ##############################################
                i = Nbasis - 2
                if i <= 1:
                    start = int((p + 1) * i)
                elif 1 < i and i <= (p - 2):
                    start = int(i * p + ((i - 1) * i) / 2 + 1)
                elif (p - 1) <= i and i <= (Nbasis - p):
                    start = int(p * p + ((p - 3) * (p - 2)) / 2 - 1)
                    start += int(2 * (i - p + 1))
                elif (Nbasis - p) < i and i < (Nbasis - 1):
                    start = int((p - 2) * p + ((p - 3) * (p - 2)) / 2 + 2 * Nbasis)
                    start += int(2 * (i + p - Nbasis - 1) * (p - 1) - ((i - Nbasis + p - 2) * (i - Nbasis + p - 1)) / 2)
                #############################################

                start += p + 1
                end = start + p + 1

            return start, end


def find_relative_col(col: int, row: int, Nbasis: int, periodic: bool):
    """Compute the relative row position of a StencilMatrix from the global column and row positions.

    Parameters
    ----------
    col : int
        Global column index.

    row : int
        Global row index.

    Nbasis : int
        Number of B(or D)-splines for this particular dimension.

    periodic : bool
        True if we have periodic boundary conditions in this direction, otherwise False.

    Returns
    -------
    relativecol : int
        The relative column position of col with respect to the the current row of the StencilMatrix.

    """
    if not periodic:
        relativecol = col - row
    # In the periodic case we must account for the possible looping of the basis functions when computing the relative row postion
    else:
        if col <= row:
            if abs(col - row) <= abs(col + Nbasis - row):
                relativecol = col - row
            else:
                relativecol = col + Nbasis - row
        else:
            if abs(col - row) <= abs(col - Nbasis - row):
                relativecol = col - row
            else:
                relativecol = col - Nbasis - row
    return relativecol


def get_rows_periodic(starts: int, ends: int, modl: int, modr: int, Nbasis: int, col: int, aux: "int[:]"):
    """Auxiliary kernel for gettinmg the non-zero rows in the periodic case.

    Parameters
    ----------
        starts : int
            The start index for the current MPI rank.

        ends : int
            The end index for the current MPI rank

        modl : int
            Determines the left most column that is non-zero for a given row. This column has index row+modl.

        modr : int
            Determines the right most column that is non-zero for a given row. This column has index row+modr.

        Nbasis : int
            The number of basis functions in the direction of interest.

        col : int
            The index of the B or D-spline.

        aux : 1d int array
            Array where we put a one if the current row could have a non-zero FE coefficient for the column given by col.
    """

    count = 0
    for row in range(starts, ends + 1):
        for modifier in range(modl, modr):
            if col == (row + modifier) % Nbasis:
                aux[count] = 1
                break
        count += 1
