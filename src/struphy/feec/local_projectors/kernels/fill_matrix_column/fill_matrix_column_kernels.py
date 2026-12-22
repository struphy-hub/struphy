"""Kernel for filling the collumn col of a matrix, with the rows of FE coefficients of the current MPI rank."""


def fill_matrix_column(
    starts: "int[:]",
    ends: "int[:]",
    pds: "int[:]",
    col: int,
    VNbasis: "int[:]",
    mat: "float[:,:]",
    coeff: "float[:,:,:]",
):
    """Kernel for filling the collumn col of a matrix, with the rows of FE coefficients belonging to the current MPI rank.

    Parameters
    ----------
        starts: 1d int array
            Array with the StencilVector start indices for each MPI rank.

        ends: 1d int array
            Array with the StencilVector end indices for each MPI rank.

        pds: 1d int array
            Array with the StencilVector pads for each MPI rank.

        col : int
            Tell us the column to be filled.

        VNbasis : 1d int array
            Array with the number of basis functions of the output space.

        mat : 2d float array
            Matrix that we shall fill in this kernel.

        coeff : 3d float array
            Array of FEEC coefficients.
    """

    count0 = 0
    for row0 in range(starts[0], ends[0] + 1):
        count1 = 0
        for row1 in range(starts[1], ends[1] + 1):
            count2 = 0
            for row2 in range(starts[2], ends[2] + 1):
                row = row2 + row1 * VNbasis[2] + row0 * VNbasis[2] * VNbasis[1]
                mat[row, col] = coeff[pds[0] + count0, pds[1] + count1, pds[2] + count2]
                count2 += 1
            count1 += 1
        count0 += 1
