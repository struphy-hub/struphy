"""Kernel for storing the FE coefficients into the StencilMatrix."""

from struphy.feec.local_projectors_kernels import find_relative_col


def assemble_basis_projection_operator_local(
    starts: "int[:]",
    ends: "int[:]",
    pds: "int[:]",
    periodic: "bool[:]",
    p: "int[:]",
    col: "int[:]",
    VNbasis: "int[:]",
    mat: "float[:,:,:,:,:,:]",
    coeff: "float[:,:,:]",
    rows0: "int[:]",
    rows1: "int[:]",
    rows2: "int[:]",
    rowe0: "int[:]",
    rowe1: "int[:]",
    rowe2: "int[:]",
):
    """Kernel for storing the FE coefficients into the StencilMatrix.

    Parameters
    ----------
        starts: 1d int array
            Array with the StencilVector start indices for each MPI rank.

        ends: 1d int array
            Array with the StencilVector end indices for each MPI rank.

        pds: 1d int array
            Array with the StencilVector pads for each MPI rank.

        periodic: 1d bool array
            Array that tell us if the splines are periodic or clamped in each dimension.

        p : 1d int array
            Degree of the B-splines in the [e1,e2,e3] direction.

        col : 1d int array
            Tell us the value of the [first, second, third] global column

        VNbasis : 1d int array
            Array with the number of basis functions of the input space.

        mat : 6d float array
            Data array of the StencilMatrix.

        coeff : 3d float array
            Array of FEEC coefficients.

        rows0: 1d int array
            Array that tell us for which rows the basis function in the e1 direction produces non-zero entries. This array contains the start indeces of said regions.

        rows1: 1d int array
            Array that tell us for which rows the basis function in the e2 direction produces non-zero entries. This array contains the start indeces of said regions.

        rows2: 1d int array
            Array that tell us for which rows the basis function in the e3 direction produces non-zero entries. This array contains the start indeces of said regions.

        rowe0: 1d int array
            Array that tell us for which rows the basis function in the e1 direction produces non-zero entries. This array contains the end indeces of said regions.

        rowe1: 1d int array
            Array that tell us for which rows the basis function in the e2 direction produces non-zero entries. This array contains the end indeces of said regions.

        rowe2: 1d int array
            Array that tell us for which rows the basis function in the e3 direction produces non-zero entries. This array contains the end indeces of said regions.
    """

    count0 = 0
    for row0 in range(starts[0], ends[0] + 1):
        # This bool variable tell us if this row has a non-zero FE coefficient, based on the current basis function we are using on our projection
        compute0 = False
        # We iterate over the arrays with the start and end indices of non-zero row regions to check if our current row falls in one of them.
        for i00 in range(len(rows0)):
            if count0 >= rows0[i00] and count0 <= rowe0[i00]:
                compute0 = True
                break
        relativecol0 = find_relative_col(col[0], row0, VNbasis[0], periodic[0])
        if relativecol0 >= -p[0] and relativecol0 <= p[0] and compute0:
            count1 = 0
            for row1 in range(starts[1], ends[1] + 1):
                # This bool variable tell us if this row has a non-zero FE coefficient, based on the current basis function we are using on our projection
                compute1 = False
                # We iterate over the arrays with the start and end indices of non-zero row regions to check if our current row falls in one of them.
                for i11 in range(len(rows1)):
                    if count1 >= rows1[i11] and count1 <= rowe1[i11]:
                        compute1 = True
                        break
                relativecol1 = find_relative_col(col[1], row1, VNbasis[1], periodic[1])
                if relativecol1 >= -p[1] and relativecol1 <= p[1] and compute1:
                    count2 = 0
                    for row2 in range(starts[2], ends[2] + 1):
                        # This bool variable tell us if this row has a non-zero FE coefficient, based on the current basis function we are using on our projection
                        compute2 = False
                        # We iterate over the arrays with the start and end indices of non-zero row regions to check if our current row falls in one of them.
                        for i22 in range(len(rows2)):
                            if count2 >= rows2[i22] and count2 <= rowe2[i22]:
                                compute2 = True
                                break
                        relativecol2 = find_relative_col(col[2], row2, VNbasis[2], periodic[2])
                        if relativecol2 >= -p[2] and relativecol2 <= p[2] and compute2:
                            mat[
                                count0 + pds[0],
                                count1 + pds[1],
                                count2 + pds[2],
                                relativecol0 + p[0],
                                relativecol1 + p[1],
                                relativecol2 + p[2],
                            ] = coeff[count0, count1, count2]
                        count2 += 1
                count1 += 1
        count0 += 1
