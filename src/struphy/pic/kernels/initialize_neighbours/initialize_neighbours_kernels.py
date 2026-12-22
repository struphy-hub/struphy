"""List the neighbours of every sorting box, see :class:`~struphy.pic.sorting.SortingBoxes`."""

# module import (not names): the module may still be an older compiled version until `struphy compile` runs
import struphy.pic.sorting_kernels as sorting_kernels


def initialize_neighbours(
    neighbour: "int[:,:]",
    nx: "int",
    ny: "int",
    nz: "int",
):
    """Initialize the list of neighbours of boxes (find the index of the
    neighbours and put them in the right line of the neighbouring array).

    Parameters
    ----------
    neighbour : array
        Output, shape ``((nx + 2) * (ny + 2) * (nz + 2), 27)``: the 27 neighbours of each box (itself included), wrapped
        periodically.

    nx, ny, nz : int
        Number of boxes in each dimension, per mpi process.
    """
    for k in range(nz + 2):
        for j in range(ny + 2):
            for i in range(nx + 2):
                counter = 0
                loc_box = sorting_kernels.flatten_index(i, j, k, nx, ny, nz)
                for kk in range(k - 1, k + 2):
                    k_box = kk % (nz + 2)
                    for jj in range(j - 1, j + 2):
                        j_box = jj % (ny + 2)
                        for ii in range(i - 1, i + 2):
                            i_box = ii % (nx + 2)
                            neig_box = sorting_kernels.flatten_index(i_box, j_box, k_box, nx, ny, nz)
                            neighbour[loc_box, counter] = neig_box
                            counter += 1
