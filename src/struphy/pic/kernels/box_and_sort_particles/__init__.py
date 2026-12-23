"""The kernel of this folder: pyccel in ``box_and_sort_particles_kernels.py``, CUDA in ``box_and_sort_particles_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: markers, holes, boxes, next_index, cumul_next_index, sources, sorted_row, max_in_box
OUTPUTS = (0, 1, 6, 7, 8, 9, 10, 11)


def n_steps(n_cols: int) -> int:
    """The kernel is called with step = 0, ..., n_steps - 1, for markers with `n_cols` rows."""
    return n_cols + 7


def _n_threads(args):
    """One thread per marker (column) or per box, whichever are more: the steps loop over the one or the other."""
    return max(args[0].shape[1], args[7].shape[0])


box_and_sort_particles = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
"""Assign boxes, sort by box and rebuild the box array, see
:meth:`~struphy.pic.sorting.SortingBoxes.box_and_sort_particles`."""
