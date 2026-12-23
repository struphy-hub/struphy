"""The kernel of this folder: pyccel in ``sort_and_fill_boxes_kernels.py``, CUDA in ``sort_and_fill_boxes_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: markers, holes, boxes, next_index, cumul_next_index, sources, sorted_row
OUTPUTS = (0, 1, 2, 3, 4, 5, 6)


def n_steps(n_cols: int) -> int:
    """The kernel is called with step = 0, ..., n_steps - 1, for markers with `n_cols` rows."""
    return n_cols + 5


def _n_threads(args):
    """One thread per marker (column) or per box, whichever are more: the steps loop over the one or the other."""
    return max(args[0].shape[1], args[3].shape[0])


sort_and_fill_boxes = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
"""Sort the boxed particles and rebuild the box array, see :meth:`~struphy.pic.sorting.SortingBoxes.sort_and_fill_boxes`."""
