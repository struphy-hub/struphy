"""The kernel of this folder: pyccel in ``fill_boxes_kernels.py``, CUDA in ``fill_boxes_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: boxes, next_index, max_in_box
OUTPUTS = (2, 3, 4)

# the kernel is called with step = 0, ..., N_STEPS - 1
N_STEPS = 4


def _n_threads(args):
    """One thread per marker (column) or per box, whichever are more: the steps loop over the one or the other."""
    return max(args[0].shape[1], args[3].shape[0])


fill_boxes = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
"""Fill the box array from the box row of the markers, see :meth:`~struphy.pic.sorting.SortingBoxes.fill_boxes`."""
