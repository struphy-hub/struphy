"""The kernel of this folder: pyccel in ``box_particles_kernels.py``, CUDA in ``box_particles_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: markers, boxes, next_index, max_in_box
OUTPUTS = (0, 6, 7, 8)

# the kernel is called with step = 0, ..., N_STEPS - 1
N_STEPS = 4


def _n_threads(args):
    """One thread per marker (column) or per box, whichever are more: the steps loop over the one or the other."""
    return max(args[0].shape[1], args[7].shape[0])


box_particles = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
"""Assign the box to each particle and fill the box array, see :meth:`~struphy.pic.sorting.SortingBoxes.box_particles`."""
