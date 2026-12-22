"""The kernel of this folder: pyccel in ``initialize_neighbours_kernels.py``, CUDA in ``initialize_neighbours_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: neighbour
OUTPUTS = (0,)

# one thread per box: the rows of the first array, which cunumpy infers
initialize_neighbours = Kernel.from_folder(__name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS})
"""List the neighbours of every sorting box, see :class:`~struphy.pic.sorting.SortingBoxes`."""
