"""The kernel of this folder: pyccel in ``kernel_3d_matrixfree_kernels.py``, CUDA in ``kernel_3d_matrixfree_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: data_out
OUTPUTS = (34,)


def _n_threads(args):
    """One thread per (element, codomain basis function in direction 1), see kernel_3d_matrixfree_cuda.cu."""
    n_elements = args[0].size * args[1].size * args[2].size
    return n_elements * (int(args[6]) + 1)  # pi1


kernel_3d_matrixfree = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
