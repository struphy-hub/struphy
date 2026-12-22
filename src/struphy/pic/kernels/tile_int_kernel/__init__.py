"""The kernel of this folder: pyccel in ``tile_int_kernel_kernels.py``, CUDA in ``tile_int_kernel_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: out
OUTPUTS = (4,)


def _n_threads(args):
    """One thread per tile, the entries of out, see tile_int_kernel_cuda.cu."""
    return args[4].size


tile_int_kernel = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
