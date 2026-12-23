"""The kernel of this folder: pyccel in ``transpose_1d_kernel_kernels.py``, CUDA in ``transpose_1d_kernel_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: matT
OUTPUTS = (1,)


def _n_threads(args):
    """One thread per entry of matT, see transpose_1d_kernel_cuda.cu."""
    return args[1].size


transpose_1d_kernel = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
