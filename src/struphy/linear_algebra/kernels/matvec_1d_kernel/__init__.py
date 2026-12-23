"""The kernel of this folder: pyccel in ``matvec_1d_kernel_kernels.py``, CUDA in ``matvec_1d_kernel_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: out
OUTPUTS = (2,)


def _n_threads(args):
    """One thread per entry of out, see matvec_1d_kernel_cuda.cu."""
    return args[2].size


matvec_1d_kernel = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
