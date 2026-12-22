"""The kernel of this folder: pyccel in ``kernel_3d_diag_kernels.py``, CUDA in ``kernel_3d_diag_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: data
OUTPUTS = (19,)


def _n_threads(args):
    """One thread per (element, basis function), see kernel_3d_diag_cuda.cu."""
    n_threads = args[0].size * args[1].size * args[2].size
    for degree in args[3:6]:  # pi1, pi2, pi3
        n_threads *= int(degree) + 1
    return n_threads


kernel_3d_diag = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
