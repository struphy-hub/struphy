"""The kernel of this folder: pyccel in ``kernel_1d_mat_kernels.py``, CUDA in ``kernel_1d_mat_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: data
OUTPUTS = (9,)


def _n_threads(args):
    """One thread per (element, codomain basis function, domain basis function), see kernel_1d_mat_cuda.cu."""
    n_threads = args[0].size
    for degree in args[1:3]:  # pi1, pj1
        n_threads *= int(degree) + 1
    return n_threads


kernel_1d_mat = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
