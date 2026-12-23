"""The kernel of this folder: pyccel in ``kernel_2d_mat_kernels.py``, CUDA in ``kernel_2d_mat_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: data
OUTPUTS = (17,)


def _n_threads(args):
    """One thread per (element, codomain basis function, domain basis function), see kernel_2d_mat_cuda.cu."""
    n_threads = args[0].size * args[1].size
    for degree in args[2:6]:  # pi1, pi2, pj1, pj2
        n_threads *= int(degree) + 1
    return n_threads


kernel_2d_mat = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
