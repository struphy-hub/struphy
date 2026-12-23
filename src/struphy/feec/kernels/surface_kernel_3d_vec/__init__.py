"""The kernel of this folder: pyccel in ``surface_kernel_3d_vec_kernels.py``, CUDA in ``surface_kernel_3d_vec_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: data
OUTPUTS = (17,)


def _n_threads(args):
    """One thread per (element, basis function), see surface_kernel_3d_vec_cuda.cu."""
    n_threads = args[0].size * args[1].size
    for degree in args[3:5]:  # pi1, pi2
        n_threads *= int(degree) + 1
    return n_threads


surface_kernel_3d_vec = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
