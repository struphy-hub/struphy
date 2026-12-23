"""The kernel of this folder: pyccel in ``surface_kernel_3d_mat_kernels.py``, CUDA in ``surface_kernel_3d_mat_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: data
OUTPUTS = (23,)


def _n_threads(args):
    """One thread per (element, codomain basis function, domain basis function), see surface_kernel_3d_mat_cuda.cu."""
    pi, pj = args[2:5], args[5:8]
    normal_dir = args[21]
    n_threads = args[0].size * args[1].size
    for d in range(3):
        if d != normal_dir:  # the two tangential directions
            n_threads *= (int(pi[d]) + 1) * (int(pj[d]) + 1)
    return n_threads


surface_kernel_3d_mat = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
