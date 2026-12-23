"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: vec
OUTPUTS = (0,)


def _n_threads(args):
    """One thread per entry of vec, see apply_three_point_filter_3d_cuda.cu."""
    return args[0].size


apply_three_point_filter_3d = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
