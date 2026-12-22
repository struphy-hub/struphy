"""The kernel of this folder: pyccel in ``band_to_stencil_2d_kernels.py``, CUDA in ``band_to_stencil_2d_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: out
OUTPUTS = (1,)


def _n_threads(args):
    """One thread per entry of out, see band_to_stencil_2d_cuda.cu."""
    return args[1].size


band_to_stencil_2d = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
