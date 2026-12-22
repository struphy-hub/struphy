"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: markers
OUTPUTS = (0,)


def _n_threads(args):
    """One thread per marker, the rows of markers, see calculate_guiding_center_from_6d_cuda.cu."""
    return args[0].shape[0]


calculate_guiding_center_from_6d = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
