"""The kernel of this folder: pyccel in ``sph_physical_positions_kernels.py``,
CUDA in ``sph_physical_positions_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: args_markers
OUTPUTS = (0,)


def _n_threads(args):
    """One thread per column of the marker array, ghost particles included."""
    return args[0].markers.shape[1]


sph_physical_positions = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
