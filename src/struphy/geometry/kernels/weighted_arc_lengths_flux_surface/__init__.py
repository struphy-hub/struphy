"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: dwls
OUTPUTS = (3,)


def _n_threads(args):
    """One thread per line segment, the entries of dwls, see weighted_arc_lengths_flux_surface_cuda.cu."""
    return args[3].size


weighted_arc_lengths_flux_surface = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
