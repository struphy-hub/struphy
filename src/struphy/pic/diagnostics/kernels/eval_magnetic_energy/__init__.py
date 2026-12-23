"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: markers
OUTPUTS = (0,)


def _n_threads(args):
    """One thread per marker, the columns of markers, see eval_magnetic_energy_cuda.cu."""
    return args[0].shape[1]


eval_magnetic_energy = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
