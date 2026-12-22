"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: spline_values
OUTPUTS = (13,)


def _n_threads(args):
    """One thread per evaluation point, see evaluate_matrix_cuda.cu."""
    return args[10].shape[0] * args[11].shape[1] * args[12].shape[2]


evaluate_matrix = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
