"""The kernel of this folder: pyccel in ``fill_matrix_column_kernels.py``, CUDA in ``fill_matrix_column_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: mat
OUTPUTS = (5,)


def _n_threads(args):
    """One thread per entry of coeff (ghost regions included), see fill_matrix_column_cuda.cu."""
    return args[6].size


fill_matrix_column = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
