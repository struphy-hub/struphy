"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: values
OUTPUTS = (5,)


def _n_threads(args):
    """One thread per evaluation point, see eval_spline_mpi_tensor_product_fast_cuda.cu."""
    return args[0].size * args[1].size * args[2].size


eval_spline_mpi_tensor_product_fast = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
