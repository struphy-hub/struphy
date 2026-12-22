"""The kernel of this folder: pyccel in ``kernel_2d_eval_kernels.py``, CUDA in ``kernel_2d_eval_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: values
OUTPUTS = (11,)


def _n_threads(args):
    """One thread per entry of values (quadrature point), see kernel_2d_eval_cuda.cu."""
    return args[11].size


kernel_2d_eval = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
