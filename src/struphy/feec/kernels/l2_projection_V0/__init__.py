"""The kernel of this folder: pyccel in ``l2_projection_V0_kernels.py``, CUDA in ``l2_projection_V0_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: vec
OUTPUTS = (5,)


def _n_threads(args):
    """One thread per quadrature point, the entries of fun_vals, see l2_projection_V0_cuda.cu."""
    return args[12].size


l2_projection_V0 = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
