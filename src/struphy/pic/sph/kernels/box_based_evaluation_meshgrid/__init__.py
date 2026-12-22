"""The kernel of this folder: pyccel in ``box_based_evaluation_meshgrid_kernels.py``,
CUDA in ``box_based_evaluation_meshgrid_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: out
OUTPUTS = (19,)


def _n_threads(args):
    """One thread per evaluation point (eta1)."""
    return args[1].size


box_based_evaluation_meshgrid = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
