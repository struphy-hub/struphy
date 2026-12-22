"""The kernel of this folder: pyccel in ``hybrid_weight_kernels.py``, CUDA in ``hybrid_weight_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: data1, data2, data3
OUTPUTS = (15, 16, 17)


def _n_threads(args):
    """One thread per quadrature point, see hybrid_weight_cuda.cu."""
    n_elements = args[6].size * args[7].size * args[8].size  # spans1, spans2, spans3
    return n_elements * int(args[9]) * int(args[10]) * int(args[11])  # nq1, nq2, nq3


hybrid_weight = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
