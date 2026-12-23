"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: mat
OUTPUTS = (7,)


def _n_threads(args):
    """One thread per matrix row, an entry of coeff, see assemble_basis_projection_operator_local_cuda.cu."""
    return args[8].size


assemble_basis_projection_operator_local = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
