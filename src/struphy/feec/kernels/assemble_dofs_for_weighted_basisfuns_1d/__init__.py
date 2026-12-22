"""The kernel of this folder: pyccel in ``assemble_dofs_for_weighted_basisfuns_1d_kernels.py``, CUDA in ``assemble_dofs_for_weighted_basisfuns_1d_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: mat
OUTPUTS = (0,)


def _n_threads(args):
    """One thread per entry of mat, see assemble_dofs_for_weighted_basisfuns_1d_cuda.cu."""
    return args[0].size


assemble_dofs_for_weighted_basisfuns_1d = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
