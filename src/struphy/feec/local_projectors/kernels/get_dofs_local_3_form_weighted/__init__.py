"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: f_eval
OUTPUTS = (8,)


def _n_threads(args):
    """One thread per entry of f_eval, see get_dofs_local_3_form_weighted_cuda.cu."""
    return args[8].size


get_dofs_local_3_form_weighted = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
