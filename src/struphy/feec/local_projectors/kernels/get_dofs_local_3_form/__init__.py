"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: f_eval
OUTPUTS = (2,)


def _n_threads(args):
    """One thread per entry of f_eval, see get_dofs_local_3_form_cuda.cu."""
    return args[2].size


get_dofs_local_3_form = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
