"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: f_eval_aux
OUTPUTS = (7,)


def _n_threads(args):
    """One thread per entry of f_eval_aux, see get_dofs_local_2_form_ec_component_weighted_cuda.cu."""
    return args[7].size


get_dofs_local_2_form_ec_component_weighted = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
