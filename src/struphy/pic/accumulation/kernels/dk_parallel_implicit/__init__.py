"""The kernel of this folder: pyccel in ``dk_parallel_implicit_kernels.py``,
CUDA in ``dk_parallel_implicit_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: args_markers (mode 0 stores c and the mid-point), vec_phi, vec_b
OUTPUTS = (0, 3, 4)

dk_parallel_implicit = Kernel.from_folder(__name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS})
