"""The kernel of this folder: pyccel in ``push_gc_pullback_kernels.py``,
CUDA in ``push_gc_pullback_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: args_markers
OUTPUTS = (2,)

push_gc_pullback = Kernel.from_folder(__name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS})
