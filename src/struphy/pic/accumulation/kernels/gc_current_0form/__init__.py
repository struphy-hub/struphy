"""The kernel of this folder: pyccel in ``gc_current_0form_kernels.py``,
CUDA in ``gc_current_0form_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: vec
OUTPUTS = (3,)

gc_current_0form = Kernel.from_folder(__name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS})
