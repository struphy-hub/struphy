"""The kernel of this folder: pyccel in ``get_rows_kernels.py``, CUDA in ``get_rows_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: aux
OUTPUTS = (8,)

# launch size: one thread per entry of aux, the first array argument (the default)
get_rows = Kernel.from_folder(__name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS})
