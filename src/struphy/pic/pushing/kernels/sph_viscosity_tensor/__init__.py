"""The kernel of this folder: pyccel in ``sph_viscosity_tensor_kernels.py``,
CUDA in ``sph_viscosity_tensor_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: args_markers
OUTPUTS = (2,)

sph_viscosity_tensor = Kernel.from_folder(__name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS})
