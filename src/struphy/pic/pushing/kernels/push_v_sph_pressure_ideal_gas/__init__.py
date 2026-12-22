"""The kernel of this folder: pyccel in ``push_v_sph_pressure_ideal_gas_kernels.py``,
CUDA in ``push_v_sph_pressure_ideal_gas_cuda.cu``."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: args_markers
OUTPUTS = (2,)

push_v_sph_pressure_ideal_gas = Kernel.from_folder(__name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS})
