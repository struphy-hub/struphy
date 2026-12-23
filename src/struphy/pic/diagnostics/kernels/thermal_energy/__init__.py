"""The kernel of this folder: pyccel in ``<name>_kernels.py``, CUDA in ``<name>_cuda.cu`` once ported."""

from cunumpy.kernels import Kernel

from struphy.utils.cuda_arguments import CUDA_STRUCTS

# the arguments the kernel writes to, by position: res
OUTPUTS = (0,)


def _n_threads(args):
    """One thread per quadrature point: nel1 * nel2 * nel3 * nq1 * nq2 * nq3, see thermal_energy_cuda.cu."""
    n_threads = 1
    for n in args[5:11]:
        n_threads *= int(n)
    return n_threads


thermal_energy = Kernel.from_folder(
    __name__, structs=CUDA_STRUCTS, host_options={"outputs": OUTPUTS}, n_threads_from=_n_threads
)
