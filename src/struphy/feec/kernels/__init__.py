"""FEEC kernels, one folder per kernel (see ``CUDA_STRATEGY.md``).

Each folder ``<name>`` holds the pyccel kernel ``<name>_kernels.py`` and its CUDA version ``<name>_cuda.cu``. The
folder's ``__init__.py`` declares the kernel, a :class:`cunumpy.kernels.Kernel` that runs the version of the active
backend::

    from struphy.feec.kernels.hybrid_weight import hybrid_weight

Besides the utility kernels ``hybrid_weight``, ``band_to_stencil_{1,2,3}d`` (banded matrices to the StencilMatrix
format) and ``l2_projection_V0``, the folders hold the assembly kernels of
:mod:`struphy.feec.mass` (``kernel_{1,2,3}d_mat``, ``kernel_{1,2,3}d_vec``, ``kernel_{1,2,3}d_eval``,
``kernel_3d_matrixfree``, ``kernel_3d_diag``), of :mod:`struphy.feec.boundary_mass`
(``surface_kernel_3d_mat``, ``surface_kernel_3d_vec``) and of :mod:`struphy.feec.basis_projection_ops`
(``assemble_dofs_for_weighted_basisfuns_{1,2,3}d``).

On the CuPy backend, the kernels take CuPy arrays only: the callers convert the knot spans, quadrature weights and basis
function values, some of which :class:`~struphy.feec.psydac_derham.Derham` keeps on the host, once with ``xp.asarray``.
The number of threads follows from the arguments (``_n_threads`` in each folder's ``__init__.py``): one thread per
element and basis function (pair) with atomic additions for the integrals (``kernel_3d_matrixfree``: per element and
basis function in direction 1), one thread per output entry for ``kernel_{1,2,3}d_eval`` and
``assemble_dofs_for_weighted_basisfuns_{1,2,3}d``, which overwrite their output.
"""
