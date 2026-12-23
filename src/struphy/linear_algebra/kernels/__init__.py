"""Stencil matrix kernels (matrix-vector product, transpose), one folder per kernel (see ``CUDA_STRATEGY.md``).

Each folder ``<name>`` holds the pyccel kernel ``<name>_kernels.py`` and, once ported, its CUDA version
``<name>_cuda.cu``. The folder's ``__init__.py`` declares the kernel, a :class:`cunumpy.kernels.Kernel` that runs the
version of the active backend::

    from struphy.linear_algebra.kernels.matvec_3d_kernel import matvec_3d_kernel

The helpers for 3x3 matrices that other kernels call are in :mod:`struphy.linear_algebra.linalg_kernels`.
"""
