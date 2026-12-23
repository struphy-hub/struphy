"""Conversion of a 4d banded matrix to the StencilMatrix format."""

from numpy import mod, shape
from pyccel.decorators import pure


@pure
def band_to_stencil_2d(arr: "float[:, :, :, :]", out: "float[:, :, :, :]"):
    """Converts a 4d banded matrix to StencilMatrix format (see band_to_stencil_1d)."""
    s = shape(arr)
    p1 = shape(out)[2] // 2
    p2 = shape(out)[3] // 2

    for i1 in range(s[0]):
        for j1 in range(2 * p1 + 1):
            jj1 = mod(i1 - p1 + j1, s[2])

            for i2 in range(s[1]):
                for j2 in range(2 * p2 + 1):
                    jj2 = mod(i2 - p2 + j2, s[3])
                    out[i1, i2, j1, j2] = arr[i1, i2, jj1, jj2]
