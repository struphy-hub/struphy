"""Conversion of a 2d banded matrix to the StencilMatrix format."""

from numpy import mod, shape
from pyccel.decorators import pure


@pure
def band_to_stencil_1d(arr: "float[:, :]", out: "float[:, :]"):
    """Converts the 2d banded matrix arr, of shape (n, m) and with 2*p + 1 < m bands centered around the diagonal,
    into the array out, of shape (n, 2*p + 1), which corresponds to the StencilMatrix format.
    """
    s = shape(arr)
    p = shape(out)[1] // 2

    for i in range(s[0]):
        for j in range(2 * p + 1):
            jj = mod(i - p + j, s[1])
            out[i, j] = arr[i, jj]
