"""Transpose of a 1d stencil matrix."""


def transpose_1d_kernel(
    mat: "float[:, :]",
    matT: "float[:, :]",
    s_in: int,  # refers to matT
    p_in: int,
    add: int,
    s_out: int,
    e_out: int,
    p_out: int,
):
    for i1 in range(s_out, e_out):  # global row index of matT = global column index of mat
        i1_loc = i1 - s_out  # local row index of matT
        for d1 in range(2 * p_in + 1):
            j1 = i1 - p_in + d1  # global column index of matT
            j1_loc = j1 - s_in  # local column index of matT = local row index of mat

            matT[p_out + i1_loc, d1] = mat[p_in + j1_loc, p_out + i1 - j1]

    # last row treated separately
    i1 = e_out
    i1_loc = i1 - s_out  # local row index of matT
    for d1 in range(2 * p_in + add):
        j1 = i1 - p_in + d1  # global column index of matT
        j1_loc = j1 - s_in  # local column index of matT = local row index of mat

        matT[p_out + i1_loc, d1] = mat[p_in + j1_loc, p_out + i1 - j1]
