#pragma once
#include "cunumpy/array_view.cuh"
/**
 * Device helpers shared by the kernels assemble_dofs_for_weighted_basisfuns_{1,2,3}d, one direction at a time. They
 * extract calculations that the pyccel kernels do inline.
 */
namespace struphy_cuda::assemble_dofs_for_weighted_basisfuns {
/**
 * Range of the intervals that belong to one local DOF index; CUDA-only helper for the pyccel lines
 * `cumsub_i += sub1[ii]; i = ii - cumsub_i`, solved for ii.
 *
 * The entries of `sub` are 0 or 1 (1: the interval is the second part of a split histopolation cell, with the same DOF
 * as the interval before), so the DOF index never decreases with ii and its intervals are contiguous.
 *
 * @param sub Sub-interval indices, one entry (0 or 1) per interval.
 * @param i Local DOF index.
 * @param ii_begin Output: first interval of the DOF.
 * @param ii_end Output: one past its last interval.
 * @return Whether there is any interval; if not, the outputs are not set.
 */
__device__ inline bool find_intervals(const Array1D<long long>& sub, long long i, long long& ii_begin,
                                      long long& ii_end) {
    long long cumsub_i = 0;  // cumulative sub-interval index
    bool found = false;
    for (long long ii = 0; ii < sub.shape[0]; ++ii) {
        cumsub_i += sub(ii);
        const long long i_ii = ii - cumsub_i;  // local DOF index of interval ii
        if (i_ii > i) break;
        if (i_ii == i) {
            if (!found) ii_begin = ii;
            ii_end = ii + 1;
            found = true;
        }
    }
    return found;
}

/**
 * Column index in the _data of the StencilMatrix, as computed inline in the pyccel kernels (`col1`, `col2`, `col3`).
 *
 * @param m Global index of the basis function of the input space.
 * @param i_global Global index of the DOF (row), i + so1 in pyccel.
 * @param cut Largest difference of the global indices without a jump over the periodic boundary (cut1 in pyccel).
 * @param dim_in Dimension of the input space in this direction.
 * @param pi Padding of the input space in this direction.
 * @return The column index, with the padding added.
 */
__device__ inline long long column_index(long long m, long long i_global, long long cut, long long dim_in,
                                         long long pi) {
    // Diff of global indices, needs to be adjusted for boundary conditions
    const long long col_tmp = m - i_global;
    if (col_tmp > cut) {
        m = m - dim_in;
    } else if (col_tmp < -cut) {
        m = m + dim_in;
    }
    // add padding
    return pi + m - i_global;
}
}  // namespace struphy_cuda::assemble_dofs_for_weighted_basisfuns
