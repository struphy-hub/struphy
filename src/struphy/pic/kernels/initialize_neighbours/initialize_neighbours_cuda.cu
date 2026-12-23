#include "struphy/pic/sorting_kernels.cuh"

using namespace struphy_cuda;

/**
 * List the 27 neighbours of every sorting box (itself included), wrapped periodically, as in
 * initialize_neighbours_kernels.initialize_neighbours.
 *
 * One thread per box, i.e. per row of neighbour: the pyccel loops over the box indices (i, j, k) are replaced by the
 * inverse of flatten_index.
 *
 * @param neighbour Output, shape ((nx + 2) (ny + 2) (nz + 2), 27): the neighbours of each box.
 * @param nx, ny, nz Number of boxes in each direction, without the ghost boxes.
 */
extern "C" __global__ void initialize_neighbours(Array2D<long long> neighbour, int nx, int ny, int nz) {
    // CUDA-only: the box of this thread replaces the pyccel loop variables i, j, k
    long long loc_box = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (loc_box >= (nx + 2LL) * (ny + 2LL) * (nz + 2LL)) return;
    long long i = loc_box % (nx + 2);
    long long j = (loc_box / (nx + 2)) % (ny + 2);
    long long k = loc_box / ((nx + 2LL) * (ny + 2LL));

    int counter = 0;
    for (long long kk = k - 1; kk < k + 2; ++kk) {
        // the Python modulo is not negative: shift kk = -1 by one period
        long long k_box = (kk + nz + 2) % (nz + 2);
        for (long long jj = j - 1; jj < j + 2; ++jj) {
            long long j_box = (jj + ny + 2) % (ny + 2);
            for (long long ii = i - 1; ii < i + 2; ++ii) {
                long long i_box = (ii + nx + 2) % (nx + 2);
                long long neig_box = sorting_kernels::flatten_index(i_box, j_box, k_box, nx, ny, nz);
                neighbour(loc_box, counter) = neig_box;
                counter += 1;
            }
        }
    }
}
