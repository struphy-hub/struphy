#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Symmetric marker loading: 64 mirror images of each point in numbers, as in
 * set_particles_symmetric_3d_3v_kernels.set_particles_symmetric_3d_3v.
 *
 * One thread per marker i_part (column of markers), 64 * numbers.shape[0] threads (see __init__.py). The pyccel loop
 * makes each image from the previous one by one flip x -> 1 - x: the coordinate c is flipped at every image ip with
 * exactly c trailing zero bits (c = 0, ..., 5 for e[0], e[1], e[2], v[0], v[1], v[2]). A thread starts from the point
 * in numbers and applies the flips of its coordinates up to its own image ip, floor((ip + 2^c) / 2^(c+1)) of them, one
 * after the other, so that the round-off of 1 - (1 - x) is the same as in pyccel.
 *
 * @param numbers Points in the unit cube, one row (e, v) of 6 coordinates per point.
 * @param markers Output with one column per marker: positions e in rows 0 to 2, velocities v in rows 3 to 5; other
 *        rows are not written.
 */
extern "C" __global__ void set_particles_symmetric_3d_3v(Array2D<double> numbers, Array2D<double> markers) {
    const long long np = 64 * numbers.shape[0];

    CUNUMPY_THREAD_1D(i_part, np);

    const int ip = i_part % 64;

    // coordinate c of the point is e[c] for c < 3 and v[c - 3] otherwise
    for (int c = 0; c < 6; ++c) {
        double value = numbers(i_part / 64, c);

        // CUDA-only: how often the coordinate is flipped at the images 1, ..., ip
        const int n_flips = (ip + (1 << c)) >> (c + 1);
        for (int flip = 0; flip < n_flips; ++flip) value = 1 - value;

        markers(c, i_part) = value;
    }
}
