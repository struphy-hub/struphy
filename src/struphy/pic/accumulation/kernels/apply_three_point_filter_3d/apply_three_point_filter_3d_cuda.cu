#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Three-point filter of the spline coefficients of an accumulated vector, as in
 * apply_three_point_filter_3d_kernels.apply_three_point_filter_3d.
 *
 * One thread per entry of vec (n_threads = vec.size, see __init__.py), the last axis varying fastest. A thread computes
 * the filtered value of its own entry from the unfiltered copy vec_copy, so no thread reads what another one writes.
 * Threads in the ghost regions return without writing, as in pyccel.
 *
 * @param vec Data of the StencilVector (with ghost regions); the owned entries are overwritten by the filtered values.
 * @param vec_copy Copy of vec before filtering, same shape (made by the caller).
 * @param dir Component of the vector (0, 1, 2), which determines the D-spline directions of a 1- and 2-form.
 * @param form Degree of the form (0 to 3).
 * @param num_elements Number of cells in each direction.
 * @param spl_kind Whether the splines are periodic in each direction.
 * @param pn Spline degrees, also the paddings of vec, in each direction.
 * @param starts, ends Start and end indices (inclusive) of the owned entries in each direction.
 * @param alpha Weight of the entry itself; the two neighbours have (1 - alpha) / 2 in each direction.
 *
 * At a non-periodic boundary the missing neighbour is replaced by the boundary entry itself.
 */
extern "C" __global__ void apply_three_point_filter_3d(Array3D<double> vec, Array3D<double> vec_copy, int dir, int form,
                                                       Array1D<long long> num_elements, Array1D<bool> spl_kind,
                                                       Array1D<long long> pn, Array1D<long long> starts,
                                                       Array1D<long long> ends, double alpha) {
    CUNUMPY_THREAD_1D(thread, vec.size());

    double mask1d[3];
    long long top[3], i_bottom[3] = {0, 0, 0}, i_top[3] = {0, 0, 0}, fi[3], ir[3];
    int isDspline[3] = {0, 0, 0};

    // index range
    for (int i = 0; i < 3; ++i) ir[i] = ends(i) + 1 - starts(i);

    // CUDA-only: the entry of this thread replaces the pyccel loop variables; ghost entries are not filtered
    const long long i = thread / (vec.shape[1] * vec.shape[2]) - pn(0);
    const long long j = (thread / vec.shape[2]) % vec.shape[1] - pn(1);
    const long long k = thread % vec.shape[2] - pn(2);
    if (i < 0 || i >= ir[0]) return;
    if (j < 0 || j >= ir[1]) return;
    if (k < 0 || k >= ir[2]) return;

    // filtering mask
    mask1d[0] = 0.5 * (1 - alpha);
    mask1d[1] = alpha;
    mask1d[2] = 0.5 * (1 - alpha);

    // consider left and right boundary
    if (form == 1) {
        isDspline[dir] = 1;
    } else if (form == 2) {
        for (int l = 0; l < 3; ++l) isDspline[l] = 1;
        isDspline[dir] = 0;
    } else if (form == 3) {
        for (int l = 0; l < 3; ++l) isDspline[l] = 1;
    }

    for (int l = 0; l < 3; ++l) {
        if (spl_kind(l)) {
            top[l] = num_elements(l) - 1;
        } else {
            if (isDspline[l] == 1) {
                top[l] = num_elements(l) + pn(l) - 2;
            } else {
                top[l] = num_elements(l) + pn(l) - 1;
            }
        }
    }

    for (int l = 0; l < 3; ++l) {
        if (starts(l) == 0) i_bottom[l] = spl_kind(l) ? 0 : +1;
        if (ends(l) == top[l]) i_top[l] = spl_kind(l) ? 0 : -1;
    }

    // filtering
    double tmp = 0.0;

    for (int il = 0; il < 3; ++il) {
        for (int jl = 0; jl < 3; ++jl) {
            for (int kl = 0; kl < 3; ++kl) {
                fi[0] = pn(0) + i + il - 1;
                fi[1] = pn(1) + j + jl - 1;
                fi[2] = pn(2) + k + kl - 1;

                if (i == 0 && il == 0) fi[0] += i_bottom[0];
                if (j == 0 && jl == 0) fi[1] += i_bottom[1];
                if (k == 0 && kl == 0) fi[2] += i_bottom[2];

                if (i == ir[0] - 1 && il == 2) fi[0] += i_top[0];
                if (j == ir[1] - 1 && jl == 2) fi[1] += i_top[1];
                if (k == ir[2] - 1 && kl == 2) fi[2] += i_top[2];

                // the entry mask[il, jl, kl] of the pyccel kernel
                const double mask = mask1d[il] * mask1d[jl] * mask1d[kl];
                tmp += mask * vec_copy(fi[0], fi[1], fi[2]);
            }
        }
    }

    vec(pn(0) + i, pn(1) + j, pn(2) + k) = tmp;
}
