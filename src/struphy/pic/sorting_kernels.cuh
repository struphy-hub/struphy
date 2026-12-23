#pragma once
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
/**
 * Device versions of the box sorting helpers in struphy.pic.sorting_kernels.
 *
 * The helpers that loop over all markers or all boxes in pyccel take the index of the calling thread instead (`ip` for
 * a marker, `box` for a box) and do the work of that index; they return at once for an index past the end, so one
 * launch can serve loops of different lengths. A helper only reads what no other thread writes in the same launch,
 * except for the atomics that are documented at the helper.
 */
namespace struphy_cuda::sorting_kernels {
/**
 * Global index of a box from its indices in the three directions, as in sorting_kernels.flatten_index with the default
 * ordering ("fortran_ordering"; the only one the kernels use).
 *
 * @param n1, n2, n3 Box index in each direction (0 and nx + 1 are ghost boxes).
 * @param nx, ny, nz Number of boxes in each direction, without the ghost boxes.
 * @return n_glob, the global index.
 */
__device__ inline long long flatten_index(long long n1, long long n2, long long n3, long long nx, long long ny,
                                          long long nz) {
    long long n_glob = n1 + n2 * (nx + 2) + n3 * (nx + 2) * (ny + 2);
    return n_glob;
}

/**
 * Indices of a box in the three directions from its global index, as in sorting_kernels.unflatten_index with the
 * default ordering ("fortran_ordering"; the only one the kernels use). Inverse of flatten_index.
 *
 * @param n_glob Global index of the box (not negative).
 * @param nx, ny, nz Number of boxes in each direction, without the ghost boxes (nz is not used in this ordering).
 * @param n1, n2, n3 Output box index in each direction (0 and nx + 1 are ghost boxes).
 */
__device__ inline void unflatten_index(long long n_glob, long long nx, long long ny, long long /* nz */, long long& n1,
                                       long long& n2, long long& n3) {
    n3 = n_glob / ((nx + 2) * (ny + 2));
    long long rest = n_glob - n3 * (nx + 2) * (ny + 2);
    n2 = rest / (nx + 2);
    n1 = rest - n2 * (nx + 2);
}

/**
 * The box in which the point (eta1, eta2, eta3) is located, or -1 if the point is not on the process, as in
 * sorting_kernels.find_box.
 *
 * @param eta1, eta2, eta3 Logical point (by value: moved off the domain boundary by 1e-8 inside).
 * @param nx, ny, nz Number of boxes in each direction, without the ghost boxes.
 * @param domain_array Left end, right end (and number of cells) of the domain of this process per direction.
 * @return The global index of the box.
 */
__device__ inline long long find_box(double eta1, double eta2, double eta3, int nx, int ny, int nz,
                                     const Array1D<double>& domain_array) {
    // offset if point is on left boundary
    if (eta1 == domain_array(0)) eta1 += 1e-8;
    if (eta2 == domain_array(3)) eta2 += 1e-8;
    if (eta3 == domain_array(6)) eta3 += 1e-8;

    // offset if point is on right boundary
    if (eta1 == domain_array(1)) eta1 -= 1e-8;
    if (eta2 == domain_array(4)) eta2 -= 1e-8;
    if (eta3 == domain_array(7)) eta3 -= 1e-8;

    // Leave some room before and after the end of the domain for the box coming from neighbouring processes
    double x_l = domain_array(0) - (domain_array(1) - domain_array(0)) / nx;
    double x_r = domain_array(1) + (domain_array(1) - domain_array(0)) / nx;
    double y_l = domain_array(3) - (domain_array(4) - domain_array(3)) / ny;
    double y_r = domain_array(4) + (domain_array(4) - domain_array(3)) / ny;
    double z_l = domain_array(6) - (domain_array(7) - domain_array(6)) / nz;
    double z_r = domain_array(7) + (domain_array(7) - domain_array(6)) / nz;

    // written as a negated test so that a NaN position is in no box (undefined in pyccel)
    if (!(eta1 >= x_l && eta1 <= x_r && eta2 >= y_l && eta2 <= y_r && eta3 >= z_l && eta3 <= z_r)) return -1;
    long long n1 = (long long)floor((eta1 - x_l) / (x_r - x_l) * (nx + 2));
    long long n2 = (long long)floor((eta2 - y_l) / (y_r - y_l) * (ny + 2));
    long long n3 = (long long)floor((eta3 - z_l) / (z_r - z_l) * (nz + 2));

    return flatten_index(n1, n2, n3, nx, ny, nz);
}

/**
 * Zero the counts of the particles, as in sorting_kernels.reset_box_counts. One thread per box.
 *
 * @param box Index of the thread; thread 0 also zeroes max_in_box.
 * @param next_index Number of particles per box, zeroed.
 * @param max_in_box Largest number of particles in a box (one entry), zeroed.
 */
__device__ inline void reset_box_counts(long long box, const Array1D<long long>& next_index,
                                        const Array1D<long long>& max_in_box) {
    if (box < next_index.shape[0]) next_index(box) = 0;
    if (box == 0) max_in_box(0) = 0;
}

/**
 * Assign the box to one particle, as in sorting_kernels.assign_box_to_each_particle. One thread per marker.
 *
 * @param ip Marker of the thread.
 * @param markers Marker buffer (n_cols x n_markers, one column per marker); row box_index gets the box number.
 * @param holes Hole mask; a hole gets the last box number, like a particle outside of the boxes.
 * @param nx, ny, nz Number of boxes in each direction, without the ghost boxes.
 * @param domain_array Domain of this process, see find_box.
 * @param box_index Row of the box number, counted from the end (negative).
 */
__device__ inline void assign_box_to_each_particle(long long ip, const Array2D<double>& markers,
                                                   const Array1D<bool>& holes, int nx, int ny, int nz,
                                                   const Array1D<double>& domain_array, int box_index) {
    if (ip >= markers.shape[1]) return;
    long long l = markers.shape[0];
    long long n_box = (nx + 2LL) * (ny + 2LL) * (nz + 2LL);
    if (!holes(ip)) {
        long long a = find_box(markers(0, ip), markers(1, ip), markers(2, ip), nx, ny, nz, domain_array);
        if (a < n_box && a >= 0) n_box = a;
    }
    markers(l + box_index, ip) = (double)n_box;
}

/**
 * Count one particle in its box, as in sorting_kernels.count_particles_in_boxes. One thread per marker.
 *
 * The count is an atomic addition, whose return value (the count before) runs through 0, ..., n - 1 in a box with n
 * particles, in any order; the largest value + 1 over all boxes, found with an atomic maximum, is the result.
 *
 * @param ip Marker of the thread; holes are skipped.
 * @param markers Marker buffer with the box number in row box_index.
 * @param holes Hole mask.
 * @param next_index Number of particles per box; zero before the launch.
 * @param max_in_box Largest number of particles in a box (one entry); zero before the launch.
 * @param box_index Row of the box number, counted from the end (negative).
 */
__device__ inline void count_particles_in_boxes(long long ip, const Array2D<double>& markers,
                                                const Array1D<bool>& holes, const Array1D<long long>& next_index,
                                                const Array1D<long long>& max_in_box, int box_index) {
    if (ip >= markers.shape[1] || holes(ip)) return;
    long long a = (long long)markers(markers.shape[0] + box_index, ip);
    // CUDA-only: the count of the box after this addition
    long long count = cunumpy_atomic_add(&next_index(a), 1LL) + 1;
    // the value only grows, so a (possibly outdated) read that is large enough saves the atomic
    if (max_in_box(0) < count) atomicMax(&max_in_box(0), count);
}

/**
 * Empty one box, as in sorting_kernels.clear_boxes. One thread per box.
 *
 * @param box Box of the thread.
 * @param boxes Box array (one row per box); the row is set to -1.
 * @param next_index Number of particles per box, zeroed.
 */
__device__ inline void clear_boxes(long long box, const Array2D<long long>& boxes,
                                   const Array1D<long long>& next_index) {
    if (box < boxes.shape[0]) {
        for (long long c = 0; c < boxes.shape[1]; ++c) boxes(box, c) = -1;
    }
    if (box < next_index.shape[0]) next_index(box) = 0;
}

/**
 * Write one particle index into the box array, as in sorting_kernels.assign_particles_to_boxes. One thread per marker.
 *
 * pyccel goes through the markers in ascending order, so every row of boxes is ascending. Here the threads of a box
 * insert their markers in any order, and the row becomes ascending without a barrier: a thread starts at entry 0 with
 * its marker p and exchanges the entry with the minimum of the entry and p (one atomic). If the entry was empty the
 * thread is done, else it goes on to the next entry with the larger of the two. Entry c passes on everything it gets
 * except the smallest, so it ends up with the c-th smallest marker of the box, whatever the order of the threads. As an
 * unsigned number the empty entry -1 is the largest one, so it needs no special case.
 *
 * Every thread does at most n steps in a box of n particles, about n^2 / 2 per box in total; nothing waits for another
 * thread.
 *
 * @param ip Marker of the thread; holes are skipped.
 * @param markers Marker buffer with the box number in row box_index.
 * @param holes Hole mask.
 * @param boxes Box array, empty (-1) before the launch, with more columns than there are particles in a box.
 * @param next_index Number of particles per box, counted again (atomic); zero before the launch.
 * @param box_index Row of the box number, counted from the end (negative).
 */
__device__ inline void assign_particles_to_boxes(long long ip, const Array2D<double>& markers,
                                                 const Array1D<bool>& holes, const Array2D<long long>& boxes,
                                                 const Array1D<long long>& next_index, int box_index) {
    if (ip >= markers.shape[1] || holes(ip)) return;
    long long a = (long long)markers(markers.shape[0] + box_index, ip);
    cunumpy_atomic_add(&next_index(a), 1LL);

    // CUDA-only: the empty entry -1 as an unsigned number, and the marker that still needs an entry
    const unsigned long long empty = ~0ULL;
    unsigned long long p = (unsigned long long)ip;
    for (long long c = 0; c < boxes.shape[1]; ++c) {
        unsigned long long* entry = reinterpret_cast<unsigned long long*>(&boxes(a, c));
        // entries only decrease, so an entry that was once smaller than p stays smaller: no atomic needed
        if (*entry < p) continue;
        unsigned long long old = atomicMin(entry, p);
        if (old == empty) return;
        if (old > p) p = old;
    }
}

/**
 * Let one marker stay where it is, as in sorting_kernels.initialize_sources. One thread per marker.
 *
 * @param ip Marker of the thread.
 * @param sources Old column of each sorted marker; set to ip.
 */
__device__ inline void initialize_sources(long long ip, const Array1D<long long>& sources) {
    if (ip < sources.shape[0]) sources(ip) = ip;
}

/**
 * Find the order of the markers sorted by box, as in sorting_kernels.find_sources. Called by ONE thread, which does
 * the whole search: O(n_markers + n_boxes) dependent steps.
 *
 * Which marker goes to which column of its box depends on all moves before it (every marker takes the next free column
 * of its box, in the order of the chain of moves), so the steps cannot be divided among threads if the order is to be
 * that of pyccel. The search only touches the box row, sources and the counts; the markers themselves are moved
 * afterwards, in parallel (reorder_row).
 *
 * @param markers Marker buffer with the box number in row box_index (not changed).
 * @param sources Output: column p of the sorted markers is column sources(p) of markers. Initialized by
 * initialize_sources.
 * @param next_index Number of particles per box.
 * @param cumul_next_index Output: first column of each box, and the number of particles in all boxes in the last entry.
 * @param box_index Row of the box number, counted from the end (negative).
 */
__device__ inline void find_sources(const Array2D<double>& markers, const Array1D<long long>& sources,
                                    const Array1D<long long>& next_index, const Array1D<long long>& cumul_next_index,
                                    int box_index) {
    long long l = markers.shape[0];
    long long n_boxes = next_index.shape[0];

    // during the search: next free column of each box
    long long c = 0;
    for (long long box = 0; box < n_boxes; ++box) {
        cumul_next_index(box) = c;
        c += next_index(box);
    }
    cumul_next_index(n_boxes) = c;

    long long box_end = 0;
    for (long long box = 0; box < n_boxes; ++box) {
        box_end += next_index(box);
        while (cumul_next_index(box) < box_end) {
            long long loc_i = cumul_next_index(box);
            long long source = loc_i;
            long long swap_i = -1;
            while (swap_i != loc_i) {
                long long box_i = (long long)markers(l + box_index, source);
                swap_i = cumul_next_index(box_i);
                cumul_next_index(box_i) = swap_i + 1;
                sources(swap_i) = source;
                // the marker that was in this column must move next
                source = swap_i;
            }
        }
    }

    // back to the first column of each box
    c = 0;
    for (long long box = 0; box < n_boxes; ++box) {
        cumul_next_index(box) = c;
        c += next_index(box);
    }
}

/**
 * Reorder the markers row by row, as in sorting_kernels.reorder_row. One thread per marker.
 *
 * The thread writes entry ip of the sorted row `row - 1` back and then gathers entry ip of row `row`. Row row - 1 is
 * only written and row `row` only read in this launch, and only this thread uses entry ip of sorted_row.
 *
 * @param ip Marker (column of the sorted markers) of the thread.
 * @param markers Marker buffer.
 * @param sources Old column of each sorted marker (find_sources).
 * @param sorted_row Scratch, one entry per marker: the sorted row between two launches.
 * @param row Row to gather, 0 to markers.shape[0]; for 0 nothing is written back, for the last value nothing gathered.
 */
__device__ inline void reorder_row(long long ip, const Array2D<double>& markers, const Array1D<long long>& sources,
                                   const Array1D<double>& sorted_row, long long row) {
    if (ip >= markers.shape[1]) return;
    if (row > 0) markers(row - 1, ip) = sorted_row(ip);
    if (row < markers.shape[0]) sorted_row(ip) = markers(row, sources(ip));
}

/**
 * Mark an empty column of the marker array (markers(0, ip) == -1), as in sorting_kernels.find_holes. One thread per
 * marker.
 *
 * @param ip Marker of the thread.
 * @param markers Marker buffer.
 * @param holes Hole mask; entry ip is written.
 */
__device__ inline void find_holes(long long ip, const Array2D<double>& markers, const Array1D<bool>& holes) {
    if (ip < markers.shape[1]) holes(ip) = markers(0, ip) == -1.0;
}

/**
 * Step `step` of sort_and_fill_boxes, as in sorting_kernels.sort_and_fill_boxes_step: the work of one thread.
 *
 * @param i Index of the thread: a marker, a box, or both (in the step that finds the holes and empties the boxes).
 * @param markers, holes, boxes, next_index, cumul_next_index, sources, sorted_row, box_index, step See the kernel
 * sort_and_fill_boxes.
 */
__device__ inline void sort_and_fill_boxes_step(long long i, const Array2D<double>& markers, const Array1D<bool>& holes,
                                                const Array2D<long long>& boxes, const Array1D<long long>& next_index,
                                                const Array1D<long long>& cumul_next_index,
                                                const Array1D<long long>& sources, const Array1D<double>& sorted_row,
                                                int box_index, int step) {
    long long n_cols = markers.shape[0];
    if (step == 0) {
        initialize_sources(i, sources);
    } else if (step == 1) {
        // serial: the other threads have nothing to do
        if (i == 0) find_sources(markers, sources, next_index, cumul_next_index, box_index);
    } else if (step < n_cols + 3) {
        reorder_row(i, markers, sources, sorted_row, step - 2);
    } else if (step == n_cols + 3) {
        find_holes(i, markers, holes);
        clear_boxes(i, boxes, next_index);
    } else if (step == n_cols + 4) {
        // the number of particles per box is unchanged, so they still fit into the box array
        assign_particles_to_boxes(i, markers, holes, boxes, next_index, box_index);
    }
}
}  // namespace struphy_cuda::sorting_kernels
