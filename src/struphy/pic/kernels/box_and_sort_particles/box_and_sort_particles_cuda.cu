#include "struphy/pic/sorting_kernels.cuh"

using namespace struphy_cuda;

/**
 * Assign the box to each particle, reorder the markers (columns) by box and fill the box array for the new order, as in
 * box_and_sort_particles_kernels.box_and_sort_particles.
 *
 * One launch does one step, as one pyccel call: every step needs the complete result of the one before, and there is no
 * barrier across blocks inside a launch. One thread per marker or per box, whichever are more (n_threads =
 * max(n_markers, n_boxes + 1)):
 *
 * - step 0: find the box of marker i; zero the count of box i
 * - step 1: count marker i (atomic addition, atomic maximum)
 * - steps 2 to n_cols + 6: the steps 0 to n_cols + 4 of sort_and_fill_boxes, if the boxes fit; step 3 is serial,
 *   O(n_markers + n_boxes) in thread 0
 *
 * The markers (columns) end up in the same order as in pyccel, and all arrays are the same after every step.
 *
 * @param markers Marker buffer (n_cols x n_markers, one column per marker); the box goes to row box_index.
 * @param holes Hole mask (n_markers), updated for the new order.
 * @param nx, ny, nz Number of boxes in each direction, without the ghost boxes.
 * @param domain_array Domain of this process (left end, right end, number of cells per direction).
 * @param boxes Box array ((nx + 2) (ny + 2) (nz + 2) + 1 rows): the markers in each box, ascending, then -1.
 * @param next_index Number of particles per box (one entry per row of boxes).
 * @param cumul_next_index Output: first column of each box, and the number of particles in all boxes in the last entry
 * (one entry more than next_index).
 * @param sources Scratch (n_markers): the former column of each sorted marker.
 * @param sorted_row Scratch (n_markers): the sorted row between two launches.
 * @param max_in_box Largest number of particles in a box (one entry); if it is not smaller than the number of columns
 * of boxes, nothing is sorted and boxes is untouched.
 * @param box_index Row of the box number, counted from the end (negative).
 * @param step The step, 0 to n_cols + 6.
 */
extern "C" __global__ void box_and_sort_particles(Array2D<double> markers, Array1D<bool> holes, int nx, int ny, int nz,
                                                  Array1D<double> domain_array, Array2D<long long> boxes,
                                                  Array1D<long long> next_index, Array1D<long long> cumul_next_index,
                                                  Array1D<long long> sources, Array1D<double> sorted_row,
                                                  Array1D<long long> max_in_box, int box_index, int step) {
    // CUDA-only: marker or box of this thread
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (step == 0) {
        sorting_kernels::assign_box_to_each_particle(i, markers, holes, nx, ny, nz, domain_array, box_index);
        sorting_kernels::reset_box_counts(i, next_index, max_in_box);
    } else if (step == 1) {
        sorting_kernels::count_particles_in_boxes(i, markers, holes, next_index, max_in_box, box_index);
    } else if (max_in_box(0) < boxes.shape[1]) {
        sorting_kernels::sort_and_fill_boxes_step(i, markers, holes, boxes, next_index, cumul_next_index, sources,
                                                  sorted_row, box_index, step - 2);
    }
}
