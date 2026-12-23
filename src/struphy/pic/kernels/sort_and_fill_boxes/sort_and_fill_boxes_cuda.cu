#include "struphy/pic/sorting_kernels.cuh"

using namespace struphy_cuda;

/**
 * Reorder the markers (columns) by box, then update holes and rebuild boxes for the new order, as in
 * sort_and_fill_boxes_kernels.sort_and_fill_boxes.
 *
 * One launch does one step, as one pyccel call: every step needs the complete result of the one before, and there is no
 * barrier across blocks inside a launch. One thread per marker or per box, whichever are more (n_threads =
 * max(n_markers, n_boxes + 1)):
 *
 * - step 0: sources(i) = i
 * - step 1: thread 0 finds the sorted order, O(n_markers + n_boxes) serial steps (see find_sources)
 * - steps 2 to n_cols + 2: reorder the markers row by row (see reorder_row)
 * - step n_cols + 3: find out whether marker i is a hole; empty box i and zero its count
 * - step n_cols + 4: insert marker i into its box (atomic minimum, see assign_particles_to_boxes)
 *
 * The markers (columns) end up in the same order as in pyccel, and all arrays are the same after every step.
 *
 * @param markers Marker buffer (n_cols x n_markers, one column per marker) with the box number in row box_index.
 * @param holes Hole mask (n_markers), updated for the new order.
 * @param boxes Box array (one row per box, the last one for particles outside of the boxes), rebuilt.
 * @param next_index Number of particles per box, as left by box_particles or fill_boxes; the same afterwards.
 * @param cumul_next_index Output: first column of each box, and the number of particles in all boxes in the last entry
 * (one entry more than next_index).
 * @param sources Scratch (n_markers): the former column of each sorted marker.
 * @param sorted_row Scratch (n_markers): the sorted row between two launches.
 * @param box_index Row of the box number, counted from the end (negative).
 * @param step The step, 0 to n_cols + 4.
 */
extern "C" __global__ void sort_and_fill_boxes(Array2D<double> markers, Array1D<bool> holes, Array2D<long long> boxes,
                                               Array1D<long long> next_index, Array1D<long long> cumul_next_index,
                                               Array1D<long long> sources, Array1D<double> sorted_row, int box_index,
                                               int step) {
    // CUDA-only: marker or box of this thread
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    sorting_kernels::sort_and_fill_boxes_step(i, markers, holes, boxes, next_index, cumul_next_index, sources,
                                              sorted_row, box_index, step);
}
