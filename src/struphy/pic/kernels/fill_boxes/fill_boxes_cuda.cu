#include "struphy/pic/sorting_kernels.cuh"

using namespace struphy_cuda;

/**
 * Fill the box array from the box row of the markers, as in fill_boxes_kernels.fill_boxes.
 *
 * One launch does one step, as one pyccel call: every step needs the complete result of the one before, and there is no
 * barrier across blocks inside a launch. One thread per marker or per box, whichever are more (n_threads =
 * max(n_markers, n_boxes + 1)):
 *
 * - step 0: zero the count of box i
 * - step 1: count marker i (atomic addition, atomic maximum)
 * - step 2: empty box i and zero its count, if the boxes fit
 * - step 3: insert marker i into its box (atomic minimum, see assign_particles_to_boxes), if the boxes fit
 *
 * Work as box_particles. The arrays are the same as in pyccel after every step.
 *
 * @param markers Marker buffer (n_cols x n_markers, one column per marker) with the box number in row box_index.
 * @param holes Hole mask (n_markers); holes are skipped.
 * @param boxes Box array (one row per box, the last one for particles outside of the boxes): the markers in each box,
 * ascending, then -1. Untouched if a box holds as many particles as there are columns, or more.
 * @param next_index Number of particles per box (one entry per row of boxes).
 * @param max_in_box Largest number of particles in a box (one entry).
 * @param box_index Row of the box number, counted from the end (negative).
 * @param step The step, 0 to 3.
 */
extern "C" __global__ void fill_boxes(Array2D<double> markers, Array1D<bool> holes, Array2D<long long> boxes,
                                      Array1D<long long> next_index, Array1D<long long> max_in_box, int box_index,
                                      int step) {
    // CUDA-only: marker or box of this thread
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (step == 0) {
        sorting_kernels::reset_box_counts(i, next_index, max_in_box);
    } else if (step == 1) {
        sorting_kernels::count_particles_in_boxes(i, markers, holes, next_index, max_in_box, box_index);
    } else if (max_in_box(0) < boxes.shape[1]) {
        if (step == 2) {
            sorting_kernels::clear_boxes(i, boxes, next_index);
        } else if (step == 3) {
            sorting_kernels::assign_particles_to_boxes(i, markers, holes, boxes, next_index, box_index);
        }
    }
}
