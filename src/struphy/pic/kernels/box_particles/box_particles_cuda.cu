#include "struphy/pic/sorting_kernels.cuh"

using namespace struphy_cuda;

/**
 * Assign the box to each particle and fill the box array, as in box_particles_kernels.box_particles.
 *
 * One launch does one step, as one pyccel call: every step needs the complete result of the one before, and there is no
 * barrier across blocks inside a launch. One thread per marker or per box, whichever are more (n_threads =
 * max(n_markers, n_boxes + 1)); every step uses the thread index for one or both of them:
 *
 * - step 0: find the box of marker i; zero the count of box i
 * - step 1: count marker i (atomic addition, atomic maximum)
 * - step 2: empty box i and zero its count, if the boxes fit
 * - step 3: insert marker i into its box (atomic minimum, see assign_particles_to_boxes), if the boxes fit
 *
 * Work O(n_markers) for the steps 0 and 1, O(size of boxes) for step 2 and O(sum of n^2 / 2 over the boxes, with n
 * particles in a box) for step 3. The arrays are the same as in pyccel after every step.
 *
 * @param markers Marker buffer (n_cols x n_markers, one column per marker); the box goes to row box_index.
 * @param holes Hole mask (n_markers); holes get the last box number and are not counted.
 * @param nx, ny, nz Number of boxes in each direction, without the ghost boxes.
 * @param domain_array Domain of this process (left end, right end, number of cells per direction).
 * @param boxes Box array ((nx + 2) (ny + 2) (nz + 2) + 1 rows): the markers in each box, ascending, then -1. Untouched
 * if a box holds as many particles as there are columns, or more.
 * @param next_index Number of particles per box (one entry per row of boxes).
 * @param max_in_box Largest number of particles in a box (one entry).
 * @param box_index Row of the box number, counted from the end (negative).
 * @param step The step, 0 to 3.
 */
extern "C" __global__ void box_particles(Array2D<double> markers, Array1D<bool> holes, int nx, int ny, int nz,
                                         Array1D<double> domain_array, Array2D<long long> boxes,
                                         Array1D<long long> next_index, Array1D<long long> max_in_box, int box_index,
                                         int step) {
    // CUDA-only: marker or box of this thread
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (step == 0) {
        sorting_kernels::assign_box_to_each_particle(i, markers, holes, nx, ny, nz, domain_array, box_index);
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
