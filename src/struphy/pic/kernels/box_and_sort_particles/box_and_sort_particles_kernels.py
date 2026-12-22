"""Assign boxes, sort by box and rebuild the box array, see :meth:`~struphy.pic.base.Particles.do_sort`."""

# module import (not names): the module may still be an older compiled version until `struphy compile` runs
import struphy.pic.sorting_kernels as sorting_kernels


def box_and_sort_particles(
    markers: "float[:,:]",
    holes: "bool[:]",
    nx: "int",
    ny: "int",
    nz: "int",
    domain_array: "float[:]",
    boxes: "int[:,:]",
    next_index: "int[:]",
    cumul_next_index: "int[:]",
    sources: "int[:]",
    sorted_row: "float[:]",
    max_in_box: "int[:]",
    box_index: "int",
    step: "int",
):
    """``box_particles`` followed by ``sort_and_fill_boxes``, without filling ``boxes`` in between: write the box of
    each particle into row ``box_index``, count the particles per box, reorder the markers (columns) by box, then
    update ``holes`` and fill ``boxes`` for the sorted markers.

    One call does one step (one launch on the GPU); call it with ``step = 0, ..., n_cols + 6``, where
    ``n_cols = markers.shape[0]``:

    * 0: find the boxes, zero the counts
    * 1: count the particles per box
    * 2 to n_cols + 6: the steps 0 to n_cols + 4 of ``sort_and_fill_boxes``, if the boxes fit

    ``max_in_box[0]`` is the largest number of particles in a box; if it is ``>= boxes.shape[1]``, nothing is sorted,
    ``boxes`` is left untouched and the caller must raise.
    """
    if step == 0:
        sorting_kernels.assign_box_to_each_particle(markers, holes, nx, ny, nz, domain_array, box_index)
        sorting_kernels.reset_box_counts(next_index, max_in_box)
    elif step == 1:
        sorting_kernels.count_particles_in_boxes(markers, holes, next_index, max_in_box, box_index)
    elif max_in_box[0] < boxes.shape[1]:
        sorting_kernels.sort_and_fill_boxes_step(
            markers,
            holes,
            boxes,
            next_index,
            cumul_next_index,
            sources,
            sorted_row,
            box_index,
            step - 2,
        )
