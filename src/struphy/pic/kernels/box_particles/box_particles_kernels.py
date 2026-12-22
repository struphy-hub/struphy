"""Assign the box to each particle and fill the box array, see :meth:`~struphy.pic.base.Particles.put_particles_in_boxes`."""

# module import (not names): the module may still be an older compiled version until `struphy compile` runs
import struphy.pic.sorting_kernels as sorting_kernels


def box_particles(
    markers: "float[:,:]",
    holes: "bool[:]",
    nx: "int",
    ny: "int",
    nz: "int",
    domain_array: "float[:]",
    boxes: "int[:,:]",
    next_index: "int[:]",
    max_in_box: "int[:]",
    box_index: "int",
    step: "int",
):
    """Write the box of each particle into row ``box_index`` of the markers, count the particles per box into
    ``next_index`` and, if every box fits into a row of ``boxes`` (the last column stays -1 as terminator), write the
    particle indices into ``boxes``.

    One call does one step (one launch on the GPU); call it with ``step = 0, ..., 3``:

    * 0: find the boxes, zero the counts
    * 1: count the particles per box
    * 2: empty the box array and zero the counts, if the boxes fit
    * 3: fill the box array and count again, if the boxes fit

    ``max_in_box[0]`` is the largest number of particles in a box; if it is ``>= boxes.shape[1]``, ``boxes`` is left
    untouched and the caller must raise.
    """
    if step == 0:
        sorting_kernels.assign_box_to_each_particle(markers, holes, nx, ny, nz, domain_array, box_index)
        sorting_kernels.reset_box_counts(next_index, max_in_box)
    elif step == 1:
        sorting_kernels.count_particles_in_boxes(markers, holes, next_index, max_in_box, box_index)
    elif max_in_box[0] < boxes.shape[1]:
        if step == 2:
            sorting_kernels.clear_boxes(boxes, next_index)
        elif step == 3:
            sorting_kernels.assign_particles_to_boxes(markers, holes, boxes, next_index, box_index)
