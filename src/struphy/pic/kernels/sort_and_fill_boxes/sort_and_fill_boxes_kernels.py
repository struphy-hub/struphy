"""Sort the boxed particles and rebuild the box array, see :meth:`~struphy.pic.base.Particles.do_sort`."""

# module import (not names): the module may still be an older compiled version until `struphy compile` runs
import struphy.pic.sorting_kernels as sorting_kernels


def sort_and_fill_boxes(
    markers: "float[:,:]",
    holes: "bool[:]",
    boxes: "int[:,:]",
    next_index: "int[:]",
    cumul_next_index: "int[:]",
    sources: "int[:]",
    sorted_row: "float[:]",
    box_index: "int",
    step: "int",
):
    """Reorder the markers (columns) by box, then update ``holes`` and rebuild ``boxes`` for the new order, so that the box
    array stays valid after the sort.

    One call does one step (one launch on the GPU); call it with ``step = 0, ..., n_cols + 4``, where
    ``n_cols = markers.shape[0]``:

    * 0: initialize ``sources``
    * 1: find the sorted order (:func:`~struphy.pic.sorting_kernels.find_sources`)
    * 2 to n_cols + 2: reorder the markers row by row (:func:`~struphy.pic.sorting_kernels.reorder_row`)
    * n_cols + 3: find the holes, empty the box array and zero the counts
    * n_cols + 4: fill the box array and count again

    ``next_index`` must hold the number of particles per box, as left by ``box_particles`` or ``fill_boxes``.
    ``sources`` and ``sorted_row`` are scratch buffers with one entry per marker (column); after the sort, column ``p``
    of the markers is the former column ``sources[p]``.
    """
    sorting_kernels.sort_and_fill_boxes_step(
        markers,
        holes,
        boxes,
        next_index,
        cumul_next_index,
        sources,
        sorted_row,
        box_index,
        step,
    )
