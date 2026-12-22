from numpy import floor


def flatten_index(
    n1: "int",
    n2: "int",
    n3: "int",
    nx: "int",
    ny: "int",
    nz: "int",
    algo_in: "str" = None,
):
    """Find the global index of a box based on its index in all 3 direction.
    At the moment this is simply sorted according to x then y then z but in the future
    more evolved indexing could be implemented.
    """
    if algo_in is None:
        algo = "fortran_ordering"
    else:
        algo = algo_in

    if algo == "fortran_ordering":
        n_glob = n1 + n2 * (nx + 2) + n3 * (nx + 2) * (ny + 2)
    elif algo == "c_ordering":
        n_glob = n3 + n2 * (nz + 2) + n1 * (nz + 2) * (ny + 2)
    else:
        n_glob = -99
        print(algo, "is not implemented, n_glob set to -99 !!!")

    return n_glob


def unflatten_index(
    n_glob: "int",
    nx: "int",
    ny: "int",
    nz: "int",
    algo_in: "str" = None,
):
    """Find the multi-index (i, j, k) of a box based on its global flattened index.
    At the moment this is simply sorted according to x then y then z but in the future
    more evolved indexing could be implemented.
    """
    if algo_in is None:
        algo = "fortran_ordering"
    else:
        algo = algo_in

    if algo == "fortran_ordering":
        n3 = n_glob // ((nx + 2) * (ny + 2))
        rest = n_glob - n3 * (nx + 2) * (ny + 2)
        n2 = rest // (nx + 2)
        n1 = rest - n2 * (nx + 2)
    elif algo == "c_ordering":
        n1 = n_glob // ((nz + 2) * (ny + 2))
        rest = n_glob - n1 * (nz + 2) * (ny + 2)
        n2 = rest // (nz + 2)
        n3 = rest - n2 * (nz + 2)
    else:
        n1 = -99
        n2 = -99
        n3 = -99
        print(algo, "is not implemented, n1, n2 and n3 set to -99 !!!")

    return n1, n2, n3


def find_box(
    eta1: float,
    eta2: float,
    eta3: float,
    nx: "int",
    ny: "int",
    nz: "int",
    domain_array: "float[:]",
):
    """Return the number of the box in which the point (eta1, eta2, eta3) is located,
    or -1 if the point is not on the process.

    Parameters
    ----------
    eta1, eta2, eta3 : array
        Logical evaluation points.

    nx, ny, nz : int
        Number of boxes in each dimension, per mpi process.

    domain_array : array
        Information of the domain on the current mpi process.
    """
    # offset if point is on left boundary
    if eta1 == domain_array[0]:
        eta1 += 1e-8
    if eta2 == domain_array[3]:
        eta2 += 1e-8
    if eta3 == domain_array[6]:
        eta3 += 1e-8

    # offset if point is on right boundary
    if eta1 == domain_array[1]:
        eta1 -= 1e-8
    if eta2 == domain_array[4]:
        eta2 -= 1e-8
    if eta3 == domain_array[7]:
        eta3 -= 1e-8

    # Leave some room before and after the end of the domain for the box coming from neighbouring processes
    x_l = domain_array[0] - (domain_array[1] - domain_array[0]) / nx
    x_r = domain_array[1] + (domain_array[1] - domain_array[0]) / nx
    y_l = domain_array[3] - (domain_array[4] - domain_array[3]) / ny
    y_r = domain_array[4] + (domain_array[4] - domain_array[3]) / ny
    z_l = domain_array[6] - (domain_array[7] - domain_array[6]) / nz
    z_r = domain_array[7] + (domain_array[7] - domain_array[6]) / nz

    if eta1 < x_l or eta1 > x_r or eta2 < y_l or eta2 > y_r or eta3 < z_l or eta3 > z_r:
        return -1
    n1 = int(floor((eta1 - x_l) / (x_r - x_l) * (nx + 2)))
    n2 = int(floor((eta2 - y_l) / (y_r - y_l) * (ny + 2)))
    n3 = int(floor((eta3 - z_l) / (z_r - z_l) * (nz + 2)))

    return flatten_index(n1, n2, n3, nx, ny, nz)


def reset_box_counts(next_index: "int[:]", max_in_box: "int[:]"):
    """Zero the number of particles per box and the largest number, before :func:`count_particles_in_boxes`."""
    next_index[:] = 0
    max_in_box[0] = 0


def assign_box_to_each_particle(
    markers: "float[:,:]",
    holes: "bool[:]",
    nx: "int",
    ny: "int",
    nz: "int",
    domain_array: "float[:]",
    box_index: "int",
):
    """Assign the right box to each particle, written into row ``box_index`` (counted from the end) of the marker
    array. Holes and particles outside of the boxes get the box number ``(nx + 2) * (ny + 2) * (nz + 2)``."""
    l = markers.shape[0]
    for p in range(markers.shape[1]):
        if holes[p]:
            n_box = (nx + 2) * (ny + 2) * (nz + 2)
        else:
            a = find_box(
                markers[0, p],
                markers[1, p],
                markers[2, p],
                nx,
                ny,
                nz,
                domain_array,
            )
            if a >= (nx + 2) * (ny + 2) * (nz + 2) or a < 0:
                n_box = (nx + 2) * (ny + 2) * (nz + 2)
            else:
                n_box = a
        b = float(n_box)
        markers[l + box_index, p] = b


def count_particles_in_boxes(
    markers: "float[:,:]",
    holes: "bool[:]",
    next_index: "int[:]",
    max_in_box: "int[:]",
    box_index: "int",
):
    """Count the particles in each box (box number in row ``box_index``) into ``next_index`` and write the largest
    count into ``max_in_box[0]``; both must be zero before (:func:`reset_box_counts`)."""
    l = markers.shape[0]
    for p in range(markers.shape[1]):
        if not holes[p]:
            a = int(markers[l + box_index, p])
            next_index[a] += 1
            if next_index[a] > max_in_box[0]:
                max_in_box[0] = next_index[a]


def clear_boxes(boxes: "int[:,:]", next_index: "int[:]"):
    """Empty the box array, before :func:`assign_particles_to_boxes`."""
    boxes[:, :] = -1
    next_index[:] = 0


def assign_particles_to_boxes(
    markers: "float[:,:]",
    holes: "bool[:]",
    boxes: "int[:,:]",
    next_index: "int[:]",
    box_index: "int",
):
    """Write the particle indices into the empty box array (:func:`clear_boxes`), in ascending order in each box, and
    count them in ``next_index``."""
    l = markers.shape[0]
    for p in range(markers.shape[1]):
        if not holes[p]:
            a = int(markers[l + box_index, p])
            boxes[a, next_index[a]] = p
            next_index[a] += 1


def initialize_sources(sources: "int[:]"):
    """Every marker (column) stays where it is, before :func:`find_sources`."""
    for p in range(sources.shape[0]):
        sources[p] = p


def find_sources(
    markers: "float[:,:]",
    sources: "int[:]",
    next_index: "int[:]",
    cumul_next_index: "int[:]",
    box_index: "int",
):
    """Find the order of the markers sorted by box: column ``p`` of the sorted markers is column ``sources[p]`` of
    ``markers``, which are not changed.

    Every box gets a range of columns. Starting from the first column that is not yet filled, the marker there goes to
    the next free column of its box, the marker found there to the next free column of *its* box, and so on until the
    first column is filled (the order of an in-place cycle sort: deterministic, but not stable). Holes and particles
    outside of the boxes have the last box number and go to the end.

    Parameters
    ----------
    sources : array
        Output, as initialized by :func:`initialize_sources`.

    next_index : array
        Number of particles per box.

    cumul_next_index : array
        Output: first column of each box, and the number of particles in all boxes in the last entry.
    """
    l = markers.shape[0]
    n_boxes = next_index.shape[0]

    # during the search: next free column of each box
    c = 0
    for box in range(n_boxes):
        cumul_next_index[box] = c
        c += next_index[box]
    cumul_next_index[n_boxes] = c

    box_end = 0
    for box in range(n_boxes):
        box_end += next_index[box]
        while cumul_next_index[box] < box_end:
            loc_i = cumul_next_index[box]
            source = loc_i
            swap_i = -1
            while swap_i != loc_i:
                box_i = int(markers[l + box_index, source])
                swap_i = cumul_next_index[box_i]
                cumul_next_index[box_i] += 1
                sources[swap_i] = source
                # the marker that was in this column must move next
                source = swap_i

    # back to the first column of each box
    c = 0
    for box in range(n_boxes):
        cumul_next_index[box] = c
        c += next_index[box]


def reorder_row(
    markers: "float[:,:]",
    sources: "int[:]",
    sorted_row: "float[:]",
    row: "int",
):
    """Reorder one row of the markers after the other, for ``row = 0, ..., markers.shape[0]``: write the sorted row
    ``row - 1``, held in ``sorted_row``, back to the markers, and gather row ``row`` into ``sorted_row``."""
    if row > 0:
        for p in range(markers.shape[1]):
            markers[row - 1, p] = sorted_row[p]
    if row < markers.shape[0]:
        for p in range(markers.shape[1]):
            sorted_row[p] = markers[row, sources[p]]


def find_holes(markers: "float[:,:]", holes: "bool[:]"):
    """Mark the empty columns of the marker array (``markers[0] == -1``), as ``Particles.update_holes``."""
    for p in range(markers.shape[1]):
        holes[p] = markers[0, p] == -1.0


def sort_and_fill_boxes_step(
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
    """Step ``step`` of ``sort_and_fill_boxes``, see there."""
    n_cols = markers.shape[0]
    if step == 0:
        initialize_sources(sources)
    elif step == 1:
        find_sources(markers, sources, next_index, cumul_next_index, box_index)
    elif step < n_cols + 3:
        reorder_row(markers, sources, sorted_row, step - 2)
    elif step == n_cols + 3:
        find_holes(markers, holes)
        clear_boxes(boxes, next_index)
    elif step == n_cols + 4:
        # the number of particles per box is unchanged, so they still fit into the box array
        assign_particles_to_boxes(markers, holes, boxes, next_index, box_index)
