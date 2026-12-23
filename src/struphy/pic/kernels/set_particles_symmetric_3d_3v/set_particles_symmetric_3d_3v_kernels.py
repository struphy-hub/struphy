"""Symmetric marker loading in 3d position and 3d velocity space."""

from numpy import shape, zeros
from pyccel.decorators import stack_array


@stack_array("e", "v")
def set_particles_symmetric_3d_3v(numbers: "float[:,:]", markers: "float[:,:]"):
    e = zeros(3, dtype=float)
    v = zeros(3, dtype=float)

    np = 64 * shape(numbers)[0]

    for i_part in range(np):
        ip = i_part % 64

        if ip == 0:
            e[:] = numbers[int(i_part / 64), 0:3]
            v[:] = numbers[int(i_part / 64), 3:6]

        elif ip % 32 == 0:
            v[2] = 1 - v[2]

        elif ip % 16 == 0:
            v[1] = 1 - v[1]

        elif ip % 8 == 0:
            v[0] = 1 - v[0]

        elif ip % 4 == 0:
            e[2] = 1 - e[2]

        elif ip % 2 == 0:
            e[1] = 1 - e[1]

        else:
            e[0] = 1 - e[0]

        markers[0:3, i_part] = e
        markers[3:6, i_part] = v
