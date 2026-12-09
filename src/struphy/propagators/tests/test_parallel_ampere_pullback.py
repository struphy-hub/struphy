"""Tests of :class:`~struphy.propagators.parallel_ampere_pullback.ParallelAmperePullback` and of the split scheme of
:class:`~struphy.models.DriftKineticElectromagneticTwoSpecies` in a cold ion-electron slab (mass ratio 25).

Run on several processes with::

    mpirun -n 4 python -m pytest -p no:xdist --with-mpi src/struphy/propagators/tests/test_parallel_ampere_pullback.py
"""

import numpy as np

from struphy.propagators.tests.test_ideal_ohm_apar import MASS_RATIO, split_model


def _total_energy(model):
    energy = model._compute_en_phi() + model._compute_en_A()
    for species, factor in ((model.kinetic_ions, 1.0), (model.kinetic_electrons, 1.0 / MASS_RATIO)):
        particles = species.var.particles
        markers = particles.markers[:, particles.valid_mks]
        local = factor * 0.5 * np.sum(markers[particles.index["weights"]] * markers[3] ** 2)
        comm = particles.mpi_comm
        if comm is not None and comm.Get_size() > 1:
            local = comm.allreduce(local)
        energy += local
    return energy


def test_pullback_and_energy():
    """After the pullback a new solve of the parallel Ampère law leaves A^h much smaller than A^s (the pullback moved
    it into A^s and into the marker velocities consistently), and the split scheme conserves the total energy up to
    the first-order time discretization."""
    model = split_model(kappa=6.0, alpha_par=1.0)
    props = model.propagators
    names = list(vars(props))
    energy_0 = _total_energy(model)
    dt = 0.05
    for _ in range(20):
        for name in names:
            getattr(props, name)(dt)

    ampere = props.ampere
    a_s = model.em_fields.a_par.spline.vector
    norm_s = np.sqrt(a_s.inner(ampere.mass_ops.M0.dot(a_s)))
    assert norm_s > 0.0
    a_h = ampere._ampere.solve(a_s, out=a_s.space.zeros())
    norm_h = np.sqrt(a_h.inner(ampere.mass_ops.M0.dot(a_h)))
    assert norm_h < 1e-2 * norm_s, (norm_h, norm_s)

    assert abs(_total_energy(model) / energy_0 - 1.0) < 2e-2
