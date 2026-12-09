"""The stage-wise interface of :class:`~struphy.pic.pushing.pusher.Pusher` (``start_push``, ``push_stage``,
``finish_push``) gives the same push as ``__call__``."""

import numpy as np
import pytest


def _rk4_pusher(seed=1234):
    """Pusher of push_eta_stage (RK4) on 200 markers in a Cuboid."""
    from maybempi import MPI

    from struphy import LoadingParameters
    from struphy.geometry.domains import Cuboid
    from struphy.ode.utils import ButcherTableau
    from struphy.pic.particles import Particles6D
    from struphy.pic.pushing.kernels.push_eta_stage import push_eta_stage
    from struphy.pic.pushing.pusher import Pusher

    domain = Cuboid()
    loading_params = LoadingParameters(Np=200, seed=seed, moments=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0), spatial="uniform")
    particles = Particles6D(comm_world=MPI.COMM_WORLD, loading_params=loading_params, domain=domain)
    particles.draw_markers()
    butcher = ButcherTableau("rk4")
    pusher = Pusher(
        particles,
        push_eta_stage,
        (butcher.a_stage, butcher.b, butcher.c, butcher.n_stages),
        domain.args_domain,
        pushes_eta=True,
        alpha_in_kernel=1.0,
        n_stages=butcher.n_stages,
        local_eval_only=True,
    )
    return pusher, particles


@pytest.mark.mpi_skip
def test_stagewise_push_equals_call():
    pusher_a, particles_a = _rk4_pusher()
    pusher_b, particles_b = _rk4_pusher()
    np.testing.assert_array_equal(particles_a.markers, particles_b.markers)

    dt = 0.05
    for _ in range(3):
        pusher_a(dt)
        pusher_b.start_push()
        for stage in range(pusher_b.n_stages):
            pusher_b.push_stage(dt, stage)
        pusher_b.finish_push()

    valid = particles_a.valid_mks
    np.testing.assert_array_equal(particles_a.markers[:, valid], particles_b.markers[:, valid])
    # the markers moved
    assert not np.allclose(particles_a.markers[:3, valid], particles_a.markers[particles_a.first_pusher_idx, valid])
