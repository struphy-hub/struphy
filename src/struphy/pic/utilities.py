import cunumpy as xp

from struphy.feec.utilities import get_quad_grids
from struphy.pic.diagnostics.kernels.canonical_kinetic_particles import canonical_kinetic_particles
from struphy.pic.diagnostics.kernels.thermal_energy import thermal_energy


def get_kinetic_energy_particles(fe_coeffs, derham, domain, particles):
    """
    This function is for getting kinetic energy of the case when canonical momentum is used, rather than velocity

    Parameters
    ----------
        fe_coeffs : feectools.linalg.stencil.StencilVector or feectools.linalg.block.BlockVector
            FE coefficients of 1 form, i.e., vector potential.

        derham : struphy.feec.psydac_derham.Derham
            Discrete Derham complex.

        particles : struphy.pic.particles.Particles6D
            Particles object.
    """

    res = xp.zeros(1, dtype=float)  # the CUDA kernel adds to it
    canonical_kinetic_particles(
        res,
        particles.markers,
        derham.args_derham,
        domain.args_domain,
        fe_coeffs.blocks[0]._data,
        fe_coeffs.blocks[1]._data,
        fe_coeffs.blocks[2]._data,
        n_threads=particles.markers.shape[1],  # CUDA: one thread per marker (column)
    )

    return res


def get_electron_thermal_energy(density_0_form, derham, domain, nel1, nel2, nel3, nqs1, nqs2, nqs3):
    """
    This function is for getting kinetic energy of the case when canonical momentum is used, rather than velocity

    Parameters
    ----------
        density_0_form : feectools.linalg.stencil.StencilVector
            values of density at quadrature points, 3-form.

        derham : struphy.feec.psydac_derham.Derham
            Discrete Derham complex.
    """

    quad_grids = [
        quad_grid[nquad] for quad_grid, nquad in zip(get_quad_grids(derham.V0fem, derham.nquads), derham.nquads)
    ]

    res = xp.zeros(1, dtype=float)  # the CUDA kernel adds to it
    thermal_energy(
        res,
        density_0_form._operators[0].matrix._data,
        derham.V0fem.coeff_space.pads[0],
        derham.V0fem.coeff_space.pads[1],
        derham.V0fem.coeff_space.pads[2],
        nel1,
        nel2,
        nel3,
        nqs1,
        nqs2,
        nqs3,
        xp.asarray(quad_grids[0].weights),
        xp.asarray(quad_grids[1].weights),
        xp.asarray(quad_grids[2].weights),
        xp.asarray(quad_grids[0].points),
        xp.asarray(quad_grids[1].points),
        xp.asarray(quad_grids[2].points),
        domain.args_domain,
    )

    return res
