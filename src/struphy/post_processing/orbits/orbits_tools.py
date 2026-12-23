import logging
import os
import shutil

import cunumpy as xp
import h5py
import yaml

from struphy.post_processing.orbits.kernels.calculate_guiding_center_from_6d import calculate_guiding_center_from_6d
from struphy.utils.progress import tqdm

logger = logging.getLogger("struphy")


def post_process_orbit_guiding_center(domain, equil, path_kinetics_species, species):
    """
    Computes the Cartesian guiding center from saved full-orbit marker orbits (Particles6D) and writes them to a .npy files and to .txt files.

    * ``.npy`` files :

      ===== ===== =============== ========== ====== ============ ======
      index | 0 | | 1 | 2 | | 3 |     4        5         6          7
      ===== ===== =============== ========== ====== ============ ======
      value  ID    guiding_center v_parallel v_perp magn. moment weight
      ===== ===== =============== ========== ====== ============ ======

    * ``.txt`` files :

      ===== ===== =============
      index | 0 | | 1 | 2 | 3 |
      ===== ===== =============
      value  ID   guiding_center
      ===== ===== =============

    ``.txt`` file can be imported to e.g. Paraview, see `Tutorial 08 - Kinetic data <file:///home/spossann/git_repos/struphy/doc/_build/html/tutorials/tutorial_08_struphy_data_pproc.html#Kinetic-data>`_ for details..

    Parameters
    ----------
    domain : Domain
        Domain of the simulation, for the markers' logical coordinates.

    equil : FluidEquilibriumWithB
        Equilibrium of the simulation, for the magnetic field at the markers.

    path_kinetics_species : str
        Absolute path of where to store the .txt files. Will be saved in path_kinetics_species/guiding_center.

    species : str
        Name of the species for which the post processing should be performed.
    """

    assert equil is not None, "Guiding centers need an equilibrium with a magnetic field."

    # path for orbit data
    path_orbits = os.path.join(path_kinetics_species, "orbits")

    # check .npy files generated from post_process_markers
    npy_files_list = [
        file
        for file in os.listdir(
            path_orbits,
        )
        if file.endswith(".npy")
    ]
    pproc_nt = len(npy_files_list)
    n_markers = xp.load(os.path.join(path_orbits, npy_files_list[0])).shape[0]

    # re-ordering npy_files
    npy_files_list = sorted(npy_files_list)

    # make directorry
    path_gc = os.path.join(path_kinetics_species, "guiding_center")

    try:
        os.mkdir(path_gc)
    except:
        shutil.rmtree(path_gc)
        os.mkdir(path_gc)

    # temporary marker array, with the columns saved by post_process_markers (orbit quantities, marker ID last)
    n_cols = xp.load(os.path.join(path_orbits, npy_files_list[0])).shape[1]
    temp = xp.empty((n_markers, n_cols), dtype=float)
    etas = xp.empty((n_markers, 3), dtype=float)
    B_cart = xp.empty((n_markers, 3), dtype=float)
    lost_particles_mask = xp.empty(n_markers, dtype=bool)

    logger.info("Evaluation of guiding center for " + str(species))

    # loop over time grid
    for n in tqdm(range(pproc_nt)):
        # clear buffer
        B_cart[:, :] = 0
        etas[:, :] = 0

        # path for numpy array and text file for this time step
        file_npy = os.path.join(path_gc, npy_files_list[n])
        file_txt = os.path.join(path_gc, npy_files_list[n][:-4] + ".txt")

        # call .npy file (marker ID is already in the last column)
        temp[:, :] = xp.load(os.path.join(path_orbits, npy_files_list[n]))

        # sorting out lost particles
        lost_particles_mask = xp.all(temp[:, :-1] == 0, axis=1)

        # domain inverse map
        etas[~lost_particles_mask, :] = domain.inverse_map(
            *temp[~lost_particles_mask, :3].T,
            change_out_order=True,
        )

        # eval cartesian magnetic filed at marker positions
        B_cart[~lost_particles_mask, :] = equil.b_cart(etas[~lost_particles_mask].T)[0].T

        # calculate guiding center positions
        calculate_guiding_center_from_6d(temp, B_cart)

        # move ids to first column and save
        temp = xp.roll(temp, 1, axis=1)

        xp.save(file_npy, temp)
        xp.savetxt(file_txt, temp[:, :4], fmt="%12.6f", delimiter=", ")


def post_process_orbit_classification(path_kinetics_species, species):
    """
    Classify guiding center orbits as "passing", "trapped" or "lost".

    Classification data (0 for "passing", 1 for "trapped" and -1 for "lost") is added at the last column(8)
    of .npy files in a directory "kinetic_data/<name_of_species>/guiding_center/".

    ``.npy`` files :

    ===== ===== =============== ========== ====== ============ ====== ==============
    index | 0 | | 1 | 2 | | 3 |     4        5         6          7          8
    ===== ===== =============== ========== ====== ============ ====== ==============
    value  ID    guiding_center v_parallel v_perp magn. moment weight classification
    ===== ===== =============== ========== ====== ============ ====== ==============

    Parameters
    ----------
    path_kinetics_species : str
        Absolute path of where to store the .txt files. Will be saved in path_kinetics_species/guiding_center.

    species : str
        Name of the species for which the post processing should be performed.

    kind : str
        Name of the kinetic kind (Particles6D, Particles5D, Particles5Dvperp or Particles3D).
    """

    # check whether there is guiding center orbits data or not. If there is not, do the 'post_process_orbit_guiding_center'.
    path_gc = os.path.join(path_kinetics_species, "guiding_center")

    # check .npy files generated from post_process_markers
    npy_files_list = [
        file
        for file in os.listdir(
            path_gc,
        )
        if file.endswith(".npy")
    ]
    pproc_nt = len(npy_files_list)
    n_markers = xp.load(os.path.join(path_gc, npy_files_list[0])).shape[0]

    # re-ordering npy_files
    npy_files_list = sorted(npy_files_list)

    # temporary marker array, with the columns saved by post_process_orbit_guiding_center plus classification
    n_cols = xp.load(os.path.join(path_gc, npy_files_list[0])).shape[1]
    temp = xp.empty((n_markers, n_cols + 1), dtype=float)
    v_parallel = xp.empty(n_markers, dtype=float)
    trapped_particle_mask = xp.empty(n_markers, dtype=bool)
    lost_particle_mask = xp.empty(n_markers, dtype=bool)

    logger.info("Classifying guiding center orbits for " + str(species))

    # loop over time grid
    for n in tqdm(range(pproc_nt)):
        # clear buffer
        temp[:, :] = 0

        # load .npy files
        file_npy = os.path.join(path_gc, npy_files_list[n])
        temp[:, :-1] = xp.load(file_npy)

        # initial time step
        if n == 0:
            v_init = temp[:, 4].copy()
            xp.save(file_npy, temp)
            continue

        # synchronizing with former time step
        temp[:, -1] = xp.load(
            os.path.join(
                path_gc,
                npy_files_list[n - 1],
            ),
        )[:, -1]

        # call parallel velocity data from .npy file
        v_parallel = xp.load(os.path.join(path_gc, npy_files_list[n]))[:, 4]

        # sorting out lost particles
        lost_particle_mask = xp.all(temp[:, 1:-1] == 0, axis=1)

        # check reverse of parallel velocity
        trapped_particle_mask[:] = False
        v_parallel *= v_init
        trapped_particle_mask = v_parallel < 0

        # assign "1" at the last index of trapped particles
        temp[trapped_particle_mask, -1] = 1

        # assign "-1" at the last index of lost particles
        temp[lost_particle_mask, -1] = -1

        xp.save(file_npy, temp)
