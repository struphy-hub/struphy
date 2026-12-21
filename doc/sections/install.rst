.. _install:

Installation
============

.. _require:

Prerequisites
-------------

**Basics:** 

- Python >=3.10 
- C or Fortran compiler like gcc, gfortran
- Linear algebra packages BLAS and LAPACK

**For parallel runs:**

- An MPI library like open-mpi, mpich
- OpenMP

.. _sample_envs:

Sample environments
-------------------

Some Linux/MacOS environments on which Struphy is continuously tested are:

.. tab-set::

    .. tab-item:: Ubuntu

        .. code-block::

            apt update -y
            apt install -y python3-pip 
            apt install -y python3-venv 
            apt install -y gfortran gcc 
            apt install -y liblapack-dev libopenmpi-dev 
            apt install -y libblas-dev openmpi-bin 
            apt install -y libomp-dev libomp5 
            apt install -y git
            apt install -y pandoc
            apt install -y libosmesa6 libosmesa6-dev libegl-mesa0

    .. tab-item:: OpenSuse

        .. code-block::

            zypper refresh
            zypper install -y python311 python311-devel
            zypper install -y python311-pip python3-virtualenv
            zypper install -y gcc-fortran gcc 
            zypper install -y lapack-devel openmpi-devel 
            zypper install -y blas-devel openmpi 
            zypper install -y libgomp1 
            zypper install -y git 
            zypper install -y pandoc 
            zypper install -y vim 
            zypper install -y make

    .. tab-item:: AlmaLinux

        .. code-block::

            - yum install -y wget yum-utils make openssl-devel bzip2-devel libffi-devel zlib-devel
            - yum update -y 
            - yum clean all 
            - yum install -y gcc 
            - yum install -y gfortran  
            - yum install -y openmpi openmpi-devel  
            - yum install -y libgomp 
            - yum install -y git 
            - yum install -y environment-modules 
            - yum install -y sqlite-devel
            - wget https://www.python.org/ftp/python/3.10.14/Python-3.10.14.tgz 
            - tar xzf Python-3.10.14.tgz 
            - cd Python-3.10.14 
            - ./configure --with-system-ffi --with-computed-gotos --enable-loadable-sqlite-extensions 
            - make -j ${nproc} 
            - make altinstall 
            - cd ..
            - export PATH="/usr/lib64/openmpi/bin:$PATH"
            - mv /usr/local/lib/libpython3.10.a libpython3.10.a.bak

    .. tab-item:: Fedora-CentOS-RHEL

        .. code-block::

            dnf install -y wget yum-utils make openssl-devel bzip2-devel libffi-devel zlib-devel
            dnf update -y  
            dnf install -y gcc
            dnf install -y gfortran  
            dnf install -y blas-devel lapack-devel  
            dnf install -y openmpi openmpi-devel 
            dnf install -y libgomp 
            dnf install -y git 
            dnf install -y environment-modules 
            dnf install -y python3-mpi4py-openmpi 
            dnf install -y pandoc
            dnf install -y sqlite-devel
            wget https://www.python.org/ftp/python/3.10.14/Python-3.10.14.tgz 
            tar xzf Python-3.10.14.tgz 
            cd Python-3.10.14 
            ./configure --with-system-ffi --with-computed-gotos --enable-loadable-sqlite-extensions 
            make -j ${nproc} 
            make altinstall 
            cd .. 
            mv /usr/local/lib/libpython3.10.a libpython3.10.a.bak
            module load mpi/openmpi-$(arch)

    .. tab-item:: MacOS

        .. code-block::

            brew update
            brew install python3
            brew install gcc
            brew install openblas
            brew install lapack
            brew install open-mpi
            brew install pkgconf
            brew install libomp
            brew install git
            brew install pandoc
            brew install hdf5
            brew install netcdf-fortran
            brew install cmake
            export "FC=$(which gfortran)" # for gvec
            export "CC=$(which gcc)" >> # for gvec
            export "CXX=$(which g++)" >> # for gvec

On **Windows systems** we recommend the use of a virtual machine, for instance the :ref:`multipass`.


**Interfaces to physics codes:**

- Check the requirements for `GVEC <https://gvec.readthedocs.io/v1.0/user/install.html#prerequisites>`_.


Virtual environment
-------------------

In order to not interfere with existing Python packages, 
it is highly recommended to install Struphy in a `virtual environment <https://pypi.org/project/virtualenv/>`_::

    python -m pip install -U virtualenv

Then::

    python -m venv struphy_env
    source struphy_env/bin/activate
    pip install -U pip


.. _install_modes:

Install and compile
-------------------

.. tab-set::

    .. tab-item:: base install

        .. code-block::

            pip install -U struphy
            struphy compile
            struphy -h

    .. tab-item:: more Physics

        .. code-block::

            pip install -U struphy[phys]
            struphy compile
            struphy -h

    .. tab-item:: with MPI

        .. code-block::

            pip install -U struphy[mpi]
            struphy compile
            struphy -h

    .. tab-item:: for developers

        .. code-block::

            git clone --recurse-submodules https://github.com/struphy-hub/struphy.git
            cd struphy
            pip install -e .[dev]
            struphy compile
            struphy -h

    .. tab-item:: all options

        .. code-block::

            git clone --recurse-submodules https://github.com/struphy-hub/struphy.git
            cd struphy
            pip install -e .[all]
            struphy compile
            struphy -h

Compiling the kernels can take several minutes. Independent kernels can be compiled in parallel with the ``-j`` (``--jobs``) option::

    struphy compile -j 4

This compiles at most 4 kernels at the same time; kernels that depend on each other are still compiled in the right order. The default is ``-j 1`` (one kernel after the other). Struphy does not choose the number of jobs by itself, so pick a number that suits your machine, for example ``struphy compile -j $(nproc)`` on a compute node. Avoid large values on shared login nodes, since compiling is memory-intensive. In the Python API the same option is available as ``Compiler(jobs=4)`` or ``Compiler().compile(jobs=4)``.

OpenMP threading can be enabled for the kernels with::

    struphy compile --openmp -j 4
    export OMP_NUM_THREADS=4

This also compiles the feectools kernels (stencil matrix-vector products,
transposes, inner products, axpy and DOF evaluation) with OpenMP. Changing between
OpenMP and serial compilation rebuilds the Struphy and feectools kernels even
when their source files have not changed. ``-j`` controls compiler processes;
``OMP_NUM_THREADS`` controls threads during simulation. With MPI, set the thread
count per rank to fit the cores allocated to that rank.

Particle accumulation uses array reductions, which require temporary output
arrays per thread. Account for this extra memory when choosing the thread count.
Large reductions may also require increasing the OpenMP worker stack, for
example ``export OMP_STACKSIZE=64M``, and the main-thread stack limit. The required
size depends on the grid, spline degree, and number of accumulated arrays.

To check threaded numerical results after compilation, developers can run::

    pytest -q src/struphy/pic/tests/test_openmp.py
    pytest -q --pyargs feectools.linalg.tests.test_openmp

These compare compiled execution with 1, 2, and 4 threads against serial reference
loops, including particle deposition, spline evaluation and the stencil operations
of feectools.

In case you encounter problems during install visit :ref:`trouble_shoot`.

.. _trouble_shoot:

Trouble shooting
----------------

Install problems
^^^^^^^^^^^^^^^^

* Make sure that you can ``pip install -U mpi4py``.
* `mpi4py>=4.1.0 provides binaries <https://github.com/mpi4py/mpi4py/releases/tag/4.1.0>`_ for common platforms. In case of "exotic" platforms you might try ``pip install -U mpi4py --no-binary mpi4py``
* In many cases installing ``apt install openmpi-devel`` solves a problem with missing headers.
* On Mac OS, you can try to install the command line tools (160 MB) ``xcode-select --install``.
* Struphy is not supported with Conda; however, in case you insist you might try::

    conda install mpich
    conda install gxx_linux-64

Compilation problems
^^^^^^^^^^^^^^^^^^^^

* If compilation fails, ``struphy compile --delete`` can help to clean up the environment.
* If a parallel compilation (``struphy compile -j N``) fails or runs out of memory, retry with fewer jobs or with the default ``-j 1``.
* If pyccel fails with ``Import target ... could not be found`` or ``Undefined function`` in a kernel file that
  no longer exists in the source, the installed package contains files of an older version. This can happen
  after a non-editable ``pip install .`` from a source checkout with an old ``build/`` folder, which older
  Struphy versions did not clean. Check with ``pip show -f struphy``, then reinstall from a clean source::

    rm -rf build src/*.egg-info
    pip uninstall -y struphy
    pip install .
    struphy compile -y

  Installs from PyPI, editable installs (``pip install -e .``) and ``pip install git+https://...`` are not affected.
* 
  It can happen that during ``struphy compile`` you encounter::

    A module that was compiled using NumPy 1.x cannot be run in
    NumPy 2.2.1 as it may crash. To support both 1.x and 2.x
    versions of NumPy, modules must be compiled with NumPy 2.0.
    Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.

  At the moment this error is resolved with::

    pip install numpy==1.26.4


.. _args:

Argument completion
-------------------

Struphy provides console argument completion through the package `argcomplete <https://github.com/kislyuk/argcomplete>`_.
In order to enable it, make sure to have `bash <https://www.cyberciti.biz/faq/add-bash-auto-completion-in-ubuntu-linux/>`_ 
or `zsh <https://dev.to/zeromeroz/setting-up-zsh-and-oh-my-zhs-with-autocomplete-plugins-1nml>`_ tab comlpetion enabled. 
After Struphy installation type::

    activate-global-python-argcomplete

and follow the instructions. For activation you need to restart your shell, for instance with ``exec bash``.


.. _docker_install:

Docker
------

You can run Struphy in a `docker container <https://www.docker.com/resources/what-container/>`_, 
encapsulated from your host machine.
The container is launched from an `image <https://docs.docker.com/get-started/overview/#docker-objects>`_ 
which you can download and run immediately, irrespective of your architecture and OS.


.. _user_install:

User install
^^^^^^^^^^^^

To use Struphy via docker, perform the following steps:

1. `Install Docker Desktop <https://docs.docker.com/desktop/>`_ and start it. 

.. tab-set::

    .. tab-item:: Linux

        If you do not want to preface the docker command with ``sudo``, you can 
        `create a Unix group <https://docs.docker.com/engine/install/linux-postinstall/>`_ 
        called ``docker`` and add your user to it.
        If you are uncomfortable with running `sudo`, you can `run docker in "rootless" mode <https://docs.docker.com/engine/security/rootless/>`_.

    .. tab-item:: MacOS

        It is recommended to read the `Mac OS permission requirements <https://docs.docker.com/desktop/mac/permission-requirements/>`_.
        (REMARK: older versions of Mac OS may require `older docker desktop versions <https://docs.docker.com/desktop/release-notes/#docker-desktop-471>`_.)

    .. tab-item:: Windows

        It is recommended to read the `Windows permission requirements <https://docs.docker.com/desktop/windows/permission-requirements/>`_

2. Pull one of the availabale images, for instance::

    docker pull spossann/ubuntu-for-struphy:main

3. Run the container::

    docker run -it --rm spossann/ubuntu-for-struphy:main

The option ``-i`` stands for interactive while ``-t`` gives you a terminal.

4. Install Struphy.


Important docker commands
^^^^^^^^^^^^^^^^^^^^^^^^^

* ``docker images`` shows the images available on your computer.
* ``docker run -d -t --name <container_name> IMAGE`` runs the container in the background (detached).
* ``docker exec <container_name> COMMAND`` gives a bash command to a detached container.
* ``docker stop <container_name>`` stops the container.
* ``docker ps -l`` lists all containers (also exited/stopped).
* ``docker restart <container_name>`` restarts the container in detached mode.
* ``docker attach <container_name>`` opens a terminal to a detached container.

.. _docker_devs:

Docker for devs
^^^^^^^^^^^^^^^

Docker is well-suited for developers on any kind of platform. 
In order to interact with Github you need to mirror your **private ssh key** into the container 
with the ``-v`` option. For a ``rsa`` key this is done with::

    docker run -it -v ~/.ssh/id_rsa:/root/.ssh/id_rsa ghcr.io/struphy-hub/struphy/ubuntu-with-reqs:latest

On OS other than Linux ``~/.ssh/id_rsa`` must be replaced with the path to the private rsa key.

You can now install Struphy from source (see above). An installation in **editable mode** (``pip install -e .``) can only be done
within a virtual environment.

In order to develop inside the container, we recommend to use `Visual Studio Code <https://code.visualstudio.com/>`_.
Once installed, you can click on **Extensions** (red circle below) and install the ``Dev Containers``
extension (green box). Now you will be able to edit container files in VScode by clicking on the green symbol
in the bottom-left corner (yellow circle). Choose ``Attach to a running container ...`` and select 
the container in which you want to edit. By doing ``File - Open Folder...`` you are able to
open any folder from the container.

We recommend to install the following VScode extensions inside the container:

- ``Python`` extension 
- ``Python Extensions`` extension
- ``Jupyter`` extension  

.. image:: ../pics/vscode_docker_red.png


IPP computing clusters
----------------------

Information about the computing clusters at the `Max Planck Institute for Plasma Physics <https://www.ipp.mpg.de/>`_ can be found in the `IPP computing cluster Wiki <https://hpc.wiki.ipp.mpg.de/available_computing_systems>`_.


TOK cluster installation
^^^^^^^^^^^^^^^^^^^^^^^^

1. Load necessary modules::

    module purge
    module load gcc/14 python-waterboa/2025.06 openmpi/5.0 mpi4py/4.1.1

2. Create and source virtual environment::

    python3 -m venv struphy-env
    source struphy-env/bin/activate

3. Install the latest release of Struphy (with mpi)::

    pip install -U struphy[mpi]
    struphy compile

Or, if you want the source code (with tests, examples and tutorials), install from the current ``devel`` branch::
    
    git clone --recurse-submodules https://github.com/struphy-hub/struphy.git
    cd struphy
    pip install .[mpi]
    struphy compile

4. When using SLURM, make sure to activate the virtual environment in your BATCH script::

    source struphy-env/bin/activate


MPCDF Raven installation
^^^^^^^^^^^^^^^^^^^^^^^^

1. Load necessary modules (there is no ``mpi4py`` module; it is built in step 3 against the loaded Open MPI)::

    module purge
    module load gcc/16 python-waterboa/2026.07 openmpi/5.0

2. Create and source virtual environment::

    python3 -m venv struphy-env
    source struphy-env/bin/activate

3. Install Struphy with ``mpi4py`` built from source, not from its binary wheel (which comes with its own MPI)::

    pip install -U "struphy[mpi]" --no-binary mpi4py
    struphy compile -j 2
    struphy compile --status

   ``-j 2`` compiles two kernels at the same time (more jobs can run out of memory on the shared login nodes).
   ``struphy compile --status`` must show all kernels as compiled; if not, run ``struphy compile -j 2`` again.

   Or, from the source code (``devel`` branch)::

       git clone --recurse-submodules https://github.com/struphy-hub/struphy.git
       cd struphy
       pip install ".[mpi]" --no-binary mpi4py
       struphy compile -j 2
       struphy compile --status

   Check that ``mpi4py`` uses the module's MPI (both ranks must print a size of 2)::

       mpirun -n 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size())"

4. When using SLURM, make sure to load the same modules and activate the virtual environment in your BATCH script::

    module purge
    module load gcc/16 python-waterboa/2026.07 openmpi/5.0
    source struphy-env/bin/activate

    OMPI_MCA_mpi_warn_on_fork=0
    export OMPI_MCA_mpi_warn_on_fork

A standard Raven CPU node has 72 cores and 256 GB. A job on at most half a node (36 cores) shares the node with
other jobs and can request at most ``--mem=120000`` (MB); larger jobs get their nodes exclusively, with up to
``--mem=240000`` per node, see the `Raven user guide <https://docs.mpcdf.mpg.de/doc/computing/raven-user-guide.html>`_.
Launch MPI programs with ``srun`` in batch scripts.


MPCDF Viper installation
^^^^^^^^^^^^^^^^^^^^^^^^

1. Load necessary modules (the same on the CPU and the GPU nodes; ``mpi4py`` is built in step 3 against the loaded
   Open MPI, instead of using the ``mpi4py`` module)::

    module purge
    module load gcc/16 python-waterboa/2026.07 openmpi/5.0

2. Create and source virtual environment::

    python3 -m venv struphy-env
    source struphy-env/bin/activate

3. Install Struphy with ``mpi4py`` built from source, not from its binary wheel (which comes with its own MPI)::

    pip install -U "struphy[mpi]" --no-binary mpi4py
    struphy compile -j 2
    struphy compile --status

   ``-j 2`` compiles two kernels at the same time (more jobs can run out of memory on the shared login nodes).
   ``struphy compile --status`` must show all kernels as compiled; if not, run ``struphy compile -j 2`` again.

   Or, from the source code (``devel`` branch)::

       git clone --recurse-submodules https://github.com/struphy-hub/struphy.git
       cd struphy
       pip install ".[mpi]" --no-binary mpi4py
       struphy compile -j 2
       struphy compile --status

   Check that ``mpi4py`` uses the module's MPI (both ranks must print a size of 2)::

       mpirun -n 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size())"

4. When using SLURM, make sure to load the same modules and activate the virtual environment in your BATCH script::

    module purge
    module load gcc/16 python-waterboa/2026.07 openmpi/5.0
    source struphy-env/bin/activate

    OMPI_MCA_mpi_warn_on_fork=0
    export OMPI_MCA_mpi_warn_on_fork

A job can request at most ``--mem=480000`` (MB) on a standard Viper CPU node (128 cores; ``--mem=250000`` for a job
that shares the node) and ``--mem=220000`` on a Viper GPU node (two AMD MI300A APUs), see the
`Viper user guide <https://docs.mpcdf.mpg.de/doc/computing/viper-user-guide.html>`_.
