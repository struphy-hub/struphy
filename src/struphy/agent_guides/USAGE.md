# Using Struphy: guide for AI coding agents

Struphy solves plasma physics PDEs with structure-preserving discretizations (FEEC, PIC, SPH).
Users set up a simulation in a Python script (`params_<name>.py`), run it serially or with MPI, and
post-process the saved output with the `Output` API. This guide ships with the installed package and
matches its version; `struphy agents` prints it. It is about *using* Struphy. Rules for changing
Struphy's own source code are in `AGENTS.md` of the Struphy repository.

## Skills

Detailed instructions are in the skills next to this file (`skills/<name>/SKILL.md`).
Read the matching one before writing code:

- **setup-simulation**: write or edit a params file (model, domain, grid, time stepping, species,
  backgrounds, perturbations, propagator options) and run it.
- **postprocess-simulation**: read, evaluate, plot and analyse a run's output folder.

`struphy agents --install` copies them into `.claude/skills/` of a project and adds a pointer to the
project's `AGENTS.md` and `CLAUDE.md`.

## Check the installation first

```bash
struphy --version
struphy compile --status   # all kernels must be compiled; otherwise run `struphy compile`
```

Struphy's compute kernels are compiled after `pip install` with `struphy compile`. A kernel that isn't
compiled fails at runtime. Install help: https://struphy-hub.github.io/struphy/sections/install.html.

## Command line

| Command | Purpose |
| --- | --- |
| `struphy params --help` | list all models |
| `struphy --fluid` / `--kinetic` / `--hybrid` | list one group of models |
| `struphy params <Model> [-y]` | write a default `params_<Model>.py` |
| `struphy params <Model> --check-file <file>` | validate a params file |
| `struphy output {info,keys,pproc,report} <folder>` | inspect, post-process or report a run's output |
| `struphy compile [--status]` | compile the kernels, or show their status |
| `struphy agents [--path \| --install [DIR]]` | print this guide (or its folder), or install the skills into a project |

## Running

```bash
python params_<name>.py                 # serial
mpirun -n 4 python params_<name>.py     # MPI (needs `pip install mpi4py`); the script is unchanged
```

- Keep `sim.run()` under `if __name__ == "__main__":` so that importing the script doesn't start a run.
- Start with a small grid and a short end time to check the setup, then scale up.
- With more than one MPI rank, `sim.run()` limits threaded BLAS (OpenBLAS/MKL) to one thread per rank,
  since oversubscribed BLAS threads make runs and timings much slower; setting `OPENBLAS_NUM_THREADS`
  (or `MKL_NUM_THREADS`) overrides this. Scripts that use the data structures without `Simulation`
  should call `struphy.utils.threads.limit_blas_threads(comm)` once.
- In batch jobs (stdout is a file, e.g. the SLURM `.out` file, and in every SLURM job), `sim.run()` writes compact
  progress lines (step, time, scalars, energy drift, s/step, ETA, peak memory) and a final `DONE`/`NAN`/`STOPPED`
  line instead of a progress bar; `STRUPHY_PROGRESS=bar|lines|none` overrides this (use `lines` for
  `mpirun ... > file`, since mpirun gives the ranks a terminal). Scripts with their own time loop use
  `struphy.utils.progress.ProgressLogger` (`header`, `step(step, t, **values)`, `finish`) for the same output, and
  `export PYTHONUNBUFFERED=1` in the job script so that other prints appear while the job runs.

## Ground rules

- Don't invent model, species, variable, propagator or option names. Get them from
  `struphy params <Model>`, `help(<class>)` or a matching example, because every model differs.
- Examples (`<Model>/<case>/params_*.py` with a matching `pproc_*.py`) are the best starting point. They are
  not in the pip package but in https://github.com/struphy-hub/struphy-examples, tagged per Struphy release;
  `struphy agents` prints the URL of the tag for the installed version.
- Post-processing reads the output folder (`Output("sim_1")`); never re-run or import the params file for it.
- Under MPI, call collective operations (`sim.run()`, `out.pproc()`, `out.evaluate()`) on all ranks.
  Restrict only printing and plotting to rank 0.

## Documentation

- Website (models, numerics, examples gallery): https://struphy-hub.github.io/
- Quickstart: https://struphy-hub.github.io/struphy/sections/quickstart.html
- User guide: https://struphy-hub.github.io/struphy/sections/userguide.html
- Models: https://struphy-hub.github.io/struphy/sections/models.html
- Python API: https://struphy-hub.github.io/struphy/sections/api_guide.html
