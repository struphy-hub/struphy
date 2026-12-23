# CUDA strategy for Struphy kernels

Plan for running Struphy's compute kernels on NVIDIA GPUs, next to the existing pyccel (CPU) kernels.
The work is split into small PRs that can be reviewed and merged one at a time. Nothing here has to be done in one go.

Progress is tracked in struphy-hub/struphy#650.

## PR checklist

- [x] **PR 1: Proof of concept** (#643)
  `Kernel` (pyccel/CUDA pair), `CudaKernel`, `CudaMarkerArguments`/`CudaDomainArguments`, and one test file with a demo kernel pair run on both backends. Also adds this document and the `gpu` optional dependency.
- [x] **PR 2: CUDA source files** (#644) — `CudaKernel` loads CUDA source from a `<name>_cuda.cu` file next to the pyccel file; `.cu`/`.cuh` files are shipped as package data.
- [x] **PR 3: Kernel catalog** (#645) — kernels are defined once in the `__init__.py` of the folder that contains them; a missing CUDA kernel raises an error on the GPU backend.
- [x] **PR 4: `Pusher` accepts `Kernel`** (#646) — the kernel for the active backend is chosen once, when the pusher is created; a plain `PyccelKernel` is wrapped, so the propagators do not change (no behaviour change on CPU).
- [x] **PR 5: `Domain` on the GPU** (#649) — `Domain.args_domain` is selected at construction; CUDA arguments reference device arrays, and deepcopy/unpickling rebuilds them from the copied or restored arrays.
- [x] **PR 6: `Particles` on the GPU** (#651) — `Particles` can be created on the CuPy backend, and `Particles.args_markers` is selected at construction.
- [x] **PR 7: `Derham` on the GPU** (#652) — `Derham` can be created on the CuPy backend, and `Derham.args_derham` is selected at construction.
- [x] **PR 8: Shared CUDA header for the argument classes** (#653, open) — one struct per argument class in `kernel_arguments/pusher_args.cuh`, passed by value, instead of long flat kernel signatures.
- [x] **PR 9: One folder per kernel, starting with `pic/pushing`** (#663, open) — pure refactor; the propagators take their pusher and evaluation kernels from `struphy.pic.pushing.kernels.catalog`.
- [ ] **PR 10: Device versions of helper kernels** — B-spline evaluation, mapping evaluation (per domain), small linear algebra, boundary conditions, as `__device__` functions in `.cuh` headers, each tested against its pyccel version. Starts with an H100 run of the PR 8 struct tests.
- [ ] **PR 11: First real CUDA kernel** — `push_eta_stage` with a pyccel/CUDA parity test and an end-to-end run on the GPU without host/device transfers in the time loop.
- [ ] **PR 12+: Port kernels one by one**, in the order they are needed by the models we want on the GPU (see [Porting order](#porting-order)). Accumulation needs its own design step first.
- [ ] **PR 14: Accumulation catalog and first Vlasov–Ampère kernels** — `pic/accumulation` is split into one folder per kernel with its own `catalog`; `Accumulator`/`AccumulatorVector` take catalog kernels and launch the CUDA version with one thread per marker row. CUDA versions of `push_v_with_efield`, `push_weights_with_efield_lin_va` and `charge_density_0form` (atomic fp64 adds). All CUDA kernels are checked against pyccel without a GPU by CPU emulation. `vlasov_maxwell` and `linear_vlasov_ampere` wait for 6D array views in cunumpy.
- [ ] **PR 15: Use cunumpy as intended** — every kernel folder declares its kernel in its `__init__.py` (`Kernel.from_folder`), and the code imports it: `from struphy.pic.pushing.kernels.push_eta_stage import push_eta_stage` instead of `catalog["push_eta_stage"]`; the module-level catalogs are gone. `Pusher`, `KernelSetup` and the accumulators call the `Kernel` itself (no `get_kernel()`, no `n_threads` branches: cunumpy infers one thread per marker from `args_markers`). Parity test arguments live next to each kernel in `<name>_test_args.py`, driven by `cunumpy.kernel_testing.parity_cases`/`check_parity` (moved to `pic/tests/cuda_parity_cases.py` in PR 16). Built against cunumpy `devel`; once the usage here is settled, cunumpy 0.5.0 is released on PyPI and struphy pins `cunumpy>=0.5.0, <0.6`.
- [ ] **PR 16: One CPU and one GPU argument class per argument type** — every pyccel argument class (`MarkerArguments`, `DerhamArguments`, `DomainArguments`, `LocalProjectorsArguments`) has a CUDA counterpart of the same name with a `Cuda` prefix in `kernel_arguments/*_cuda.py`, with the same constructor and attributes. Each owner creates one of the two in `__init__`, depending on the backend; `PyccelStructArguments`, `__host_args__()` and host copies are no longer used. Every kernel that takes argument objects is called through `Kernel(PyccelKernel(...))`; without a CUDA version it raises on CuPy. The remaining entry kernels called from Python (spline, geometry and SPH evaluation, marker diagnostics, `reflect`, local projectors) move into one folder per kernel, like the pushers. The parity-test inputs move out of the kernel folders into `pic/tests/cuda_parity_cases.py`. Geometry evaluations have no CUDA version yet, so CuPy particle runs fail at setup until they are ported (see [PR 16 implementation notes](#pr-16-implementation-notes)).
- [ ] **PR 17: struphy on the feectools CUDA stack** — the `feectools` submodule points at the top of the feectools CUDA stack (`cuda-4-device-kernels`, [feectools#88](https://github.com/struphy-hub/feectools/pull/88)) instead of `devel-tiny`, so the struphy CUDA PRs run against feectools with device stencil operations, MPI with device buffers and one GPU per rank. Moves along with the stack; before the struphy stack is merged into `devel`, the feectools stack is merged into `devel-tiny` and the submodule points there again (see [feectools](#feectools)).
- [x] **PR 18: Geometry evaluation on the GPU for all analytic mappings** (#681, open) — CUDA versions of the four geometry entry kernels (`kernel_evaluate_pic`, `kernel_evaluate`, `kernel_pullpush_pic`, `kernel_pullpush` in `geometry/kernels/`), built on device versions of the whole metric chain (`f`, `df`, `det_df`, `df_inv`, `g`, `g_inv`, `select_metric_coeff`, `pull`/`push`/`tran`) for every analytic mapping (`kind_map` 10–12, 20–22, 30–32). Restores CuPy particle runs (weight initialization evaluates `jacobian_det`), and removes the Cuboid-only checks in `Pusher`, the accumulators and `reflect`. Parity arguments cover every analytic mapping (see [PR 18](#pr-18-geometry-evaluation-for-all-analytic-mappings) and the [PR 18 implementation notes](#pr-18-implementation-notes)).
- [x] **PR 19: Spline mappings on the GPU** ([#683](https://github.com/struphy-hub/struphy/pull/683)) — `kind_map` 0–2 (`IGAPolarCylinder`, `IGAPolarTorus`, `Tokamak`, GVEC, DESC): `DomainArgs` gets array views for `t1..3`, `ind1..3` and `cx/cy/cz` (shapes needed on the device), spline-mapped `Domain`s can be created on the CuPy backend (control points fitted on the host), and `spline_3d`, `spline_2d_straight`, `spline_2d_torus` get device versions in the `kind_map` switch, so every mapping runs on CuPy and `check_mapping_on_device` is gone. Parity arguments and device-helper tests add four spline mappings. Polar splines were host-only at this stage; their current CuPy support is described in [Polar splines on CuPy](#polar-splines-on-cupy-695). See also the [PR 19 implementation notes](#pr-19-implementation-notes).
- [x] **`linear_vlasov_ampere` on the GPU** (part of #688) — the first matrix accumulation: CUDA version of `linear_vlasov_ampere` (`EfieldWeightsCoupling`) on cunumpy's `Array6D` views (cunumpy 0.6.1), device versions of `fill_mat`, `fill_mat_vec`, `m_v_fill_b_v1_symm` and `outer`, and the matrix path of `Accumulator` checked on the CuPy backend (device data, ghost regions, transposed blocks, Schur operator) without a GPU through cunumpy's fake CuPy with emulated kernel launches (see the [implementation notes](#linear_vlasov_ampere-implementation-notes)).
- [ ] **Diagnostics on the device** (struphy-hub/struphy#697) — scalar quantities, marker binning, saved markers and spline evaluation for output run on the device; the scalars reach the host in one copy per update (`Scalars.to_host`), every other saved dataset in one counted copy per output step (`DataContainer.save_data`), and the time state is host bookkeeping. CUDA version of `eval_spline_mpi_tensor_product_fixed` (`SplineFunction.eval_tp_fixed_loc`), moved into its own folder. Marker diagnostics kernels (`pic/diagnostics/kernels`) and SPH kernel density plots are follow-ups (see [Diagnostics on the device](#diagnostics-on-the-device-697)).
- [x] **FEEC assembly kernels in kernel folders** (#411) — the 16 assembly kernels of `feec/mass.py`, `feec/boundary_mass.py` and `feec/basis_projection_ops.py` move from `feec/mass_kernels.py` and `feec/basis_projection_kernels.py` into one folder each under `feec/kernels/`; pure restructuring, ready for CUDA ports (see [FEEC assembly kernels](#feec-assembly-kernels-411)).
- [ ] **Next (order to be confirmed)**: one complete model (`VlasovAmpereOneSpecies`) on the GPU end to end, which needs the [feectools stack](#feectools) merged and released first; the guiding-center kernels (step 3), by hand (decided in #690, see [Hand-written CUDA](#hand-written-cuda-decision-for-690)).
- [ ] **feectools**: the FEEC side (stencil vectors and matrices, MPI exchange, GPU binding) in feectools, stacked PRs [#85](https://github.com/struphy-hub/feectools/pull/85) (merged into `cuda-development`), [#86](https://github.com/struphy-hub/feectools/pull/86), [#87](https://github.com/struphy-hub/feectools/pull/87), [#88](https://github.com/struphy-hub/feectools/pull/88), integrated by [#90](https://github.com/struphy-hub/feectools/pull/90); needed before the end-to-end model run, not for PR 18/19 (see [feectools](#feectools)).
- [ ] **End-to-end tests of `LinearVlasovAmpereOneSpecies` and `VlasovAmpereOneSpecies`** (#689) — `models/tests/test_gpu_LinearVlasovAmpereOneSpecies.py` and `test_gpu_VlasovAmpereOneSpecies.py` (shared helpers in `models/tests/gpu_e2e.py`) run a small Cuboid case (320 Sobol markers, 8 elements, 3 steps; for `VlasovAmpereOneSpecies` Landau damping with full-f weights and an `e1_v1` binning plot) on NumPy and CuPy, compare energies, field coefficients and markers, and count the transfers of the time loop: in `model.integrate` only the 8-byte residual norm of each Krylov iteration (feectools' convergence test), scalar-sized downloads in the diagnostics, one download per saved dataset in the output. They run on a GPU, or on the fake CuPy with every CUDA launch emulated on the CPU (`CUNUMPY_FAKE_CUPY=1`, also under `mpirun -n 2`; `CudaKernel.compile` is skipped there); without either, `test_fake_cupy_matches_numpy` runs the comparison in a serial child process. Both pass on the fake CuPy on 1 and 2 ranks (not yet on a GPU); on 2 ranks only with the markers MPI-sorted after loading (#764). CI runs them in unit shard-2 (serial and on 2 ranks on NumPy) and on the fake CuPy on 1 and 2 ranks (`test-PR-unit-mpi.yml`). The setup still assembles the mass matrices and vectors with host kernels (`kernel_1d_mat`, `kernel_3d_mat`, `kernel_3d_vec`, whose arrays are copied to the host and back at every call; outside the time loop, so not in the transfer budget); CUDA versions of these are open. Needs the device Kronecker solve, the 6D stencil views, the `linear_vlasov_ampere`/`vlasov_maxwell` CUDA kernels, `MassMatrixPreconditioner` on CuPy and device inner products, and a feectools release with them.
- [x] **PR 13: Move the kernel infrastructure to cunumpy** — `Kernel`, `KernelCatalog`, `CudaKernel` and `Argument` are replaced by their cunumpy counterparts; each owner has a single `args_*` object on both backends, and `pusher_args.cuh` is generated (see [Moving to cunumpy](#moving-to-cunumpy-pr-13)). Kernels and device helpers only change their includes.
- [ ] **All remaining kernels** — CUDA versions of every entry kernel that had none, in twelve stacked branches (see [Remaining kernels](#remaining-kernels-every-entry-kernel-ported)). The CPU emulation agrees with pyccel; to be confirmed on a GPU.
- [ ] **CI**: a GPU runner that runs the CUDA tests (can happen any time; until then the GPU tests are run by hand on an H100 before each PR that touches CUDA code is merged).

Unrelated bugs found along the way go into their own PRs, not into these ones.

## Goal

A developer who adds a new kernel (e.g. for a new model) should only have to:

1. write the pyccel kernel `<name>_kernels.py` in a new folder `<package>/kernels/<name>/`, next to an `__init__.py` that declares `<name> = Kernel.from_folder(__name__, structs=CUDA_STRUCTS)`, and
2. optionally write `<name>_cuda.cu` **in the same folder**, and add its parity cases to `pic/tests/cuda_parity_cases.py`.

Everything else (loading, dispatch, argument passing, tests for agreement between the two versions) is done by the infrastructure.
CUDA kernels can be added one by one. If the code runs on the GPU and needs a kernel that has no CUDA version yet, it raises a clear error instead of silently falling back to the CPU.

## Principles

- **1:1 correspondence.** Each CUDA kernel has the same name and the same arguments (in the same order) as its pyccel kernel. The CUDA kernel takes the CUDA versions of the argument classes, plus the number of threads (`n_threads`).
- **The backend decides.** The cunumpy backend (`CUNUMPY_BACKEND=cupy` or `cunumpy.set_backend("cupy")`, queried with `cunumpy.get_backend()`) selects the CUDA kernels; with NumPy the pyccel kernels run as today.
- **No conversions at call time.** When a kernel is called, its arguments are already in the right format. There are no host/device copies per kernel call.
- **Data already lives on the GPU.** On the CuPy backend, `xp` is `cupy`, so markers, spline coefficients etc. are CuPy arrays from the start. The CUDA argument objects only collect *references* to these arrays and raise if they get host arrays.
- **No silent CPU fallback on the GPU.** A kernel without a CUDA version raises an error on the GPU backend. Falling back would mean copying data to the host and back at every call.
- **Kernels see only the C structs.** CUDA kernels and `__device__` helpers take `MarkerArgs`, `DomainArgs` and `DerhamArgs` from `pusher_args.cuh` and nothing else of the Python side. The Python classes that fill the structs can change (as they did when they moved to cunumpy in PR 13) without touching a single kernel.
- **Own infrastructure first, cunumpy later.** The kernel infrastructure (`Kernel`, `KernelCatalog`, `CudaKernel`, `Argument`) stayed in struphy while it was being designed (PRs 1–12) and moved to [cunumpy](https://github.com/struphy-hub/cunumpy), which we maintain and release on PyPI ourselves, once it was stable (PR 13, see [Moving to cunumpy](#moving-to-cunumpy-pr-13)).
- **One folder per kernel.** Every kernel that Python calls (an *entry kernel*) lives in its own folder `<package>/kernels/<name>/`: `<name>_kernels.py` (pyccel), `__init__.py` (declares the `Kernel`), and once ported `<name>_cuda.cu`. Test inputs are not in the folder: the parity cases of every CUDA kernel are in `pic/tests/cuda_parity_cases.py`. Code imports it (`from struphy.geometry.kernels.kernel_evaluate import kernel_evaluate`) and calls it; there is no `Kernel(PyccelKernel(...))` at call sites. **Any PR that adds a kernel, or ports one that still lives in a shared module, puts it into its own folder first** (moved with its imports, as in PR 16) and adds its package to `test_cuda_parity.PACKAGES`. Helpers called only from other kernels (`@pure` functions, `__device__` functions) stay in shared modules and headers, e.g. `geometry/evaluation_kernels.py` and `geometry/evaluation_kernels.cuh`; per-mapping device helpers go next to their domain (`geometry/domains/<name>/<name>_cuda.cuh`, like `cuboid_cuda.cuh`).
- **Small steps.** Every PR keeps the CPU code path working and tested.

## Current state (after PR 19)

| File | Content |
|---|---|
| `cunumpy.kernels`, `cunumpy.arguments`, `cunumpy.cuda` (cunumpy 0.6) | `Kernel`, `KernelCatalog`, `PyccelKernel` and `CudaKernel` in `cunumpy.kernels`; `CudaStructArguments`, `CudaStruct` and `write_cuda_header` in `cunumpy.arguments`; the device runtime (`bind_local_device`, ...) in `cunumpy.cuda`. Struphy uses cunumpy for dispatch and struct packing |
| `src/struphy/kernel_arguments/` | the argument classes in pairs: the pyccel classes in `pusher_args_kernels.py` / `local_projectors_args_kernels.py` / `spline_args_kernels.py` (NumPy backend) and their CUDA versions `Cuda<Name>` in `pusher_args_cuda.py` / `local_projectors_args_cuda.py` / `spline_args_cuda.py` (CuPy backend; subclasses of `CudaStructArguments` whose `fields` define the C struct) |
| `src/struphy/utils/cuda_arguments.py` | `CUDA_STRUCTS`, `CUDA_OPTIONS`, `write_pusher_header()`, `write_local_projectors_header()` and `write_spline_header()` |
| `src/struphy/kernel_arguments/pusher_args.cuh`, `local_projectors_args.cuh`, `spline_args.cuh` | the C structs `MarkerArgs`, `DerhamArgs`, `DomainArgs`, `LocalProjectorsArgs` and `SplineArgs`, generated from the CUDA classes, using cunumpy array views |
| `src/struphy/geometry/base.py`, `src/struphy/pic/base.py`, `src/struphy/feec/psydac_derham.py` | `Domain.args_domain`, `Particles.args_markers` and `Derham.args_derham` are the pyccel class on NumPy and the CUDA class on CuPy, chosen once at construction; every kernel call goes through a `Kernel` |
| `src/struphy/*/kernels/` (`pic/pushing`, `pic/accumulation`, `pic/diagnostics`, `pic/sph`, `bsplines`, `geometry`, `feec`, `feec/local_projectors`) | every kernel called from Python with argument objects, one folder each: 63 pusher/evaluation (incl. `reflect`), 43 accumulation, 11 marker diagnostics, 3 SPH evaluation, 8 box-sorting and other `pic`, 13 spline, 5 geometry, 21 FEEC, 12 local projector, 4 linear algebra (`linear_algebra`) and 1 orbit (`post_processing/orbits`) kernels. Each folder's `__init__.py` declares its `Kernel`; the code imports it (`from struphy.geometry.kernels.kernel_evaluate import kernel_evaluate`). All of them have CUDA versions, with parity cases in `pic/tests/cuda_parity_cases.py` |
| `src/struphy/geometry/evaluation_kernels.cuh`, `transform_kernels.cuh`, `spline_mappings_kernels.cuh`, `geometry/domains/<name>/<name>_cuda.cuh` | device versions of the mapping helpers for every mapping: `f`/`df` per analytic domain (`kind_map` 10–12, 20–22, 30–32, PR 18) and the spline mappings `spline_3d`, `spline_2d_straight`, `spline_2d_torus` (`kind_map` 0–2, PR 19), the `kind_map` switch, `det_df`, `df_inv`, `g`, `g_inv`, `select_metric_coeff`, `pull`, `push`, `tran` |
| `src/struphy/pic/tests/test_cuda_parity.py`, `test_cuda_emulation.py` | parity of every CUDA kernel with pyccel on the cases of `pic/tests/cuda_parity_cases.py` (`PARITY_CASES`): on a GPU (`assert_kernels_agree`), and without one by CPU emulation |
| `src/struphy/pic/tests/test_kernel_backends.py` | the generated-header tests, the check that each CUDA class mirrors its pyccel class, signature check of all kernels, owner class selection, and (on a GPU) struct layout and copy/pickle checks |

Things we learned so far:

- The pyccel-compiled argument classes (`MarkerArguments`, `DomainArguments`, `DerhamArguments`) hold references to their owner's arrays, but only accept **NumPy** arrays, and a pyccel class cannot inherit from a Python base class. Hence the CUDA counterparts are separate Python classes that hold the same arrays.
- `cupy.RawKernel` accepts only device arrays (host arrays raise) and does **not** check the kernel signature: a wrongly typed scalar or a shifted argument gives a wrong value **without an error**. This is why the argument classes are passed as structs (PR 8). Scalars passed directly to a kernel (`dt`, `stage`) are still unchecked; see [Open questions](#open-questions).
- Flattening the argument classes at each call costs well under 1 µs, compared to about 70 µs for launching the kernel. Since PR 8 each class is one struct, packed once when the argument object is created.
- `struphy compile` compiles every `.py` file whose name contains `kernels`. Non-pyccel modules must not contain `kernels` in their name; `.cu` files are ignored by it.
- Kernel names can have at most 48 characters: with the Fortran backend, pyccel names the wrapper module `bind_c_<name>_kernels`, and Fortran names have at most 63 characters (PR 9).
- Without an MPI launcher, `from maybempi import MPI` is maybempi's serial stand-in (until the move to maybempi: feectools' `MockComm`, whose collectives did nothing, so code that gathers into a buffer fills its own entry first, since PR 6). The serial stand-in behaves like MPI on one rank.
- On an H100, the demo kernel pushes 10⁶ markers in about 0.13 ms per step (PR 1, flat arguments). Passing the structs by value (PR 8) has **not** run on a GPU yet; this is the first thing PR 10 does.

## Target layout

Each kernel gets its own folder with the pyccel and the CUDA version side by side, and the folder's `__init__.py` declares the kernel (since PR 15; before, the parent `__init__.py` held a catalog):

```
src/struphy/pic/pushing/kernels/
├── __init__.py                          # documentation only
├── push_eta_stage/
│   ├── __init__.py                      # push_eta_stage = Kernel.from_folder(__name__, structs=CUDA_STRUCTS)
│   ├── push_eta_stage_kernels.py        # pyccel (compiled by `struphy compile`)
│   └── push_eta_stage_cuda.cu           # CUDA (compiled at runtime by CuPy/NVRTC)
├── push_bxu_Hdiv/
│   ├── __init__.py
│   └── push_bxu_Hdiv_kernels.py         # no CUDA version yet -> error on the GPU
└── ...
```

Conventions:

- The folder name, the pyccel function name, the CUDA `extern "C" __global__` function name and the name of the declared `Kernel` are all the same.
- The pyccel file is `<name>_kernels.py` (so `struphy compile` picks it up); the CUDA file is `<name>_cuda.cu`.
- Shared CUDA code (device helper functions, argument structs) lives in `.cuh` headers next to the pyccel module it mirrors, e.g. `bsplines/bsplines_kernels.cuh` for `bsplines/bsplines_kernels.py`. A `.cu` file includes them relative to the source root, e.g. `#include "struphy/kernel_arguments/pusher_args.cuh"`.
- The device functions of a header live in the namespace `struphy_cuda::<module>`, where `<module>` is the name of the pyccel module they port: `struphy_cuda::bsplines_kernels` (`bsplines/bsplines_kernels.cuh`), `struphy_cuda::evaluation_kernels` (`geometry/evaluation_kernels.cuh`), `struphy_cuda::cuboid_kernels` (`geometry/domains/cuboid/cuboid_cuda.cuh`, which ports `cuboid_kernels.py`), and so on. CUDA-only helpers and constants go into the namespace of the module whose calculation they extract (`bsplines_kernels::MAX_SPLINE_DEGREE`, `evaluation_kernels_3d::SplineScratch`). Calls into another module are qualified with the module name, as the pyccel code calls `linalg_kernels.matrix_inv`: `linalg_kernels::matrix_inv(...)`; calls within the same module are not. A `.cu` file writes `using namespace struphy_cuda;` after its includes and qualifies every helper call (`evaluation_kernels_3d::get_spans(...)`). Only `struphy_cuda::pi` (`geometry/domains/constants_cuda.cuh`) and the generated argument structs (`MarkerArgs`, `DomainArgs`, `DerhamArgs`, `LocalProjectorsArgs`, which are global because cunumpy matches the kernel signature against their names) are outside a module namespace.
- Every function in a `.cu` or `.cuh` file has a documentation comment (`/** ... */`, the C++ equivalent of a docstring) immediately above its definition. Identify the pyccel counterpart and explain the operation, parameters, outputs or return value, array shapes/layouts, and any CUDA-specific limits or storage requirements. Document CUDA-only helpers by identifying the pyccel calculation they extract.
- CUDA parameter, local variable and scratch-field names exactly match the corresponding pyccel names, including spelling and capitalization (e.g. `eta1`, `args_markers`, `args_domain`, `args_derham`, `df_out`, `dfm`, `dfinv`, `v_logical`, `tn`, `pn`, `pd`, `il`, `det_a`, `span1`, `bn1`, `bd1`). Do not abbreviate them to `x`, `m`, `d`, `a`, or `out` when the pyccel counterpart uses a different name. Additional CUDA-only variables or arguments, such as pointer lengths, thread indices or per-thread scratch storage, must have descriptive names and documented purposes.
- Kernels read and write markers through the `Array2D<double>` view: `args.markers(j, ip)` (one column per marker, see the marker layout below). The view carries the existing device pointer, shape and element strides; no array data is copied. The number of marker quantities (`n_cols`) is `args.markers.shape[0]`.

The geometry domains already follow a similar layout (`geometry/domains/cuboid/cuboid_kernels.py`), which can be extended with `cuboid_cuda.cuh` for the device version of the mapping.

Required in every CUDA porting branch (PR 10, PR 11 and PR 12+), before review:

- [ ] Document every added or modified `.cu`/`.cuh` function following the conventions above.
- [ ] Compare parameter, local variable and scratch-field names against the pyccel source; match every corresponding name and document CUDA-only additions.
- [ ] Update callers when helper signatures or scratch fields change, and run the affected pyccel/CUDA parity tests with fresh header compilation.

Usage at a call site (e.g. in a propagator):

```python
from struphy.pic.pushing.kernels.push_eta_stage import push_eta_stage  # a Kernel: pyccel or CUDA by backend
```

## Details per PR

### PR 2: CUDA source files (complete)

- `CudaKernel.from_file(path)` reads `<name>_cuda.cu`; the kernel name is taken from the file name. The kernel is compiled lazily on first call. CuPy caches compiled kernels on disk (`~/.cupy/kernel_cache`), so the compile cost is paid once per machine. Note: CuPy keys the cache on the source text and options only, so a changed `.cuh` header does not trigger a recompile by itself; delete `~/.cupy/kernel_cache` after editing a header (or add an include hash to the options, which cunumpy does).
- `"**/*.cu"` and `"**/*.cuh"` are package data in `pyproject.toml`.
- Shared headers are found through the NVRTC include path (`-I<folder containing the struphy package>`, added in PR 8).

### PR 3: Kernel catalog (complete)

- `KernelCatalog.from_package(package)` scans the subfolders of a package. For every `<name>/<name>_kernels.py` it creates a `Kernel` with `PyccelKernel(<name>_kernels.<name>)` and, if `<name>/<name>_cuda.cu` exists, a `CudaKernel`. Developers add files, not registration code.
- `Kernel` without a CUDA version: on the CuPy backend, `get_kernel()` raises `NotImplementedError: No CUDA version of kernel 'push_vxb_analytic' (expected .../push_vxb_analytic_cuda.cu)`.
- The error comes as early as possible: propagators/pushers call `get_kernel()` when they are set up, not at the first time step.
- `catalog.missing_cuda` lists the kernels without a CUDA version.

### PR 4: `Pusher` accepts `Kernel` (complete)

- `Pusher` takes a `Kernel` or a `PyccelKernel` (wrapped into a `Kernel` without CUDA version) and calls `get_kernel()` once in its constructor.
- The propagators did not change; they switched to catalog lookups in PR 9.

### PR 5–7: Owners build their CUDA arguments (complete)

- `Particles`, `Domain` and `Derham` own the arrays, so they build the CUDA argument objects from their own `xp` arrays. `args_markers`, `args_domain` and `args_derham` are the pyccel bundle on NumPy and the CUDA bundle on CuPy, selected once at construction; each owner keeps a private pyccel bundle (`_pyccel_args_*`) for existing direct pyccel calls.
- The CUDA argument objects hold references. If an owner reallocates an array, it must rebuild its arguments at the same place, exactly like for the pyccel arguments.
- `Domain` (PR 5): arrays that already have the dtype and layout the kernels expect (`float64`/`int64`, C-contiguous) are referenced, not copied; otherwise one device copy is made when the arguments are built (e.g. `degree`, a tuple). Arguments are recreated after deepcopy or unpickling. Spline mappings (e.g. `IGAPolarCylinder`) cannot be created on CuPy yet (`interp_mapping` passes CuPy arrays to `scipy.sparse`), so CUDA `args_domain` exists only for analytic mappings for now.
- `Particles` (PR 6): particle arrays, validity masks and boundary-condition codes are allocated through `xp`. Scalar MPI gathers use small NumPy buffers (the own entry filled first, see `MockComm` above) and copy the result back to the active backend.
- `Derham` (PR 7): depends on feectools running on the CuPy backend (struphy-hub/feectools#85, merged). Data that describes the spline spaces (knots, quadrature and projection grids, `spline_types_pyccel`) is host data on every backend; only coefficients and stencil matrices live on the device. `domain_array`, `index_array(_N/_D)` and `neighbours` are gathered with NumPy MPI buffers and converted with `xp.asarray`. `args_derham` is built from the host knots, degrees and starts on NumPy, and from one device copy of them on CuPy. The pyccel scratch arrays (`bn1`, ..., `bd3`) are not part of the CUDA arguments; they become per-thread local arrays in CUDA (PR 10). Polar splines run on CuPy since #695 (see [Polar splines on CuPy](#polar-splines-on-cupy-695)). Not supported on CuPy yet: local projectors (`NotImplementedError` at construction) and fixed local-grid evaluation (`SplineFunction.eval_tp_fixed_loc` still calls a pyccel helper with device coefficients).

### PR 8: Argument structs in a shared header (complete, open)

Before, every CUDA kernel repeated the full flat signature (26 parameters for markers and domain alone). CuPy does not check it, so adding a field to `MarkerArguments` would have shifted all following arguments of all CUDA kernels **without an error**.

- `kernel_arguments/pusher_args.cuh` defines `struct MarkerArgs`, `DerhamArgs` and `DomainArgs`. A kernel takes them by value, e.g. `void push_eta_linear(double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain)`, and reads `args_markers.markers`, `args_markers.n_markers`, ... The member names are the attribute names of the pyccel classes; the marker view carries its shape and strides, so a separate `n_cols` member is unnecessary.
- Each `Argument` subclass lists its members as `fields = (("double*", "markers"), ...)`, from which `struct_dtype()` builds a NumPy structured dtype with `align=True` (C alignment and padding). Pointer members are `uint64` holding `array.data.ptr`. The struct (a `numpy.void`, which CuPy passes by value) is packed once, in the constructor, so a kernel call does no extra work.
- The struct holds device addresses: it is repacked when an argument object is deepcopied or unpickled (`__getstate__`/`__setstate__`), and owners that reallocate an array must rebuild their argument object, as before.
- Scalar members are range-checked when packing: a `float` for an `int` member raises `TypeError`, a value that does not fit raises `OverflowError`.
- Tests: the header is parsed and compared with `fields` (names, C types, order) without a GPU; on a GPU, an NVRTC-compiled kernel reports `sizeof` and the member offsets, which are compared with the dtype. On the host, `offsetof`/`sizeof` from a C++ compiler agree with the dtypes (x86-64/arm64 lay these structs out like CUDA).
- Why structs and not flat parameters: see the discussion in #653. The struct is what lets a `__device__` helper take one `const DomainArgs&` instead of 12+ forwarded parameters (PR 10), and it mirrors how the pyccel helpers take `args_domain`. What is given up: CuPy's own rejection of host arrays at launch (`_cupy_array()` does it at construction instead) and compatibility with `cupyx.jit`-style kernels (which could take the flat tuple from `fields` if ever needed).
- `_cupy_array()` checks that the array is on the current device (neither CuPy's `RawKernel` nor the struct checks it; it matters with one GPU per MPI rank).

### PR 9: One folder per kernel (complete, open)

- The 43 kernels of `pic/pushing` (`pusher_kernels.py`: 16, `pusher_kernels_gc.py`: 15, `pusher_kernels_sph.py`: 3, `eval_kernels_gc.py`: 5, `eval_kernels_sph.py`: 4) are now in `pic/pushing/kernels/<name>/<name>_kernels.py`; the five old modules are removed. The function bodies are unchanged (checked by comparing the ASTs with the old modules).
- `pusher_utilities_kernels.py` stays a shared module: it holds helpers called by the kernels (boundary conditions), not kernels. It gets its device version in PR 10.
- Each new module imports only what its kernel uses, plus `pusher_args_kernels` as a module (`# do not remove; needed to identify dependencies`): `dependencies.py` only sees imported modules.
- Call sites use the catalog: `catalog["push_eta_stage"]` is passed to `Pusher`, and `KernelSetup` also accepts a `Kernel`, resolved with `get_kernel()` when the setup is created. `CurrentCoupling5DGradB` calls its pusher kernels itself and resolves them once. `Particles` runs the SPH evaluation kernels on its host bundle with `catalog[...].pyccel_kernel`.
- No re-export modules for the old import paths (they would have to contain `kernels` in their name). Code outside struphy that imports e.g. `struphy.pic.pushing.pusher_kernels` has to switch to the catalog.
- `push_gc_bxEstar_discrete_gradient_1st_order_newton` was renamed to `push_gc_bxEstar_dg_1st_order_newton` (Fortran name length); `test_pushing_catalog` checks the layout and the name lengths.
- Import time: loading the catalog (43 compiled modules) takes about 75 ms, once per process.
- `pic/accumulation` (`accum_kernels.py`: 8, `accum_kernels_gc.py`: 8) is split the same way when the first accumulation kernel is ported (PR 12+); the remaining kernel modules as needed.

### PR 10: Device helper functions

The pusher kernels call helpers from other pyccel modules: B-spline evaluation (`bsplines_kernels`, `evaluation_kernels_3d`), mapping evaluation (`geometry/evaluation_kernels`, one module per domain), small linear algebra (`linalg_kernels`), boundary conditions (`pusher_utilities_kernels`). Each needs a `__device__` version in a `.cuh` header before the kernels using it can be ported.

- First: run the PR 8 GPU tests (`test_cuda_struct_layout`, `test_cuda_struct_scalars_are_checked`, the demo kernels) on an H100. Everything below assumes structs arrive by value correctly.
- Port only what `push_eta_stage` needs: `get_spans` and the basis functions for the spline degrees in use, the analytic mapping evaluation (`kind_map` switch, starting with `Cuboid`), the 3×3 linear algebra, and the kinetic boundary conditions. Everything else comes with the kernel that needs it.
- Device helpers take the argument structs by reference (`const DomainArgs&`), exactly like the pyccel helpers take `args_domain`, and read markers through `args.markers(j, ip)`.
- Scratch arrays that the pyccel classes allocate once (e.g. `DerhamArguments.bn1`, ..., `bd3`) become per-thread local arrays in CUDA with a fixed maximum spline degree (compile-time constant, checked against `pn` when the arguments are built) or a template parameter.
- Tests: each device helper is called from a small elementwise test kernel (one thread per evaluation point, inputs and outputs as arrays) and compared with its pyccel version from Python. One generic test-kernel template in `test_kernel_backends.py` (or a new `test_device_helpers.py`) serves all scalar-returning helpers. Tests are skipped without a GPU.
- Headers are included through the source root (`#include "struphy/bsplines/bsplines_kernels.cuh"`). Remember the CuPy cache caveat from PR 2 when editing headers.

### PR 11: First real kernel: `push_eta_stage`

- Write `push_eta_stage_cuda.cu`, using the device helpers from PR 10; one thread per marker, `if (ip >= args_markers.n_markers) return;`.
- Parity: same markers on both backends, results agree to round-off (`rtol ~ 1e-13`). The test is written once against the catalog: it parametrizes over every kernel that has a CUDA version (`[n for n in catalog.names if n not in catalog.missing_cuda]`), builds the arguments with a per-kernel factory, runs the pyccel and the CUDA kernel, and compares every array argument. Later kernels then only add their factory.
- `Pusher` on the CuPy backend passes `n_threads=args_markers.n_markers` (`particles.markers.shape[1]`) and device arrays in `args_kernel` (the Butcher tableau arrays `a_stage`, `b`, `c` are tiny NumPy arrays today; `PushEta` makes device copies once at setup).
- End-to-end: run `PushEta` (a propagator that only needs this kernel) with `CUNUMPY_BACKEND=cupy` on 1 and 2 ranks, and check that no host/device transfers happen inside the time loop: `nsys profile` (look for `cudaMemcpy` between the kernel launches) or monkeypatch `cupy.ndarray.get`/`cupy.asarray` to count calls during the loop.

### PR 12+: Port kernels and particle boundary handling

For each kernel: add `<name>_cuda.cu`; the parity test from PR 11 picks it up; `catalog.missing_cuda` shrinks (a `struphy compile --status` line "CUDA kernels: 3 of 43" would be a nice addition).

- Port the remaining particle boundary handling, including the `reflect` helper called from `Particles.apply_kinetic_bc`, so the whole push stays on the device. The CUDA path must use `Particles.args_markers` and `Domain.args_domain`; remove the temporary direct-pyccel use of `Domain._pyccel_args_domain` from this path once reflection runs in a CUDA kernel.
- Accumulation (before the first accumulation kernel): many markers write to the same grid cells. Options are atomics (`atomicAdd` on `double`, native since sm_60) and sort-then-reduce. Start with atomics, which match the pyccel structure one-to-one; measure before optimizing. The accumulated arrays are owned by feectools stencil vectors, which are host arrays on the NumPy backend and device arrays on CuPy (feectools#85), so the kernel writes into `vec._data` directly on both. Split `pic/accumulation` into one folder per kernel at the same time. Accumulation kernels over grid points need their own launch sizes; `CudaKernel` gets a `grid`/`block` override then.
- Field evaluation on the device (`SplineFunction.__call__` and friends) is needed by diagnostics and by some propagators; it reuses the B-spline device helpers from PR 10 with 3D launch shapes.

### PR 18: Geometry evaluation for all analytic mappings

- Device helpers, ported from pyccel one to one: per mapping `<name>_cuda.cuh` next to `<name>_kernels.py` in `geometry/domains/<name>/` (`f` and `df` of Cuboid, Orthogonal, Colella, HollowCylinder, PoweredEllipticCylinder, HollowTorus, ShafranovShift/Sqrt/DshapedCylinder), and in `geometry/evaluation_kernels.cuh` the `kind_map` switch for `f`/`df` plus `det_df`, `df_inv`, `g`, `g_inv`, `select_metric_coeff`. `pull`, `push`, `tran` go into `geometry/transform_kernels.cuh`. Spline mappings (`kind_map` 0–2) trap on the device until PR 19.
- Entry kernels: `<name>_cuda.cu` in the four `geometry/kernels/<name>/` folders, and their parity cases in `pic/tests/cuda_parity_cases.py` (one thread per marker, or per grid point with `N_THREADS`). The parity arguments loop over every analytic mapping, so a transposed `DF` (invisible with Cuboid's diagonal Jacobian) is caught, also by the CPU emulation.
- Device helper tests for the metric chain, against the pyccel helpers, as in PR 10.
- With `df`/`df_inv` defined for every analytic mapping, the Cuboid-only checks in `Pusher`, `_accumulation_kernel` and `Particles` (reflection) are replaced by a check for spline mappings.
- The GPU tests are not run on the H100 in this PR; CPU emulation and the CPU regression tests are the gate.

### PR 19: Spline mappings

- `DomainArgs`: `t1..t3` become `Array1D<double>` (`find_span` needs the number of knots), `ind1..3` `Array2D<long long>` and `cx/cy/cz` `Array3D<double>` (the device needs their shapes); `CudaDomainArguments.fields` and the generated `pusher_args.cuh` change, the pyccel `DomainArguments` does not.
- Spline-mapped domains (`IGAPolarCylinder`, `IGAPolarTorus`, `Tokamak`, GVEC, DESC) can be created on the CuPy backend: the control-point fitting (SciPy) runs on the host and the control points are copied to the device once. Polar splines (`Derham` with `polar_splines=True`) stayed host-only and raised on CuPy (on CuPy since #695).
- Device versions of `spline_3d(_df)`, `spline_2d_straight(_df)`, `spline_2d_torus(_df)` in `geometry/spline_mappings_kernels.cuh`, using the B-spline helpers of PR 10; the parity arguments of the geometry kernels add the spline mappings.

## Moving to cunumpy (PR 13)

cunumpy 0.5.0 contains equivalents of everything struphy built in PRs 1–8, with more checks. The move was deliberately postponed until a few kernels ran on the GPU: keeping the small struphy classes while the design settled made them easier to understand and change, and the kernels never see the Python side, so nothing written in PRs 10–12 had to change beyond includes and argument names. The table uses the names of the 0.4.0 plan; in 0.5.0 the classes live in the submodules `cunumpy.kernels`, `cunumpy.cuda`, `cunumpy.kernel_testing` and `cunumpy.profiling`.

| struphy (PRs 1–12) | cunumpy |
|---|---|
| `utils.kernel_backends.Kernel`, `KernelCatalog`, `CudaKernel` | `xp.Kernel`, `xp.KernelCatalog.from_package` (same folder convention, source root on the include path by default), `xp.CudaKernel` (parses the `__global__` signature once and checks every call: argument count, array dtypes and contiguity, scalars cast and range-checked; 1D–3D launches via `n_threads` or `grid`; header-aware compile cache; `compile()` at setup; debug mode with `-lineinfo`, bounds checks and synchronized launches) |
| `utils.cuda_arguments.Argument` + `_pack()` | `xp.CudaStructArguments` (`struct_name`, `fields`, `pack()`, repack on copy/unpickle, `cls.struct.declaration`/`to_header()`), `xp.CudaStruct.from_signature` to derive a struct from pyccel-style annotations |
| the two bundles per owner (`args_*` and `_pyccel_args_*`) | `xp.KernelArguments`: one object with `__host_args__()` (the pyccel instance) and `__cuda_args__()` (the packed struct), resolved by `Kernel` and `PyccelKernel`, so call sites never branch on the backend |
| Local `Array2D<double>` marker view | `Array2D<double>` view (pointer, shape, strides) from `cunumpy/array_view.cuh`; kernels write `markers(j, ip)` |
| the "reference or copy once" rule, written by hand | `xp.as_device_array(value, dtype, ndim)` |
| the parity test of PR 11 | `cunumpy.testing.assert_kernels_agree`, `KernelCatalog.parity_cases()`, `requires_cupy`, `backend` fixture |
| the device-helper test kernels of PR 10 | `cunumpy.testing.device_function_kernel(header, prototype)` |
| transfer check of PR 11 | `xp.count_transfers()`, `xp.assert_no_transfers()` |
| atomics, thread-index macros | `cunumpy/atomic.cuh`, `cunumpy/index.cuh` |
| one GPU per MPI rank | `xp.bind_local_device()`, `xp.require_cuda_aware_mpi()`, `xp.synchronize_for_mpi()` |

Steps (status in PR 13):

1. Depend on cunumpy 0.5.0 from PyPI in `pyproject.toml`. **Done.**
2. Delete `utils/kernel_backends.py`; the catalog `__init__.py` files, `Pusher` and `KernelSetup` use the cunumpy classes. **Done.**
3. The three argument classes subclass `PyccelStructArguments` and provide `__host_args__()`, becoming the single `args_*` object of their owner on both backends; the `_pyccel_args_*` bundles and the backend branches that select between them are gone. The pyccel class stays a plain compiled class built from the same arrays (it cannot inherit from anything). **Done; replaced in PR 16** by one pyccel and one CUDA class per argument type.
4. `pusher_args.cuh` is generated from the Python `fields` (`write_pusher_header()`); `test_generated_header` asserts the committed header equals the generated one. **Done.** Markers use `Array2D<double>` and spline coefficients use `Array3D<double>` from `cunumpy/array_view.cuh`; cunumpy packs both views and replaces struphy's own `array_view.cuh`.
5. Replace the hand-written parity, device-helper and transfer tests by the cunumpy helpers (`assert_kernels_agree`, `parity_cases()`, `device_function_kernel`, `assert_no_transfers`, `requires_cupy`). **Done.**

What this buys, beyond less code in struphy: scalar checks against the kernel signature, launch shapes for grid kernels, the include-hash compile cache, debug mode, and one argument object per owner instead of two.

## feectools

Struphy's FEEC data (Derham spaces, stencil vectors and matrices, the MPI ghost-region exchange) lives in
[feectools](https://github.com/struphy-hub/feectools). Its CUDA support is a stack of PRs on branches
`cuda-<n>-<topic>`, each targeting `devel-tiny` and reviewed commit by commit; `cuda-development` collects them:

The stack is set up like struphy's: each PR targets the previous PR's branch, upstream changes come in through
merge commits, and each PR's diff is only its own step. feectools has its own `CUDA_STRATEGY.md` (added in #90).

| feectools PR | Branch → base | What | Struphy needs it for |
|---|---|---|---|
| [#90](https://github.com/struphy-hub/feectools/pull/90) CUDA 1 | `cuda-development` → `devel-tiny` | feectools on the CuPy backend (stencil data are `xp` arrays; contains [#85](https://github.com/struphy-hub/feectools/pull/85)), `devel-tiny` merged in, cunumpy 0.5 (`CUNUMPY_BACKEND`, `cunumpy>=0.5.0, <0.6`) | `Derham` on CuPy (PR 7) and every struphy GPU test that builds a `Derham` |
| [#86](https://github.com/struphy-hub/feectools/pull/86) CUDA 2 | `cuda-2-mpi-sync` → `cuda-development` | MPI with device buffers (CUDA-aware MPI, `cunumpy.mpi.synchronize_for_mpi` before every MPI call) | runs on more than one rank on CuPy: ghost-region exchange, reductions |
| [#87](https://github.com/struphy-hub/feectools/pull/87) CUDA 3 | `cuda-3-device-binding` → `cuda-2-mpi-sync` | one GPU per MPI rank (`cunumpy.cuda.bind_local_device` before MPI starts) | multi-GPU runs |
| [#88](https://github.com/struphy-hub/feectools/pull/88) CUDA 4 | `cuda-4-device-kernels` → `cuda-3-device-binding` | stencil `dot`, `transpose`, `inner`, `axpy` as one folder per kernel (`linalg/kernels/stencil_<op>_<d>d/`, pyccel and CUDA side by side, `Kernel.from_folder`), parity and CPU-emulation tests | field solves in the time loop without host copies (e.g. Poisson and Ampère in Vlasov–Ampère) |

Open on the feectools side: a version bump before #90 merges into `devel-tiny` (the version check fails on 0.3.0),
the manual GPU run, and the 3D stencil kernels' assumption of unshifted `2p+1` diagonals (cunumpy views stop at 4D;
matrices that do not fit now raise `NotImplementedError` instead of giving wrong results). `Array5D`/`Array6D`
views in cunumpy remove that assumption and also unblock struphy's matrix accumulations.

**When.** Struphy follows the top of the stack through the `feectools` submodule since PR 17, so every later struphy
CUDA PR (and the first end-to-end model run) is tested against it. PR 18 and PR 19 do not depend on its changes:
they port struphy kernels, run on one rank, and are gated by the CPU emulation. Before the struphy CUDA stack is
merged into `devel`, the feectools stack is merged into `devel-tiny` (bottom up), released, and the submodule and
the `pyproject.toml` pin (today `feectools>=0.3.0, <=0.3.0`) point at that release again; the CI check
`pr-feectools-submodule` (submodule = latest `devel-tiny`) fails on the CUDA PRs until then, by design.

**Before merging the stack:** it imports `CudaKernel`, `CudaKernelVariants`, `bind_local_device` and
`synchronize_for_mpi` from the top level of cunumpy and requires `cunumpy>=0.3.0`. In cunumpy 0.5 these names are
deprecated (removed in 0.6): import them from `cunumpy.cuda` and `cunumpy.mpi`, and require `cunumpy>=0.5.0, <0.6`
like struphy.

**Mass-matrix preconditioners on CuPy** (`feec/preconditioner.py`, for #689). The Kronecker preconditioners
(`MassMatrixPreconditioner`) build their 1d mass matrices and 1d solvers
(`FFTSolver` for circulant, `SparseSolver` otherwise) on the host on every backend; the process-local 1d stencil
matrices (factors of the `KroneckerStencilMatrix`) and the diagonal scaling live on the device. Applying them makes
no host copies: `KroneckerLinearSolver` solves device data with dense inverses built once from the host 1d solvers
([feectools#96](https://github.com/struphy-hub/feectools/pull/96)). Tested with fake CuPy, emulated launches and
`assert_no_transfers` (`feec/tests/test_preconditioner_cupy.py`). `StiffnessPreconditioner` builds its 1d data the
same way, but `KroneckerSumSolver` (feectools 0.7.0) does not yet run on the device: its dense "solvers" hold device
matrices, from which `KroneckerLinearSolver` tries to build dense inverses on the host.

New feectools work for the GPU follows the same pattern: a `cuda-<n>-<topic>` PR, linked in the table above and
from the struphy tracking issue ([#650](https://github.com/struphy-hub/struphy/issues/650)).

## Porting order

Kernels are ported in the order that completes one model after the other on the GPU. Each step
lists only the kernels it adds; P = pusher, A = accumulation, E = marker evaluation. Status:
done (✓), in a PR (PR 14), blocked (⏸).

**Step 0 – Vlasov** (PRs 11–12, ✓): `push_eta_stage`, `push_vxb_analytic`, `push_vxb_implicit`, `reflect`.

**Geometry** (PR 18 ✓ for analytic mappings, PR 19 ✓ for spline mappings): `kernel_evaluate_pic`, `kernel_evaluate`, `kernel_pullpush_pic`, `kernel_pullpush` with the metric chain. Needed by every particle run on the GPU (weight initialization) and by the diagnostics. Since PR 19 every CUDA kernel accepts every mapping.

**Step 1 – Vlasov–Ampère, Vlasov–Maxwell, ColdPlasmaVlasov**

| # | Kernel | Type | Used by | Status |
|---|---|---|---|---|
| 1 | `push_v_with_efield` | P | `VlasovAmpereCoupling`, `PushVinForceField` | PR 14 |
| 2 | `charge_density_0form` | A (vector) | initial Poisson solve of these models | PR 14 |
| 3 | `vlasov_maxwell` | A (matrix + vector) | `VlasovAmpereCoupling` | ✓ (#688, see [notes](#vlasov_maxwell-implementation-notes)) |

**Step 2 – LinearVlasovAmpère/Maxwell (δf)**

| # | Kernel | Type | Used by | Status |
|---|---|---|---|---|
| 4 | `push_weights_with_efield_lin_va` | P | `EfieldWeightsCoupling` | PR 14 |
| 5 | `linear_vlasov_ampere` | A (matrix + vector) | `EfieldWeightsCoupling` | ✓ (#688) |

**Step 3 – Guiding center: ToyDrift, then DriftKineticElectrostaticAdiabatic.** The default
algorithm is `discrete_gradient_1st_order`; its chain comes first.

| # | Kernel | Type |
|---|---|---|
| 6 | `driftkinetic_hamiltonian` | E |
| 7 | `bstar_parallel_3form` | E |
| 8 | `unit_b_1form` | E |
| 9 | `push_gc_bxEstar_discrete_gradient_1st_order` | P |
| 10 | `gc_density_0form` | A (vector) — ToyDrift complete |
| 11 | `bstar_2form` | E |
| 12 | `push_gc_Bstar_discrete_gradient_1st_order` | P — DKEA complete |
| 13 | `grad_driftkinetic_hamiltonian` | E (Newton variants) |
| 14–15 | `push_gc_bxEstar_dg_1st_order_newton`, `push_gc_Bstar_discrete_gradient_1st_order_newton` | P |
| 16–17 | `push_gc_bxEstar_discrete_gradient_2nd_order`, `push_gc_Bstar_discrete_gradient_2nd_order` | P |
| 18–19 | `push_gc_bxEstar_explicit_multistage`, `push_gc_Bstar_explicit_multistage` | P |

These are the largest kernels. They are ported by hand like the others (decision for #690, see [Hand-written CUDA](#hand-written-cuda-decision-for-690)); `bstar_parallel_3form` (7) has its CUDA version.

**Step 4 – Hybrid MHD–kinetic 6D (current and pressure coupling)**

| # | Kernel | Used by | Status |
|---|---|---|---|
| 20 | `cc_lin_mhd_6d_1` (A) | `CurrentCoupling6DDensity` | ✓ |
| 21–23 | `push_bxu_Hcurl`, `push_bxu_Hdiv`, `push_bxu_H1vec` (P) | `CurrentCoupling6DCurrent` | ✓ |
| 24 | `cc_lin_mhd_6d_2` (A) | `CurrentCoupling6DCurrent` | ✓ |
| 25–27 | `push_pc_eta_stage_Hcurl`, `push_pc_eta_stage_Hdiv`, `push_pc_eta_stage_H1vec` (P) | `PushEtaPC` | ✓ |
| 28–29 | `push_pc_GXu` (P), `pc_lin_mhd_6d` (A) | `PressureCoupling6D` | ✓ |
| 30–31 | `push_pc_GXu_full` (P), `pc_lin_mhd_6d_full` (A) | `PressureCoupling6D` (full) | ✓ |
| – | `cc_lin_mhd_6d_1_mf`, `cc_lin_mhd_6d_2_mf`, `pc_lin_mhd_6d_mf`, `marker_operator_symm_dot`, `marker_operator_pressure_dot` (A, matrix-free) | the three coupling propagators with `matrix_free=True` | ✓ |

With these, every kernel of `LinearMHDVlasovCC` and `LinearMHDVlasovPC` has a CUDA version, see
[the notes](#hybrid-6d-linearmhdvlasovcc-linearmhdvlasovpc-implementation-notes).

**Step 5 – Hybrid 5D**

| # | Kernel |
|---|---|
| 32 | `gc_mag_density_0form` (A) |
| 33 | `cc_lin_mhd_5d_D` (A) |
| 34–36 | `cc_lin_mhd_5d_curlb` (A), `push_gc_cc_J1_Hdiv`, `push_gc_cc_J1_H1vec` (P) |
| 37–39 | `cc_lin_mhd_5d_gradB` (A), `push_gc_cc_J2_stage_Hdiv`, `push_gc_cc_J2_stage_H1vec` (P) |
| 40–43 | `cc_lin_mhd_5d_gradB_dg_init`, `cc_lin_mhd_5d_gradB_dg` (A), `push_gc_cc_J2_dg_init_Hdiv`, `push_gc_cc_J2_dg_Hdiv` (P) |
| 44 | `cc_lin_mhd_5d_M` (A) |

**Step 6 – Diffusion and SPH (last)**: `push_random_diffusion_stage` (needs device RNG),
`push_deterministic_diffusion_stage`; then, after box sorting runs on the device,
`sph_pressure_coeffs`, `sph_mean_velocity_coeffs`, `sph_viscosity_tensor`, `sph_isotherm_kappa`,
`push_v_sph_pressure`, `push_v_sph_pressure_ideal_gas`, `push_v_viscosity`, `div_u_weak_1form`.

Infrastructure that gates the steps, independent of the kernels: mappings are no gate any more (every CUDA kernel
accepts every mapping since PR 19); polar splines in `Derham` (#695) and MHD equilibria (#696) run on CuPy too. Multi-rank
marker sorting stays on the device since #712. Array views with more than 4 dimensions (all matrix accumulations write 6D
stencil matrix data) are in cunumpy since 0.6.1 (`Array6D`); `linear_vlasov_ampere` is the first kernel that uses them.

## Testing

- Every kernel with a CUDA version has a parity test (pyccel vs. CUDA, same inputs). Its cases are in `pic/tests/cuda_parity_cases.py`: `PARITY_CASES[name]` lists the cases, a plain `build(case)` that returns the kernel's arguments on the active backend, the tolerances and, if needed, the launch size. The GPU test hands them to cunumpy's `assert_kernels_agree`, the CPU emulation test runs them through the emulated CUDA kernel; `test_cuda_kernels_have_parity_cases` checks that every kernel with a CUDA version has cases. (PRs 15 and 16 first used one `<name>_test_args.py` with `make_args(backend, seed)` per kernel folder; that was test data in the source tree and was removed in PR 16.)
- Each device helper is tested against its pyccel version through a small test kernel (PR 10).
- CUDA tests are skipped when no GPU is available (`cunumpy.kernel_testing.requires_cupy`), so the normal CI keeps working. Until a GPU runner exists, the GPU tests are run by hand on an H100 before a PR that touches CUDA code is merged, and the PR description says so.
- Regression tests on the CPU (`pic/tests/test_pushers.py`, `pic/tests/test_kernel_setup.py`, the model tests, ...) must pass in every PR. Particle tests need an MPI launcher (`mpirun -n 1 pytest ...`).

## Open questions

- **Scalar types.** Members of the argument structs are checked when they are packed (PR 8). Scalars passed directly to a kernel (`dt`, `stage`) are not checked against the kernel signature: a Python `float` for an `int` parameter arrives wrong without an error. Either `CudaKernel` parses the `extern "C"` signature once and casts/checks (what cunumpy's `CudaKernel` does), or we accept it until the move to cunumpy. Until then: kernels take `double dt, int stage` in exactly this order, and the pyccel signature is the reference.
- **Kernel launch configuration.** One thread per marker with a fixed block size for now. Kernels over grid points (accumulation, FEEC) need their own launch sizes; `CudaKernel` needs a `grid`/`block` override (PR 12+), or cunumpy's.
- **Accumulation strategy.** Atomics vs. sort-then-reduce; see PR 12+. Decided by measurement on the first accumulation kernel.
- **Marker layout.** Decided (#707): the markers array is a C-ordered `n_cols × n_markers` array, one column per marker (struct-of-arrays), on both backends, see `struphy.pic.marker_layout`; it is indexed `markers[j, ip]` (pyccel) and `markers(j, ip)` (CUDA). Neighbouring threads (markers) read neighbouring addresses, and operations on one quantity (the pusher preamble, hole detection, masks in the diagnostics) touch only the rows involved. The pyccel kernels declare a plain `float[:, :]`; the marker count is `markers.shape[1]`, so every launch over markers passes `n_threads=args_markers.n_markers` (cunumpy's default inference takes the first axis of the first array). Arrays of evaluation points (`Domain`, `SplineFunction`, the equilibria) follow the same convention, `(k, n)` with the logical coordinates in rows 0 to 2. `n_markers_max` (the number of markers including holes) is a multiple of 32, so every row starts on a 256-byte boundary.
- **MPI + GPUs.** One GPU per MPI rank (`xp.bind_local_device()` before `MPI_Init`, with feectools#86/#87), and GPU-aware MPI for the marker exchange, so markers do not go through the host. The marker exchange in `Particles.mpi_sort_markers` uses device buffers since #698 (see [Marker exchange implementation notes](#marker-exchange-implementation-notes-698)); the SPH ghost-box exchange (`_sendrecv_markers_boxes`) does not yet.
- **Single-source alternatives.** Decided (#690): no code generation; every CUDA kernel is written by hand, see [Hand-written CUDA](#hand-written-cuda-decision-for-690).
- **Polar splines and MHD equilibria on the GPU** (left after PR 19): both run on CuPy now, polar splines since #695
  (see [Polar splines on CuPy](#polar-splines-on-cupy-695)) and MHD equilibria since #696 (see
  [MHD equilibria](#mhd-equilibria-on-cupy-696)).
- **GVEC/DESC fields on the device.** `GVECequilibrium` and `DESCequilibrium` still evaluate B, J, p and n through
  gvec/DESC on the host, one copy per call (#696). Plan: evaluate them once at setup on a grid, interpolate onto 3d
  tensor-product splines (`make_interp_spline` per axis + `NdBSpline`) and evaluate those on the device, with native
  evaluation kept as an option (`evaluate="spline" | "native"`), since this trades exactness for speed. Separate PR.

## MHD equilibria on CuPy (#696)

- **What failed.** Creating `AdhocTorus` (`q_kind` 1, 2: SciPy `quad`/`UnivariateSpline`), `AdhocTorusQPsi` (`odeint`,
  `fsolve`) and `EQDSKequilibrium` (`RectBivariateSpline` on `xp.linspace`) on CuPy; evaluating `GVECequilibrium` and
  `DESCequilibrium` (gvec/DESC got device arrays). The analytic equilibria already worked.
- **Splines on the device.** The splines of `AdhocTorus` (`q_kind` 1, 2), `AdhocTorusQPsi` and `EQDSKequilibrium`
  are fitted on the active backend with `xp.scipy.interpolate` (SciPy or `cupyx.scipy`, looked up at the point of use)
  and evaluated there, without host round trips (also at run time: `pic/base.py` evaluates `b_cart` and
  `pic/particles.py` `psi_r` at markers). Only the scalar setup steps run on the host, under
  `xp.use_backend("numpy")`: the `quad` loops, `odeint`/`fsolve`, the EQDSK file and the `minimize` for the magnetic
  axis (on a host copy of the flux spline, so the optimizer steps don't evaluate on the device).
  `RectBivariateSpline` is not in `cupyx.scipy`; with `s=0` it is the same spline as `make_interp_spline` along R, then
  along Z, as an `NdBSpline` (same knots, values and derivatives equal to round-off). `NdBSpline` extrapolates, so the
  points are clamped to the domain of the spline first, as `RectBivariateSpline` does.
- **Field-line tracing (`Tokamak`).** One batched Newton (secant) solve over all rays per flux surface
  (`xp.optimize.newton`, cunumpy#93) instead of one scalar `scipy.optimize.newton` per point; `psi` is evaluated on the
  active backend, so `Tokamak` runs its setup there. The small spline interpolation (`splu`, `kron_lusolve_2d`) and the
  other xi-parametrizations (a SciPy `root` per flux surface) run on the host. The control points agree with the
  scalar tracing to ~1e-12, and the tracing is 6-15x faster on the CPU too.
- **GVEC/DESC** `bv`, `jv`, `p0`, `n0`, `gradB1` go through `@xp.evaluate_on_host`: device arguments are copied to the
  host, evaluated on the NumPy backend, and the result is copied back, once per call (see the open question
  [GVEC/DESC fields on the device](#open-questions)).
- **Tests.** `fields_background/tests/test_equils_cupy.py` creates every equilibrium of `equils` on CuPy, evaluates
  the methods models call (meshgrid and markers, plus `psi`/`g_tor` with derivatives) and compares with NumPy: on a
  GPU, and without one on the fake CuPy, where the four geometry kernels run their pyccel version on the fake arrays'
  host buffers (`host_geometry_kernels`), since the fake CuPy cannot launch CUDA kernels. The fake `cupyx.scipy`
  (cunumpy#93) has only the `interpolate` names CuPy has, and the evaluation of every equilibrium except GVEC/DESC runs
  under `xp.profiling.assert_no_transfers()`. Still to check on a GPU: that CuPy's `UnivariateSpline` and `NdBSpline`
  agree with SciPy to the test's 1e-12 (the fake runs SciPy itself).
- **GVEC at markers (#715).** gvec evaluated the markers' `rho`, `theta`, `zeta` as a tensor grid, so `bv`/`jv` at N
  markers returned N x N x N arrays and `absB0` failed (on NumPy too). The coordinates are now passed as
  `xarray.DataArray`s with one shared dimension, which gvec evaluates point by point. Boozer coordinates
  (`use_boozer=True`) are computed per flux surface, so marker evaluation raises there. Test: `test_gvec_equil.py`.
- **Fake-CuPy child processes under MPI.** `run_fake_cupy_child` (`geometry/tests/test_domain.py`) starts the child
  only on rank 0 (under `mpirun` every rank used to start the same child at once; on CI one of the two concurrent GVEC
  children died with SIGILL and no output), with `faulthandler` and one OpenMP thread, and a failure reports the
  signal and the end of stdout and stderr (gvec writes its Fortran messages to stdout).

## Hand-written CUDA (decision for #690)

**Decision: all CUDA kernels are written by hand, as `<name>_cuda.cu` next to the pyccel kernel, like every kernel
so far. Kernels are not generated from the pyccel source (no numba, `cupyx.jit` or other code generation).**

To decide, one guiding-center kernel, `bstar_parallel_3form` (step 3, #7: drift-kinetic B*∥ as a 3-form; mapping
Jacobian, two 0-form spline evaluations, weighted average of old and new marker positions), was ported by hand
(`pic/pushing/kernels/bstar_parallel_3form/bstar_parallel_3form_cuda.cu`, one to one with pyccel) and through a
numba.cuda prototype generator. The prototype was removed after the decision. The reasons:

1. **The shared part is already written.** What a generator would save is mostly the helper chain (mappings,
   metric, splines, linear algebra, boundary conditions), which PRs 10–19 have already ported and tested by hand.
   What is left per kernel is its body: for `bstar_parallel_3form` 36 lines that read like the pyccel code, plus one
   5-line helper (`eval_0form_spline_mpi`).
2. **A generator is a second compiler to maintain**, and its mistakes are silent (array lengths that change when a
   size is known only at run time; it cannot tell which writes need atomics, so accumulation kernels would race).
   The prototype translated only 31 of the 60 pusher and accumulation entry kernels.
3. **It does not fit the infrastructure.** Structs, signature checks in `CudaKernel`, the compile cache, debug
   mode, `assert_kernels_agree`, the CPU emulation of the real source and the transfer checks are all built for
   CUDA C++ source. numba does not accept the C structs and would need a second launch and test path, plus about
   175 MB of dependencies.
4. **Drift between pyccel and CUDA** (the main argument for one source) is caught by the parity cases: a change to a
   pyccel kernel that is not made in its `.cu` fails `test_emulated_parity` in the normal CI.

The port of `bstar_parallel_3form` stays, with 14 parity cases in `pic/tests/cuda_parity_cases.py`: one per mapping
(all analytic and four spline mappings), α = 1, 0 and mixed, so the evaluation point wraps around in `mod(eta, 1)`
(Fortran `MODULO`, `eta - floor(eta)` in CUDA), a negative `eta_n`, a hole and two output columns. The CPU emulation
agrees with pyccel to 5.7·10⁻¹⁴.

## PR 10 implementation notes

Device headers now provide Cuboid Jacobians, matrix inversion/vector products,
spline span and N/D basis evaluation (degrees 1–8), and per-marker boundary
conditions. `DerhamArgs` carries knot lengths because raw device pointers have
no shape. Argument construction checks spline degrees and the current device.
GPU parity tests cover non-block-aligned batches, domain endpoints, and mixed
boundaries. H100 struct and helper validation is still required; the development
workspace is macOS and has no CUDA device.

## PR 11 implementation notes

`push_eta_stage` now has a CUDA implementation for Cuboid. Both signatures take
an explicit final `n_stages` argument because a raw CUDA tableau pointer has no
length. PushEta prepares tableau arrays once; Pusher passes the current marker
count at launch and rejects unsupported mappings during setup. Empty launches
are no-ops. Catalog parity tests require a factory for every ported kernel and
cover holes, boundary particles, Euler/RK4 and periodic/reflect/remove boundaries.
The single-rank pusher test guards host array conversions after warmup.
H100 execution and the two-rank no-transfer requirement remain unverified;
existing MPI sorting still synchronizes dynamic counts with the host.

## PR 12 implementation notes

Scoped to the Vlasov model: both magnetic rotation algorithms now have CUDA
versions, using tensor-product N/D spline evaluation and strided coefficient
views. Reflection and spline evaluation are called like every other kernel: the
owning class builds a `Kernel(PyccelKernel(...), CudaKernel.from_file(...))` pair in
its `__init__` and calls it with the same arguments on both backends.
`Particles` builds the `reflect` pair when a direction has reflecting boundaries
and calls it as `reflect(markers, args_domain, outside_inds, axis)` (issue #675);
CUDA receives marker and integer-index array views, so it needs neither a marker
argument bundle nor a separate index count. The Cuboid-only check of the CUDA
version is done once, when the particles are created.
`SplineFunction` builds the `eval_spline_mpi_markers`, `eval_spline_mpi_matrix` and
`eval_spline_mpi_sparse_meshgrid` pairs and, once per component, the arguments
`(kind, pn, tn1, tn2, tn3, starts)` as arrays of the active backend, which both
versions take unchanged; spline degrees outside 1–8 are rejected there on CuPy.
CUDA array views carry coordinate, coefficient and output shapes/strides;
sparse grids are evaluated directly without broadcasting or flattening coordinates.
The `_evaluate_cuda` helper and its separate CUDA argument convention are removed
(issue #674).
Accumulation is deliberately left for the next Vlasov–Ampere/Maxwell step.
GPU tests are provided but not run here, at the maintainer's request.

## PR 13 implementation notes

Struphy's dispatch code (`utils/kernel_backends.py`, `kernel_arguments/array_view.cuh`) is
deleted; `cunumpy.kernels` and `cunumpy.cuda` replace it. Every `CudaKernel` is built with
`CUDA_OPTIONS`, so it knows the three structs and has the struphy source root on its include
path. The argument classes check dtype, contiguity and device of each owner array without
copying; `CudaDomainArguments` sets `host_copies = True` because geometry evaluations on the
CuPy backend still call pyccel with host copies. pyccel getters return a new NumPy view of the
same buffer on every access, so tests compare data pointers, not object identity.
`from cunumpy import PyccelKernel` is deprecated in cunumpy 0.5 (removed in 0.6); all imports use
`cunumpy.kernels`. GPU tests are provided but not run here (no CUDA device on the development
machine).

## PR 14 implementation notes

`accum_kernels.py` and `accum_kernels_gc.py` are split into `pic/accumulation/kernels/<name>/`
(16 kernels) with a catalog, like `pic/pushing` in PR 9; models and propagators take
`accum_catalog["<name>"]`. `Accumulator` and `AccumulatorVector` select the kernel once, as
`Pusher` does, and launch CUDA kernels with one thread per marker row (the pyccel loop runs over
all rows and skips holes). The CUDA fillers (`filler_kernels.cuh`) add with `cunumpy_atomic_add`;
the summation order differs from the serial loop, so GPU parity uses `rtol=1e-12`.
`push_v_with_efield`'s last parameter is renamed from `const` (a C++ keyword) to `const_factor`;
callers pass it positionally.

Without a GPU, `test_cuda_emulation.py` compiles each CUDA kernel as C++ (cunumpy's
`emulate_cuda_kernel`) and compares it with pyccel. cunumpy's emulator does not take struct
parameters, so `pic/tests/cuda_emulation.py` emulates a generated wrapper that takes the struct
fields one by one and rebuilds the structs. Emulation runs threads serially, so it does not test
races; with Cuboid's diagonal Jacobian it cannot catch a transposed `DF`.

Blocked: `vlasov_maxwell` and `linear_vlasov_ampere` accumulate into 6D stencil matrix data, and
cunumpy's views stop at `Array4D`. Adding `Array5D`/`Array6D` in cunumpy unblocks every matrix
accumulation. GPU tests are provided but not run here.

## PR 15 implementation notes

The kernels are plain imports now. Each of the 59 kernel folders declares its kernel in its
`__init__.py` with `Kernel.from_folder(__name__, structs=CUDA_STRUCTS)`; importing one kernel no longer
imports all 43 compiled modules of a package. `kernels/__init__.py` is documentation only.

A `Kernel` calls the version of the active backend itself, so `Pusher`, `KernelSetup`, the
accumulators, `SplineFunction` (spline evaluation) and `Particles` (reflection) keep the `Kernel` and call it. `prepare_kernel()` (in `utils/cuda_arguments.py`) checks it
at setup instead of `get_kernel()`: on CuPy a kernel without CUDA version raises there, and the CUDA kernel
is compiled. Launch sizes are not passed any more where cunumpy infers them: the first array of a pusher
or accumulation call is `args_markers.markers`, so one thread per marker row. `KernelSetup` passes
`n_threads=args_markers.n_markers` because its first array is `alpha`; `reflect` and the spline evaluation
pass theirs explicitly. (Since #707 the marker array has one column per marker, and pushers and accumulators
pass `n_threads=args_markers.n_markers` too.)

Parity tests follow cunumpy's convention (replaced in PR 16 by `pic/tests/cuda_parity_cases.py`): `<name>_test_args.py` in the kernel folder defines
`make_args(backend, seed)`; struphy adds `CASES` (the test cases, selected by `seed`) and the tolerances.
`test_cuda_parity.py` runs `check_parity` for every case of every kernel with a CUDA version, and
`test_cuda_emulation.py` runs the same cases through the CPU emulation. Tests that go through all kernels
build a `KernelCatalog.from_package` of each package; `test_folders_declare_their_kernels` checks that
the folders declare the same kernels.

Built and tested against cunumpy `devel` (`d2e9235`).

## PR 16 implementation notes

The argument classes come in pairs, one for each backend:

| CPU (pyccel) | GPU (CUDA struct) |
| --- | --- |
| `pusher_args_kernels.MarkerArguments` | `pusher_args_cuda.CudaMarkerArguments` (`MarkerArgs`) |
| `pusher_args_kernels.DerhamArguments` | `pusher_args_cuda.CudaDerhamArguments` (`DerhamArgs`) |
| `pusher_args_kernels.DomainArguments` | `pusher_args_cuda.CudaDomainArguments` (`DomainArgs`) |
| `local_projectors_args_kernels.LocalProjectorsArguments` | `local_projectors_args_cuda.CudaLocalProjectorsArguments` (`LocalProjectorsArgs`) |
| `spline_args_kernels.SplineArguments` | `spline_args_cuda.CudaSplineArguments` (`SplineArgs`) |

The two classes of a pair take the same constructor arguments and have the same attributes; the CUDA struct
adds only derived members that CUDA pointers cannot carry (`n_markers` is also a pyccel attribute; `nt1`,
`nt2`, `nt3` are the knot lengths) and leaves out the pyccel scratch arrays (`bn1`, ..., `bd3`), which are
per-thread arrays in the kernels. `test_argument_classes_correspond` checks this for every pair. The CUDA
classes subclass cunumpy's `CudaStructArguments`, accept only CuPy arrays and pack their struct in the
constructor; the pyccel classes are unchanged.

`Particles`, `Derham`, `Domain` and the local projectors create one of the two classes, depending on the
backend, so on NumPy `args_markers` is a `MarkerArguments` and pyccel kernels receive it as it is. There
are no host copies and no `__host_args__()` any more. Every kernel that takes argument objects is called
through `Kernel(PyccelKernel(...))`, built at the call site where the owner is pickled (`Kernel` objects
cannot be pickled) and kept by `Pusher`, `KernelSetup`, the accumulators, reflection and the spline
evaluation; a kernel without a CUDA version raises `NotImplementedError` when it is called on CuPy.
`prepare_kernel()` (PR 15) is removed: kernels are no longer checked or compiled at setup, CUDA kernels
compile on their first call. When to compile them (e.g. once at simulation start) is decided later. (Since
struphy#704 they are compiled at setup, see [Compiling at setup](#compiling-the-cuda-kernels-at-setup-struphy704).)

Consequence: geometry evaluations (`Domain.__call__`, `jacobian_det`, `pull`/`push`, ...) have no CUDA
version yet and raise on CuPy. `Particles` evaluates `jacobian_det` when it initializes weights, so
**particle runs on the CuPy backend fail at setup until the geometry evaluation kernels are ported**. Next
step: CUDA versions of `kernel_evaluate_pic`, `kernel_evaluate` and the pull/push kernels for `Cuboid`.

`CudaLocalProjectorsArguments` is not used by any CUDA kernel yet; local projectors are rejected on the
CuPy backend by `Derham`.

`SplineFunction` creates one `SplineArguments` (`CudaSplineArguments` on CuPy) per component, holding `kind`,
`pn`, `tn1`, `tn2`, `tn3` and `starts`; the three `eval_spline_mpi_*` entry kernels take it as `args_spline`
instead of six loose arguments (#678), and pass it on to the device helper `eval_spline_mpi`.

### Kernel folders

Every kernel that Python code calls with argument objects now lives in its own folder, like the pusher and
accumulation kernels since PR 9/14: `<package>/kernels/<name>/` with `<name>_kernels.py` (pyccel),
`<name>_cuda.cu` (if ported) and an `__init__.py` that declares
`<name> = Kernel.from_folder(__name__, structs=CUDA_STRUCTS)`. The code imports the kernel and calls it, with
no `Kernel(PyccelKernel(...))` at call sites. New packages: `pic/diagnostics/kernels` (marker energies,
moments, guiding-center coordinates, from `pic/utilities_kernels.py`), `pic/sph/kernels` (from
`pic/sph_eval_kernels.py`), `bsplines/kernels` (`eval_spline_mpi_markers/_matrix/_sparse_meshgrid`, from
`bsplines/evaluation_kernels_3d.py`), `geometry/kernels` (`kernel_evaluate(_pic)`, `kernel_pullpush(_pic)`),
`feec/kernels` (`hybrid_weight`) and `feec/local_projectors/kernels`; `reflect` joins `pic/pushing/kernels`.
Only entry kernels moved; the `@pure` helpers they call stay in the shared modules and are imported from
there.

The CUDA spline evaluation is split accordingly: the shared device function `eval_spline_mpi` is in
`bsplines/evaluation_kernels_3d.cuh`, and each folder has its `__global__` kernel. All packages are in
`test_cuda_parity.PACKAGES`, so their signatures are checked, and every CUDA kernel has a parity test and a
CPU emulation test; the parity cases set the launch size where it is not one thread per row of the first array
(spline evaluation on grids, `reflect`).

The parity-test inputs moved out of the kernel folders: the `<name>_test_args.py` modules (one per CUDA kernel since
PR 15, `make_args(backend, seed)` plus module-level `CASES`, `RTOL`, `N_THREADS`) were test data in the source tree.
They are replaced by one test module, `pic/tests/cuda_parity_cases.py`: `PARITY_CASES[name]` holds the cases, a plain
`build(case)`, the tolerances and the launch size. `test_cuda_parity.py` passes them to cunumpy's
`assert_kernels_agree` (one test per case), `test_cuda_emulation.py` to the CPU emulation, and
`test_cuda_kernels_have_parity_cases` checks that the CUDA kernels and the parity cases match.

## Compiling the CUDA kernels at setup (struphy#704)

`Simulation.run()` calls `Simulation.compile_cuda_kernels()` after `allocate()`, in the profiling region
`setup: compile cuda kernels`, so that no CUDA kernel compiles in the first time step. The kernels come from
`Simulation.kernels()`, which collects the `kernels()` of the owners that keep and call them: `Domain` (the four
geometry kernels), `Derham` (the three spline evaluation kernels and feectools' `stencil_{dot,transpose,inner,axpy}_3d`),
`Particles` (`reflect` if an axis reflects), and every propagator of the model. `Propagator.kernels()` collects
by default from the propagator's attributes: `Kernel`s kept as attributes and the `kernels()` of `Pusher` (pusher
kernel and its `KernelSetup`s), `KernelSetup`, `Accumulator` and `AccumulatorVector`, also inside lists, tuples
and dicts (`utils/kernel_compilation.collect_kernels`). A propagator that calls a kernel it does not keep
overrides `kernels()`. Diagnostics kernels and the initial solves are not listed; they run during the setup.

Fail fast: on CuPy, if a listed kernel has no CUDA version, `compile_cuda_kernels()` raises
`NotImplementedError` naming all of them, before anything is compiled (e.g. a model
that pushes with `push_bxu_Hdiv`). On NumPy it does nothing. A test runs a model for one step on NumPy and checks that every
`Kernel` called in the time loop is listed.

**Declared kernel outputs (#342).** Each kernel folder's `__init__.py` declares the arguments its kernel writes
to, by position, as `OUTPUTS` and passes them to cunumpy (`Kernel.from_folder(..., host_options={"outputs":
OUTPUTS})`), the 16 FEEC assembly kernel folders of #411 (`feec/kernels/kernel_*`, `surface_kernel_3d_*`,
`assemble_dofs_for_weighted_basisfuns_*d`) included. Scratch arrays inside argument objects (`DerhamArguments.bn1`,
...) are not outputs. On the CuPy fallback only the outputs are copied back to the device; the GPU parity test
(`assert_kernels_agree`) compares only the outputs; `test_declared_outputs` checks on the NumPy backend that a kernel
changes its outputs and no other argument, and the CPU emulation test checks the same for the CUDA kernel.
`KernelCatalog.from_package` does not see the folders' `OUTPUTS`, so `test_cuda_parity` takes the kernels from the
folders (`DECLARED`). A new kernel folder declares `OUTPUTS` (`test_kernels_declare_outputs`).

## PR 18 implementation notes

Geometry evaluation runs on the GPU for every analytic mapping (`kind_map` 10–12, 20–22, 30–32).

- **Device helpers, ported one to one.** `f` and `df` of each mapping are in `geometry/domains/<name>/<name>_cuda.cuh`
  next to `<name>_kernels.py` (same function names and arguments as pyccel; `pi` comes from
  `geometry/domains/constants_cuda.cuh`). `geometry/evaluation_kernels.cuh` has the `kind_map` switch for `f`/`df` and
  `det_df`, `df_inv`, `g`, `g_inv`, `select_metric_coeff` with the pyccel arguments, including the `tmp` arrays and the
  `avoid_round_off` zeroing per mapping. `geometry/transform_kernels.cuh` has `pull`, `push` and `tran`.
  `linear_algebra/linalg_kernels.cuh` gains `matrix_matrix` and `matrix_inv_with_det`, and `matrix_inv` now computes
  the determinant with `det()` like pyccel (it used a different expansion, which differed in round-off). Spline
  mappings (`kind_map` 0–2) trap on the device.
- **Entry kernels.** `<name>_cuda.cu` in the four `geometry/kernels/<name>/` folders, same arguments in the same order.
  `kernel_evaluate_pic` and `kernel_pullpush_pic` launch one thread per marker, passed as
  `n_threads=markers.shape[1]` (the markers have one column per marker since #707). `kernel_evaluate` and `kernel_pullpush` launch one thread per grid point (`n_threads=n1 * n2 * n3`).
  `kernel_evaluate`'s `mat_f` has five dimensions, more than cunumpy's views, so it is a C-contiguous `double*`.
- **`n_inside`.** The pyccel `_pic` kernels compact the rows of inside markers (`remove_outside=True`) and return their
  number; a CUDA kernel returns nothing, and compaction needs a prefix count over all markers. `Domain` therefore
  calls both kernels with `remove_outside=False` (one output row per marker; `a` gets one row per marker, inside
  values scattered when it had none for outside markers) and removes the rows of outside markers itself with
  `inside_logical_cube(markers)` (`geometry/base.py`), on both backends, so NumPy and CuPy produce identical outputs
  and the return value is not used. The CUDA kernels still implement `remove_outside=True` and `a` without holes
  exactly (each thread counts the inside markers before its row), so they fill the arrays like pyccel for every input;
  this costs O(N²) and is not used by struphy.
- **Spline mappings are rejected on CuPy.** The Cuboid-only checks in `Pusher`, `_accumulation_kernel` and `Particles`
  (reflection) are replaced by `check_mapping_on_device` (`utils/cuda_arguments.py`), which raises
  `NotImplementedError` for `kind_map` < 10 on CuPy and points to PR 19; `Domain`'s evaluations call it too. CuPy
  particle runs work again for analytic mappings (weight initialization evaluates `jacobian_det`).
- **Tests.** The parity cases (in `pic/tests/cuda_parity_cases.py`) loop over ten domains, all analytic mappings with
  non-default parameters and `HollowTorus` with both angle parametrizations (`analytic_domains()` in
  `pic/tests/kernel_test_args.py`): `kernel_evaluate_pic` 49 cases (F, det(DF), DF^(-1), G^(-1) for every mapping,
  identity, DF and G for three), `kernel_evaluate` 20 (full and sparse meshgrids, every coefficient), and
  `kernel_pullpush_pic`/`kernel_pullpush` 24 each (every `kind_fun` of pull, push and tran, mappings cycling, `a`
  with and without holes, `remove_outside` both ways); tolerances `rtol = atol = 1e-10`. All of them run in the CPU
  emulation, which now catches a wrong or transposed `DF` (checked by perturbing an off-diagonal entry of Colella's
  `DF`). `test_device_helpers.py` compares `f`, `df`, `det_df`, `df_inv`, `g`, `g_inv` (both `avoid_round_off`) and
  `pull`/`push`/`tran` (every `kind_fun`) with pyccel for every analytic mapping, and `test_kernel_backends.py`
  evaluates `jacobian_det`, `jacobian_inv`, `metric`, `pull` and `push` on CuPy against NumPy. These GPU tests have
  not run on an H100; the device-helper tests were run through the CPU emulation while developing.
- **PR 19** adds the spline mappings: array views for `ind1..3` and `cx/cy/cz` in `DomainArgs`, spline-mapped domains
  on CuPy, device versions of `spline_3d(_df)`, `spline_2d_straight(_df)`, `spline_2d_torus(_df)` in the `kind_map`
  switch, and spline mappings in the parity arguments; `check_mapping_on_device` then goes away.

## PR 19 implementation notes

Every mapping runs on the GPU: the spline mappings (`kind_map` 0–2) join the analytic ones of PR 18.

- **Array views in `DomainArgs`.** The knots are `Array1D<double> t1..t3`, the spline indices
  `Array2D<long long> ind1..3` and the control points `Array3D<double> cx/cy/cz`. The knots are views too (not
  planned): `find_span` needs `len(t)`, which a pointer does not carry (`DerhamArgs` has `nt1..nt3` for this); with
  views the struct describes itself. `CudaDomainArguments` checks the number of dimensions and, for `kind_map` 0–2,
  that the degrees are at most `MAX_SPLINE_DEGREE` (8). The pyccel `DomainArguments` is unchanged.
- **Spline-mapped domains on CuPy.** They could not be created: `interp_mapping` (`geometry/base.py`) builds the
  knots, Greville points and collocation matrices with `xp` and solves with SciPy sparse, so on CuPy
  `bsplines.greville` already failed (`xp.around` of a Python list), and SciPy would have got device arrays; `Tokamak`
  creates an `EQDSKequilibrium`, whose `RectBivariateSpline` gets device arrays from `xp.linspace`. Both are one-time
  setup on the host: `interp_mapping` and the `Tokamak` setup (default equilibrium and field-line tracing) run on the
  NumPy backend, and the control points are copied to the active backend once. Found and tested without a GPU with
  cunumpy's fake CuPy (`CUNUMPY_FAKE_CUPY=1`), which rejects host/device mixing like CuPy.
- **Still host-only.** `EQDSKequilibrium` cannot be created on CuPy (a `Tokamak` on CuPy takes an equilibrium created
  on the NumPy backend, or builds its default one there; fixed in #696). Polar splines: `PolarExtractionBlocksC1` builds SciPy sparse
  matrices from the control points, and the polar extraction operators apply them to the stencil data, which lives on
  the device on CuPy; `Derham` raised `NotImplementedError` for `polar_splines=True` on CuPy (resolved in #695, see
  [Polar splines on CuPy](#polar-splines-on-cupy-695)).
- **Device helpers.** `b_splines_slim`, `b_der_splines_slim` (`bsplines/bsplines_kernels.cuh`), `evaluation_kernel_2d`
  (`bsplines/evaluation_kernels_2d.cuh`), `evaluation_kernel_3d` (`bsplines/evaluation_kernels_3d.cuh`) and the six
  spline mappings in `geometry/spline_mappings_kernels.cuh`, with the pyccel names and arguments (`const DomainArgs&`
  for `args`, `Array2D<long long>` for `ind1..3`, `df_out` as nine row-major entries like `df`). The slices
  `ind1[span1 - degree[0], :]` and `args.cx[:, :, 0]` are views built by two small helpers (`spline_index_row`,
  `first_plane`); they would fit into cunumpy's `array_view.cuh` as `Array2D::row(i)` and `Array3D::plane(k)`.
- **Wiring.** The `kind_map` switch of `f`/`df` (`geometry/evaluation_kernels.cuh`) calls them for `kind_map` 0–2, as
  pyccel's `evaluation_kernels.f`/`df` do; the `avoid_round_off` cases of `df_inv`, `g`, `g_inv` for `kind_map` 1 and 2
  were already ported in PR 18. The trap remains for unknown identifiers. `check_mapping_on_device` and its calls in
  `Domain`, `Pusher`, the accumulators and reflection are removed.
- **Tests.** `geometry_domain(index)` in `pic/tests/kernel_test_args.py` adds four spline mappings after the ten
  analytic ones: `IGAPolarCylinder` (`kind_map` 1), `IGAPolarTorus` with straight field lines and `Tokamak` with its
  default EQDSK equilibrium (`kind_map` 2), and a 3d spline of a twisted torus (`kind_map` 0); DESC and GVEC are too
  slow to build in the parity tests (the 3d spline covers `kind_map` 0). They are added to the `CASES` of the four
  geometry kernels (`kernel_evaluate_pic` 74, `kernel_evaluate` 28, `kernel_pullpush_pic` and `kernel_pullpush` 36
  each), to the metric and transform device-helper tests and to `test_geometry_evaluation_on_cupy`. The metric and
  transform device-helper tests also run by CPU emulation now (`test_emulated_metric_helpers`,
  `test_emulated_transform_helpers`). The spline mappings themselves are compared with pyccel at the pole and the
  boundaries (`test_spline_mapping_helpers` and `test_emulated_spline_mappings`, cases in
  `geometry/tests/spline_mapping_cases.py`; the emulation agrees to the last bit), and the CUDA domain arguments of
  the spline-mapped domains on CuPy (`test_cuda_args_domain`, and `test_cuda_args_domain_fake_cupy` without a GPU).
  The GPU tests have not run on an H100; the CPU emulation and the CPU regression tests are the gate.
- **Parity cases.** The spline mappings are added to the geometry kernels' entries of `pic/tests/cuda_parity_cases.py`
  (the per-folder `<name>_test_args.py` modules were replaced by that module in PR 16).

## Marker exchange implementation notes (#698)

- `Particles._sendrecv_markers` on CuPy (`_sendrecv_markers_device`): the rows to send (gathered on the device per
  destination) and one device receive buffer go to `Isend`/`Irecv` through `xp.mpi.mpi_buffer`, i.e. directly after
  `synchronize_for_mpi` with CUDA-aware MPI, staged through (pinned) host memory otherwise (with a warning, once).
  Rows from rank `i` arrive in a contiguous slice of the receive buffer; one device scatter fills the holes.
  Zero-count messages are skipped (both sides know the counts). The NumPy path is unchanged.
- Whether MPI is CUDA-aware: the answer recorded by `xp.mpi.mpi_is_cuda_aware()`/`set_mpi_cuda_aware()`, else a
  collective probe of `mpi_comm` at the first exchange (`mpi_sort_markers` is collective).
- Counts: `send_info`/`recv_info` are small NumPy arrays on every backend. The send counts are sizes of `nonzero`
  results, which are host integers already (CuPy synchronizes to size them), so the `Alltoall` of the counts needs no
  copy. Uniform `alpha` is a Python scalar (no host-to-device copy of a 3-vector).
- Tests: `pic/tests/test_sorting_device.py` sorts the same markers on NumPy and on CuPy over all ranks and compares
  the marker arrays; with CUDA-aware MPI no transfer (`count_transfers`) and no implicit host read of a device array
  during the exchange, staged: one `to_host` per non-empty send and one `to_device`. Without a GPU it runs on the fake
  CuPy (`mpirun -n N env CUNUMPY_FAKE_CUPY=1 pytest --with-mpi pic/tests/test_sorting_device.py`, in the PIC MPI
  workflow); the GPU variant has not run (no GPU here).

## `linear_vlasov_ampere` implementation notes

The first matrix accumulation on the GPU (part of #688, tracked in #650): `linear_vlasov_ampere`, the accumulation of
`EfieldWeightsCoupling` in `LinearVlasovAmpereOneSpecies` (step 2 of the [porting order](#porting-order)).

- **6D views.** The six blocks `mat11, mat12, mat13, mat22, mat23, mat33` are `Array6D<double>` (cunumpy 0.6.1, strided,
  like the `Array3D<double>` vectors); `cunumpy.kernels.CudaKernel` packs the `StencilMatrix._data` blocks without
  copying them. `f0_values` is a `const double*`, as in `push_weights_with_efield_lin_va`.
- **Device helpers, one to one.** `filler_kernels.cuh` gets `fill_mat` and `fill_mat_vec` next to `fill_vec`,
  `particle_to_mat_kernels.cuh` gets `m_v_fill_b_v1_symm` next to `vec_fill_b_v0`, and `linalg_kernels.cuh` gets
  `outer`; same names, arguments and loop order as pyccel (`starts` and `pads` are `const long long*`). Every addition
  into matrix or vector data is a `cunumpy_atomic_add`, as in `charge_density_0form`; the spline values pyccel keeps
  in `args_derham.bn1, ..., bd3` are in the thread-local `SplineScratch`. Of the remaining `m_v_fill_*`/`mat_fill_*`
  fillers, each one is ported with the first kernel that calls it.
- **Kernel.** `linear_vlasov_ampere_cuda.cu`: same arguments in the same order as pyccel, one thread per marker row,
  holes and boundary particles skipped; `df`, `matrix_inv`, `matrix_vector`, `outer`, then `m_v_fill_b_v1_symm`. The
  3 x 3 `filling_m` is nine row-major entries; the CUDA-only `factor` is pyccel's `f0_values[ip] / (markers[7, ip] *
  n_markers_tot)`, computed once as pyccel does.
- **`Accumulator` on CuPy.** Nothing in `Accumulator` had to change: on the CuPy backend `StencilMatrix._data` and
  `StencilVector._data` are device arrays (feectools allocates them with `xp`), the accumulator zeroes them in place and
  passes the same arrays to the kernel; `exchange_assembly_data`, `update_ghost_regions`, the transposed blocks of the
  symmetric matrix (`StencilMatrix.transpose`, a CUDA kernel in feectools), the scaled operator of `SchurSolver` and its
  `dot` all work on them. `test_accum_matrix_cupy.py` checks this against NumPy: the kernel data are the blocks' data
  (no copies), the nine arrays, the dense blocks, the accumulated vector, `BC.dot(x)` and three CG iterations of the
  Schur solve agree, and nothing is copied to the host from the accumulation to `BC.dot(x)`. On a GPU it runs with
  `assert_no_transfers` (not run yet); without one it runs in a subprocess on cunumpy's fake CuPy, with every
  `CudaKernel` launch emulated on the CPU in place on the fake device arrays (`emulated_launches()` in
  `pic/tests/cuda_emulation.py`; struphy's and feectools' kernels, struct arguments included). This would fit into
  cunumpy (fake CuPy with emulated launches).
- **Found, not fixed here.** feectools' `StencilVector.inner` returns its result on the host (`xp.to_numpy`), so each
  inner product of the CG solve copies a scalar from the device; the Schur solve is therefore outside the transfer
  guard. `MassMatrixPreconditioner`, the default preconditioner of `EfieldWeightsCoupling`, cannot be created on CuPy
  (`is_circulant` asserts a host array; the device Kronecker solve is a separate PR). `LinearVlasovAmpereOneSpecies`
  end to end on the GPU (#689) also needs the feectools stencil 6D views and device Kronecker solve PRs and the first
  H100 run (#687).
- **Tests.** Parity cases `PARITY_CASES["linear_vlasov_ampere"]`: 129 markers (a hole and a boundary particle) in
  Cuboid, Colella, HollowTorus and a 3d spline mapping, data shaped like the real accumulation matrices of clamped
  splines of degrees 2, 3, 1 on 8 cells (`v1_symm_accumulation_data()` in `pic/tests/kernel_test_args.py`);
  `rtol = 1e-12`, `atol = 1e-10` (atomics change the summation order; the entries reach 1e4). The CPU emulation agrees
  with pyccel to round-off and catches a transposed `DF`. `m_v_fill_b_v1_symm` is compared with pyccel through a
  wrapper kernel (`test_v1_symm_filler` on a GPU, `test_emulated_v1_symm_filler` by emulation). GPU tests have not run
  on an H100.

## `vlasov_maxwell` implementation notes

The accumulation of `VlasovAmpereCoupling` in `VlasovAmpereOneSpecies` and `VlasovMaxwellOneSpecies` (step 1, #3 of
the [porting order](#porting-order); part of #688).

- **Kernel.** `vlasov_maxwell_cuda.cu`: same arguments in the same order as pyccel, one thread per marker row; `df`,
  `matrix_inv`, `transpose`, `matrix_matrix`, `matrix_vector`, then `m_v_fill_b_v1_symm` with
  `A_p = w_p DF^{-1} DF^{-T}` and `B_p = w_p DF^{-1} v_p`. As in pyccel, only holes are skipped: boundary particles
  (`markers[-1, ip] == -2`) are accumulated (unlike `linear_vlasov_ampere`).
- **Device helpers.** `fill_mat`, `fill_mat_vec` (`filler_kernels.cuh`) and `m_v_fill_b_v1_symm`
  (`particle_to_mat_kernels.cuh`) with atomic adds into `Array6D<double>`/`Array3D<double>` data, byte-identical to the
  ones of the `linear_vlasov_ampere` PR (#705), as are `v1_symm_accumulation_data()` and the `m_v_fill_b_v1_symm`
  wrapper tests.
- **Tests.** `PARITY_CASES["vlasov_maxwell"]`: 129 markers (a hole, a boundary particle) in Cuboid, Colella,
  HollowTorus, ShafranovDshapedCylinder and a 3d spline mapping; the CPU emulation agrees with pyccel to 7e-12 at
  entries up to 6e5 (spline mapping) and fails for a transposed `DF`, skipped boundary particles or unskipped holes.
  `rtol = 1e-12`, `atol = 1e-8` for the GPU's atomic summation order. GPU tests have not run on an H100.
- **Still missing for the models end to end on the GPU.** `MassMatrixPreconditioner` (the default of
  `VlasovAmpereCoupling`, `MaxwellWeakAmpere` and the initial `PoissonSolve`) cannot be created on CuPy, CG inner products
  return host scalars, the FEEC operators (`curl`, `grad`, mass matrices, Schur solves) need the feectools CUDA stack,
  and the first H100 run (#687) is pending.

## Polar splines on CuPy (#695)

- **Blocks on the host.** `PolarExtractionBlocksC1` builds every block (extraction, DOF extraction, polar
  derivatives) with NumPy/SciPy from a host copy of the control points (`xp.to_numpy(domain.cx)`), on every backend:
  they are setup data, and `.toarray()`, `.T` and the restart left inverse (`SplineFunction._restart_extraction_op`)
  keep working on them.
- **Products on the device.** `PolarExtractionOperator` and `PolarLinearOperator` keep their `blocks_*` as host
  matrices; on CuPy, `dot` uses device copies (`DeviceSparseMatrix`, a `cupyx.scipy.sparse.csr_matrix` via
  `xp.scipy.sparse`), made once per block list and dropped by the setters. The blocks act only on the first two or
  three radial rings (at most `3 n2 x 3 n2` in `eta1-eta2`, `n3 x n3` in `eta3`), so they are small; blocks without
  non-zeros are not copied. On NumPy nothing changes (the SciPy blocks are applied as before).
- **Refactored projectors and preconditioners (#746/#747).** The 2D x 1D Kronecker operators and
  `PolarMassMatrixPreconditioner` keep coefficients and work arrays on the active backend. SciPy builds LU/ILU
  factors on the host at setup. On CuPy, cached `cupyx.scipy.sparse.linalg.SuperLU` objects apply those factors
  with device permutations and batched sparse triangular solves. Small 1d factors and the pole Schur complement
  use cached dense inverses and device matrix products. The full poloidal inverse is never made dense.
  Projectors support `schur`, `lu`, `ilu`, boundary conditions and transposed solves on both backends.
- **Shared factorizations.** Polar spaces belonging to one Derham share identical 1d factors and poloidal
  solvers, including their cached device copies. Keys use exact canonical sparse matrix contents, dtype,
  solver kind/settings, Schur pole mask and outer factors, and backend/device. Changed weights and boundary
  matrices get different factors; no approximate matching is used. Weak entries disappear when no live solver
  uses them, so repeated weight updates do not retain obsolete factorizations. Separate Derham objects are isolated.
- **Mass setup.** Callable weights are evaluated with coordinates on the active backend. Sampled weights and
  spline quadrature data are copied explicitly to the host for the 2d reduction/assembly and factorization.
  These are setup transfers; repeated operator/preconditioner applications have no coefficient transfers on
  a single rank or with CUDA-aware MPI. Krylov methods still synchronize convergence scalars.
- **MPI.** Kronecker `Alltoallv` redistributions, ring reductions and `PolarVector.toarray(allreduce=True)`
  use `cunumpy.mpi.mpi_buffer`: synchronized device buffers with CUDA-aware MPI, host staging otherwise.
  MPI capability must be established at startup through cunumpy. The pole sub-communicator and collective
  ghost-region flags from #746 are preserved. feectools' own halo exchanges still require CUDA-aware MPI
  on real GPUs; staging of the polar collectives does not replace that separate dependency.
- **Tests.** `polar/tests/test_polar_cupy.py` compares NumPy and CuPy for `IGAPolarCylinder` and `IGAPolarTorus`:
  extraction and DOF extraction operators and their transposes, `grad`/`curl`/`div` and transposes, `PolarVector`
  arithmetic, the polar projectors, polar mass matrices (GPU only) and polar `SplineFunction` coefficients
  (`extract_coeffs`, restart). Without a GPU it runs on the fake CuPy with two substitutes: a dense stand-in for
  `cupyx.scipy.sparse` (`set_device_sparse_module`) and the host versions of the feectools kernels (the fake cannot
  launch CUDA kernels). The mass matrices need struphy's CUDA geometry kernels and are compared on the GPU only.
  Field evaluation (`SplineFunction.__call__`) is not covered: it is not ported to CuPy for any space yet.

## Diagnostics on the device (#697)

What a CuPy run copies to the host per output step, and where:

- **Scalars** (`models/scalars.py`). The `value` of every scalar in a `Scalars` container is a view into one device
  array of the container; `Scalars.update()` ends with `to_host()`, one `xp.to_numpy` of that array (8 bytes per
  scalar). `FunctionScalar*` store the result of their function without `float()` (a device sync per scalar before),
  so a device reduction stays on the device. The output (`Simulation._initialize_hdf5_datasets`) and
  `print_scalar_quantities` read `Scalars.host_value(name)`. `BilinearEnergyFEEC` and `VolumeFormEnergyFEEC` call
  feectools' inner products, which copy their result to the host until struphy-hub/feectools#98 (#716) is in.
- **Output** (`io/output_handling.py`). `DataContainer._as_numpy_array` is `xp.to_numpy`: the one place where device
  data is copied for saving, one counted copy per saved device dataset (FEEC coefficients, saved markers, binned
  distribution functions). Before, it used `.get()`, which `count_transfers` does not see.
- **Time state** (`simulation/sim.py`). `time_state` is NumPy on both backends: the time loop reads it with `float()`
  every step, which was a device sync per read on CuPy.
- **Binning** (`Particles.binning`). Failed on CuPy (`xp.count_nonzero` of a list); now gathers the valid markers once
  and runs `xp.histogramdd` on the device. Saved markers (`update_markers_to_be_saved`) gather once, without counting
  the mask first.
- **Spline evaluation.** `SplineFunction.__call__` compared the process bounds as device scalars (six syncs per
  meshgrid evaluation); the bounds are cached on the host once, and the flagging writes are masked copies.
  `eval_tp_fixed_loc` (thermal energies of the variational models) called the pyccel kernel with device arrays; its
  kernel `eval_spline_mpi_tensor_product_fixed` is now in `bsplines/kernels/` with a CUDA version and parity cases.
  `Derham.prepare_eval_tp_fixed` (setup) computes on the host and copies the spans and basis values to the device once.
- **Not counted, still there**: boolean-mask gathers (`markers[valid_mks]`, also in `KineticEnergyPIC`) wait for the
  device to know the result size; one per gather.
- The marker diagnostics and SPH evaluation kernels have CUDA versions too (see [Remaining kernels](#remaining-kernels-every-entry-kernel-ported)).

## FEEC assembly kernels (#411)

The assembly kernels of the weighted mass operators, the boundary mass operators and the basis projection
operators are entry kernels like the pushers, so they follow the folder rule: `feec/kernels/<name>/` with
`<name>_kernels.py` and an `__init__.py` that declares the `Kernel`. Moved, without numerical change:
`kernel_{1,2,3}d_mat`, `kernel_{1,2,3}d_vec`, `kernel_{1,2,3}d_eval`, `kernel_3d_matrixfree`, `kernel_3d_diag`,
`surface_kernel_3d_mat`, `surface_kernel_3d_vec` (from `feec/mass_kernels.py`) and
`assemble_dofs_for_weighted_basisfuns_{1,2,3}d` (from `feec/basis_projection_kernels.py`); both modules are
gone. The call sites import the kernels and pick the one for the dimension from a small dict
(`_MAT_KERNELS[ldim]`, ...) instead of `PyccelKernel(getattr(module, name))`.

All of them have CUDA versions (see [FEEC assembly kernels in CUDA](#feec-assembly-kernels-in-cuda)), so none is declared with
`missing_cuda="fallback"` any more. They take only arrays and scalars, no argument objects.
  extraction/DOF operators, derivatives and transposes, vector arithmetic, all three projector solvers,
  transposed and boundary-condition solves, mass matrices/preconditioners, callable and sampled weights,
  and spline coefficient extraction/restart. Repeated Kronecker and preconditioner applications are checked
  for transfers after warmup. The fake CuPy tests use CPU-emulated CUDA launches (including geometry/mass
  kernels), with dense device-array substitutes for cuSPARSE products and triangular solves.
  MPI parity tests decompose independently in eta1, eta2 and eta3 and exercise both device-buffer and
  staged polar collectives; CI runs them on 1, 2, 3 and 4 ranks. Real-GPU variants are included but require
  GPU hardware and the feectools CUDA stack. Full real-GPU MPI parity is opt-in with
  `STRUPHY_TEST_CUDA_AWARE_MPI=1` on a known CUDA-aware MPI build; the separate staged-collective test
  runs with regular MPI too, without involving feectools halos.
- **Separate follow-ups.** `SplineFunction.__call__` already dispatches CUDA kernels for marker and dense/sparse
  grid evaluation. Remaining evaluation work is the host-only `eval_tp_fixed_loc` helper and distributed
  field-evaluation MPI handling/coverage. FFT eta3 solves are an additional optimization.

## Hybrid 6D (`LinearMHDVlasovCC`, `LinearMHDVlasovPC`) implementation notes

Step 4 of the [porting order](#porting-order): the 17 kernels that the two models use and that had no CUDA version.

- **Kernels.** Pushers `push_bxu_{Hcurl,Hdiv,H1vec}`, `push_pc_GXu(_full)` and `push_pc_eta_stage_{Hcurl,Hdiv,H1vec}`
  (the Butcher arrays are `Array1D`, so `n_stages` is `b.shape[0]` as in pyccel); accumulations `cc_lin_mhd_6d_1`,
  `cc_lin_mhd_6d_2`, `pc_lin_mhd_6d(_full)`; and the matrix-free variants `cc_lin_mhd_6d_1_mf`, `cc_lin_mhd_6d_2_mf`,
  `pc_lin_mhd_6d_mf`, `marker_operator_symm_dot`, `marker_operator_pressure_dot`. `push_eta_stage`, both
  `push_vxb_*` and `marker_operator_asym_dot` were ported before. Same arguments, order and arithmetic as pyccel, one
  thread per marker.
- **Device helpers.** `filler_kernels.cuh` gets `fill_mat(_vec)_pressure(_full)`; `particle_to_mat_kernels.cuh`
  gets `mat_fill_{v0vec,v1,v2}_asym`, `m_v_fill_{v0vec,v1,v2}_symm` and `m_v_fill_v1_pressure(_full)`. These take
  the spans and the thread-local `SplineScratch` of the caller (like `vec_fill_v1`), because the kernels evaluate
  B or U at the same spans first.
- **Propagators.** `CurrentCoupling6DDensity`, `CurrentCoupling6DCurrent` and `PressureCoupling6D` no longer fall
  back to the assembled matrices on CuPy when `matrix_free=True` (the default of `PressureCoupling6D`). `PushEtaPC`
  passes its Butcher arrays with `xp.asarray`, as `PushEta` does. The coupling constants of the two current-coupling
  propagators are Python floats (`epsilon` is a 0-d array on CuPy, which a CUDA `double` parameter rejects).
- **Parameter size.** `pc_lin_mhd_6d(_full)` take 36 `Array6D` views (104 bytes each), so their parameter lists are
  about 4.8 KB. That is above the 4 KB limit of CUDA before 12.1, but within the 32 KB that CUDA 12.1+ allows on
  Volta and newer GPUs (H100 included). The pyccel signature is unchanged; the matrix-free path (the
  `PressureCoupling6D` default) does not have this problem.
- **Found, not fixed here.** `push_pc_eta_stage_*` (pyccel, and the CUDA port alike) skips only holes
  (`markers[0] == -1`), not markers reflected in an earlier stage (`markers[first_pusher_idx] == -1`, which
  `push_eta_stage` skips). With reflecting boundaries such a marker's later stages start from eta = (-1, ...). The
  parity cases therefore test reflecting boundaries on the analytic mappings only.
- **Tests.** `PARITY_CASES` entries for all 17 kernels (Cuboid, Colella, HollowTorus, ShafranovDshapedCylinder and a
  3d spline mapping; every `basis_u`; with and without boundary cut; every boundary condition and RK4 stage for the
  stage pusher; `n_v` 2 and 3). The CPU emulation agrees with pyccel. A wrong velocity factor in
  `fill_mat_pressure` or an untransposed `DF^{-1}` in `push_bxu_Hcurl` makes it fail. Both models, with both
  `matrix_free` settings, ran two steps of a small R-wave slab on the fake CuPy with emulated launches; fields,
  markers and energies agree with NumPy to 1e-15 (by hand, no test file yet). That needed the `shear_alf`
  preconditioner set to `MassMatrixPreconditioner`: the default `StiffnessPreconditioner` fails on CuPy in feectools
  (`DenseInverse` applies the device matrix of `KroneckerSumSolver._DenseApply` to a host identity). GPU tests have
  not run on an H100.

## Remaining kernels (every entry kernel ported)

Stack of branches `cuda-ports-01-diagnostics` ... `cuda-ports-13-new-kernels`: every entry kernel has a hand-written
CUDA version, including the array kernels that still lived in shared modules and were moved into their own folders.
The CPU emulation of all of them agrees with the compiled pyccel kernels on the parity cases; they have not run on a GPU
yet. The device helpers that no CUDA kernel calls yet are ported too (see
[Device helpers](#device-helpers-without-a-caller)).

### Marker diagnostics kernels in CUDA

- `canonical_kinetic_particles`, `eval_canonical_toroidal_moment_5d/6d`, `eval_energy_5d`,
  `eval_guiding_center_from_6d`, `eval_magnetic_background_energy` and `eval_magnetic_moment_5d` run one thread per
  marker (column of the marker array). They take the plain marker array, whose first axis is the quantities, so every
  call site passes `n_threads=markers.shape[1]`. The evaluation kernels write only their own marker column (no races).
- `thermal_energy` runs one thread per quadrature point (`_n_threads` in its `__init__.py`).
- **Reductions need a zeroed `res`.** The pyccel versions of `canonical_kinetic_particles` and `thermal_energy` start
  with `res[:] = 0`; a single CUDA launch cannot zero a cell that its other threads add to, so the CUDA versions only
  add (`cunumpy_atomic_add`) and the callers in `pic/utilities.py` pass `xp.zeros(1)`.
- `pic/utilities.get_electron_thermal_energy` converts the quadrature weights and points with `xp.asarray`.
- `numpy.sign` is zero at zero; the canonical toroidal momentum kernels write it as `(v > 0) - (v < 0)`.
- The clamp of the normalized flux maps a NaN to 0 (`!(s >= 0)`), as in pyccel, so the table index stays in range.

### Field and diffusion pushers in CUDA

- Ten pushers, one thread per marker, launched by `Pusher` with `n_threads=n_markers`; each thread writes only its own
  marker, so there are no races. Scratch arrays and spline values are per-thread locals.
- The `_1form` variants (`push_bxu_*_1form`, `push_vxb_*_1form`) keep the operation order of their pyccel kernels
  (`DF (b1 x G u) / det_df`, `DF^{-T} b1`), not that of the 2-form siblings.
- The skipping rules differ and are kept: `markers[0] == -1` (`push_bxu_*`, `push_random_diffusion_stage`),
  `first_pusher_idx == -1` (`push_vxb_implicit_1form`, which pushes boundary particles), the same plus the `-2` flag
  (`push_vxb_analytic_1form`, `push_deterministic_diffusion_stage`), and `valid_mks` (`push_v_with_efield_mu`,
  `push_vpar_with_efield`).
- `push_bxu_Hdiv_pauli` keeps the arguments `pn1, pn2, pn3`, with which pyccel sizes its derivative buffers; the CUDA
  buffers have the fixed size `MAX_SPLINE_DEGREE + 1`.
- `push_vxb_analytic_1form` relies on the separate `prepare_push` pass; it is not in `_KERNELS_PREPARING_ROWS`.
- `PushRandomDiffusion` draws its noise on the device on CuPy (`xp.random.standard_normal`); NumPy runs keep
  `multivariate_normal`, so the random numbers of the two backends differ.
- `simulation/tests/test_compile_cuda_kernels.py` builds its own kernel without CUDA version (`unported`).

### Guiding-center evaluation and pushers in CUDA

**Guiding-centre pushers (12 kernels).** The evaluation kernels `bstar_1form`, `bstar_2form`, `unit_b_1form` and
`grad_driftkinetic_hamiltonian`, and the pushers of `PushGuidingCenterBxEstar`/`PushGuidingCenterParallel` (and their
1-form variants) that were missing: first-order discrete gradients (Picard and Newton), `Bstar` second-order discrete
gradient (2-form and 1-form) and the explicit `bxEstar` and `Bstar` 1-form Runge-Kutta stages.

- **Design.** Same arguments, order and arithmetic as pyccel; one thread per marker, launched with
  `n_threads=args_markers.n_markers` by `Pusher` and `KernelSetup`. Each thread writes only its own marker, so there are
  no atomics. No new device helpers were needed.
- **State between markers.** In the Newton kernels pyccel allocates `Ddg` and `bcross_mat` once, as zeros, and never
  assigns some entries; they are zero-initialized per-thread arrays here. No other state survives a loop iteration.
- **Boundary conditions.** The Newton kernels call `apply_kinetic_bc_marker(..., newton=true)` (periodic shifts
  accumulate), the others `false`. The first-order kernels use the mapping only there, so they do not call `df`.
- **Propagators.** Both propagators pass `epsilon` as a Python float (it is a 0-d array on CuPy when computed from the
  units, which a CUDA `double` parameter rejects) and the Butcher arrays with `xp.asarray`, once in `allocate`.
- **Tests.** The Newton kernels read ten free columns, more than `marker_arguments()` has, so
  `gc_iteration_arguments` builds a wider buffer. Its data keep the denominators (`eta_diff`, `B*_parallel`) away from
  zero, except for single markers that take the zero-difference branches. The evaluation cases skip components (-1).

### 5D current-coupling pushers in CUDA

**Guiding-centre current-coupling pushers** (`push_gc_cc_J1_*`, `push_gc_cc_J2_*`, 11 kernels).

- One thread per marker, no atomics: a thread reads and writes only its own marker column. Same arithmetic as pyccel.
- The `_1form` kernels evaluate B as a 1-form and use `bv = G^{-1} B^1` and `B*_parallel / sqrt(g)`, as in pyccel.
- `J2_stage_*` test `first_pusher_idx == -1` (`Hdiv` also `markers[0] == -1`) and apply the kinetic boundary conditions
  in the kernel. `J2_dg_init_*` test `first_pusher_idx`, `J2_dg_*` test `markers[0]`; neither applies boundary
  conditions (the propagator does at the end of the step).
- `push_gc_cc_J2_dg_Hdiv(_1form)` evaluate at the mid-point wrapped into [0, 1) in periodic directions and folded into
  [0, 1] in the others (`periodic`), as `eval_gradB_ediff`.
- `CurrentCoupling5DGradB` calls its pushers and `eval_gradB_ediff` directly, not through `Pusher`, and now passes
  `n_threads=args_markers.n_markers`: the inferred launch size is the first axis of the marker array, i.e. the number of
  marker quantities, so only the first few markers would have been pushed on CuPy. The Butcher arrays go through
  `xp.asarray`; `epsilon` and the discrete-gradient factor are Python floats (0-d arrays on CuPy otherwise).
- Parity cases use B nearly parallel to b_0: with independent random fields b_0 . G^{-1} B can pass through zero on
  anisotropic mappings, which would amplify round-off in the later Runge-Kutta stages.

### 5D current-coupling accumulation in CUDA

**Hybrid 5D accumulation (current coupling), 12 kernels.** `cc_lin_mhd_5d_{D,curlb,gradB_dg_init,gradB_dg}` and their
`_1form` variants, `cc_lin_mhd_5d_{D_mf,curlb_mf,gradB}_1form` and `cc_lin_mhd_5d_M`.

- One thread per marker; `Accumulator`, `AccumulatorVector` and `CurrentCoupling5DDensity` pass
  `n_threads=args_markers.n_markers`. Matrix and vector data are written by the fillers of `particle_to_mat_kernels.cuh`
  with atomic additions; `cc_lin_mhd_5d_D_mf_1form` writes only the columns of its own marker. No new device helper.
- The `b_prod` matrices are zeroed per thread (pyccel zeroes them once; only their diagonal keeps the zeros).
- `cc_lin_mhd_5d_gradB_dg(_1form)`: the parameter `const` is renamed to `const_factor` in both versions (C++ keyword).
  The midpoint is wrapped into [0, 1) in periodic directions and folded into [0, 1] in the others (as in
  `eval_gradB_ediff`).
- `CurrentCoupling5DDensity` passes `epsilon` as a Python float (a 0-d array on CuPy is rejected by a CUDA `double`), as
  the curl-B and grad-B propagators do. No propagator had a CuPy restriction because of these kernels.
- The parity cases of the `_1form` kernels use a larger b_0 and a smaller curl b_0, so that B*_parallel, by which they
  divide, stays away from zero with the inverse metric.
- Found, not changed: `cc_lin_mhd_5d_M` takes six matrix blocks that it never fills, and no propagator calls it.
  `cc_lin_mhd_5d_gradB(_1form)` skip refilled markers (`markers[first_pusher_idx] == -1`), the `_dg` kernels do not.

### Remaining accumulation kernels in CUDA

- **Kernels (10).** `cc_lin_mhd_6d_{1,2}(_mf)_1form`, `linear_vlasov_ampere_mf`, `vlasov_maxwell_mf`, `dk_maxwell(_mf)`,
  `gc_density_0form`, `div_u_weak_1form`: same arguments, order and arithmetic as pyccel, one thread per marker
  (`AccumulatorVector`/`Accumulator` pass `n_threads=args_markers.n_markers`). No pyccel signature changed.
- **Races.** Matrices and vectors are added atomically in the fillers; the `_mf` fillings go to the thread's own marker
  column. `cc_lin_mhd_6d_1_mf_1form` needs no atomics at all.
- **Device helpers.** `particle_to_mat_kernels.cuh` gets `vec_fill_b_v1` and `m_v_fill_b_v1_full` (nine blocks and the
  vector). Both compute the spans themselves, as in pyccel, so `dk_maxwell` evaluates the splines twice per marker.
- **Skipped markers.** `div_u_weak_1form` tests `valid_mks` (holes and ghosts), the others `markers[0, ip] == -1`.
  `linear_vlasov_ampere_mf` also sets the factor `c_p` of boundary particles (`markers[-1, ip] == -2`) to zero.
- **Propagators.** `VlasovAmpereCoupling`, `EfieldWeightsCoupling` and `VlasovMaxwellCoupling` no longer ignore
  `matrix_free=True` on CuPy; `DriftKineticMaxwellCoupling` no longer refuses the CuPy backend (it also needs the CUDA
  version of `push_vpar_with_efield`). Scalars that go to kernels (`epsilon`, `c_2`, `c_3`, `skew`) are Python floats.
- **Parameter size.** `dk_maxwell` takes 9 `Array6D` and 14 `Array3D` views, below 4 KB.
- **Tests.** `PARITY_CASES` entries for all ten; the 1-form variants reuse the builders of the 2-form kernels. They have
  only been compiled as C++ (signature check); neither the CPU emulation nor a GPU has run them yet.

### Spline evaluation kernels in CUDA

- `evaluate_vector`, `evaluate_{tensor_product,matrix,sparse}(_2d)` and `eval_spline_mpi_tensor_product(_fast)` moved
  from `bsplines/evaluation_kernels_{1d,2d,3d}.py` into a folder each in `bsplines/kernels/` and got CUDA versions; only
  tests call them. The evaluation modules now hold single-point functions only, each with a device version in the
  `.cuh`.
- Launch size: one thread per evaluation point, declared by `n_threads_from=_n_threads` (product of the lengths of the
  loops over `eta1`, `eta2`, `eta3`). Every thread writes its own output entry, so there are no races.
- The knot vectors `t1`, `t2`, `t3` are `CArray1D<double>`: `find_span` needs the length and contiguous knots, and
  cunumpy rejects a strided array instead of reading wrong knots.
- `evaluation_kernels_1d::basis_values` is the per-axis block that `evaluate`, `evaluate_2d` and `evaluate_3d` repeat;
  `split_kind` (2d and 3d) replaces the branches over `kind`. As in pyccel, an unknown `kind` writes nothing.
- `eval_spline_mpi_tensor_product_fast` caches spans and basis values per axis only in pyccel. Independent threads each
  evaluate all three axes, so on the device it does the same work as `eval_spline_mpi_tensor_product`.
- Tables with a run-time size (`values`, `ders`, `ndu`) are `[MAX_SPLINE_DEGREE + 1][MAX_SPLINE_DEGREE + 1]` arrays,
  passed as `double (*)[MAX_SPLINE_DEGREE + 1]`. The pyccel `left`/`right` scratch arguments are dropped, as in
  `basis_funs`.
- `shapefunc_kernels.py` repeats four functions of `bsplines_kernels.py`; its header calls the versions there.

### Kernels of the shared modules in CUDA

- The 15 array-level kernels of nine shared modules moved into their own folders (`feec/kernels`, `geometry/kernels`,
  `pic/kernels`, `pic/accumulation/kernels`, `pic/diagnostics/kernels` and the new packages `linear_algebra/kernels`
  and `post_processing/orbits/kernels`) and have CUDA versions. The old modules are deleted, without re-exports.
- Every folder declares its launch size (`n_threads_from=_n_threads`), so call sites pass no `n_threads`: one thread
  per output entry (band to stencil, stencil products and transposes, filter, tile integrals, arc lengths), per marker
  (symmetric loading, `eval_magnetic_energy`, guiding centers) or per quadrature point (`l2_projection_V0`). Only
  `l2_projection_V0` needs atomics.
- `apply_three_point_filter_3d` filters in place and reads neighbours, a race on the device. Both versions take a new
  second argument `vec_copy`, made by the caller (`AccumFilter`); the pyccel kernel copied `vec` itself before.
- `set_particles_symmetric_*`: pyccel makes each image from the previous one by one flip `x -> 1 - x`. A thread
  computes how often each coordinate is flipped up to its image and applies the flips one after the other, with the
  same round-off.
- The eight loop nests of `matvec_3d_kernel` and `transpose_3d_kernel` (interior and last rows) differ only in the
  number of diagonals, which each thread computes for its row. feectools' `stencil_dot_3d` splits a row over 8 threads
  for speed; struphy's kernels are only used in tests and use one thread per row.
- `weighted_arc_lengths_flux_surface` stays on the host in `field_line_tracing` (a SciPy root per flux surface, under
  `xp.use_backend("numpy")`). `post_process_orbit_guiding_center` works on arrays of the active backend.

### FEEC assembly kernels in CUDA

- Integral kernels (`kernel_{1,2}d_mat`, `kernel_{1,2,3}d_vec`, `kernel_3d_diag`, `surface_kernel_3d_mat`,
  `surface_kernel_3d_vec`): as `kernel_3d_mat`, one thread per (element, basis function (pair)), the quadrature sum in a
  thread-local variable and one atomic addition per thread. Only the summation order over elements differs from pyccel.
- `kernel_3d_matrixfree`: one thread per (element, codomain basis function in direction 1). Pyccel adds every quadrature
  point to `data_out`; as atomics that would be `nq1 nq2 nq3` additions to the same entry from one element. A thread
  evaluates the input spline at all points of its element and keeps the integrals of its `(pi2 + 1)(pi3 + 1)` functions
  in a local array (degrees up to `MAX_SPLINE_DEGREE`), then does one atomic addition each. The input spline is evaluated
  `pi1 + 1` times per element: more threads and 9 x 9 instead of 9 x 9 x 9 doubles of local memory.
- `kernel_{1,2,3}d_eval`: one thread per entry of `values`; it overwrites the entry, so no zeroing step and no atomics.
- `assemble_dofs_for_weighted_basisfuns_{1,2,3}d`: pyccel sets `mat` to zero and adds to it. Zeroing and atomic additions
  in the same launch would race, so there is one thread per matrix entry, which gathers its contributions in pyccel's
  order (no atomics) and overwrites the entry. The running count of split histopolation cells (`cumsub_i`) becomes a
  search for the intervals of a DOF (`find_intervals`, needs `sub` in {0, 1}); this and the periodic correction of the
  column index are in `feec/kernels/assemble_dofs_for_weighted_basisfuns.cuh`.
- `hybrid_weight`: one thread per quadrature point, in place.
- Launch sizes are declared in the folders (`n_threads_from=_n_threads`), always 1d (2d/3d launches are limited to 65535
  blocks in y and z). `fallback` is gone, so the callers pass arrays of the active backend: converted once in `__init__`
  (`L2Projector`, `QuadratureIntegrator`, `StencilMatrixFreeMassOperator`, `BoundaryMassOperator`), or with the cached
  point sets of `BasisProjectionOperator` (`use_cache=True`, the operators updated in time loops).

### Local projector kernels in CUDA

- All 12 kernels of `feec/local_projectors/kernels` have CUDA versions. Four of them
  (`assemble_basis_projection_operator_local`, `fill_matrix_column`, `are_quadrature_points_zero`, `get_rows`) moved
  there from `feec/local_projectors_kernels.py`.
- `compute_shifts`, `get_local_problem_size`, `select_quasi_points`, `find_relative_col` and `get_rows_periodic` stay
  in the shared module: other kernels or the host setup call them on a few numbers. Device versions:
  `feec/local_projectors_kernels.cuh`.
- Launch size: one thread per output entry, so no atomics. The degrees-of-freedom kernels and
  `solve_local_main_loop_weighted` use the size of their output, the assembly kernel that of `coeff`.
  `solve_local_main_loop` and `fill_matrix_column` launch over the array *with* ghost regions and return there,
  because `starts`/`ends` are device arrays (no read-back for the launch size).
- Sums run in the order of the pyccel loops. The `/ 2` in `select_quasi_points` are exact, so the device version is
  integer-only.
- `CudaLocalProjectorsArguments` needed no new field; the generated header is unchanged.
- `CommutingProjectorLocal.__init__` runs its setup (`_setup`) on the NumPy backend, also on CuPy: it loops over
  points, splines and rows. `_create_kernel_arguments` then converts what kernels take (meshgrid, spline values, row
  regions, flags, weights). Index ranges, translation lists and local points stay on the host, where Python reads
  them.
- `Derham` no longer rejects local projectors on CuPy. Not run on a GPU yet;
  `test_derham_gpu.test_local_projectors_on_cupy` compares all five projectors and two `BasisProjectionOperatorLocal`
  with NumPy.
- Performance: `BasisProjectionOperatorLocal.assemble` launches several kernels per tensor-product basis function. A
  device version worth using would assemble all columns in one launch.

### SPH and box-sorting kernels in CUDA

- **Box kernels work in steps.** `box_particles`, `fill_boxes`, `sort_and_fill_boxes` and `box_and_sort_particles` have
  a last argument `step`; one call is one step, one launch on a GPU (no barrier across blocks exists inside a launch).
  The methods of `SortingBoxes` with the kernels' names loop over the steps (4, 4, `n_cols + 5`, `n_cols + 7`).
  `max_in_box` is an output array of one entry, read once per call (8 bytes); it replaces the return value.
- **Filling the boxes** has no race: counts by atomic addition, the maximum by atomic maximum, and each marker is
  inserted into its row by atomic minima, passing on the larger index. The rows end up ascending for any thread order,
  as in pyccel. Work about n^2 / 2 atomics for a box of n particles; no thread waits for another.
- **The order of the sort is found serially.** The permutation of pyccel (in-place cycle sort, not stable) depends on
  every move before it, so thread 0 finds it (`find_sources`, O(n_markers + n_boxes) dependent reads); the markers are
  then moved row by row in parallel. This step limits the speed of the sort on a GPU (not measured). A stable
  order would be fully parallel, but changes the marker order of the pyccel kernel.
- **Launch sizes**: `max(n_markers, n_boxes + 1)` for the box kernels, one thread per box for `initialize_neighbours`,
  per evaluation point for the SPH evaluations (all declared in the folders' `__init__.py`), per marker for the SPH
  pushers and coefficient kernels (`n_threads=` at the call).
- **SPH marker kernels** read neighbours' positions, weights and coefficients and write other rows of their own marker,
  so there is no race as long as the output rows are not among the rows read (true for all call sites).
- Shared headers: `pic/sorting_kernels.cuh`, `pic/sph_radial_kernels.cuh`, `pic/sph_eval_kernels.cuh`.
- The SPH kernels work in physical space: they read the positions from three marker rows (`x_idx`) and get the period
  vectors and the projection of `SPHKernelSetup`, which are device arrays on CuPy.

### Device helpers without a caller

Branch `cuda-ports-12-device-helpers`.

- `particle_to_mat_kernels.cuh` has all fillers of `particle_to_mat_kernels.py`. The ones at known spans take the
  `SplineScratch` of `get_spans` instead of reading the spline values from `args_derham`.
- `linalg_kernels.cuh`: `matrix_vector4`, `matrix_matrix4`, `det4`. The pyccel `det4` used rows 0, 1, 2 instead of
  0, 2, 3 for its second cofactor and is corrected.
- `sorting_kernels.cuh`: `unflatten_index`, for the default ordering like `flatten_index`.
- Tests: `test_all_fillers`, `test_matrix4_helpers` and `test_unflatten_index` in `test_device_helpers.py` (GPU), and the
  same cases by CPU emulation in `test_cuda_emulation.py`. The fillers are compiled once, in a wrapper kernel that calls
  them by number.

### Pullback, implicit parallel and SPH position kernels in CUDA

Branch `cuda-ports-13-new-kernels`: the kernels added to `devel` while the stack was open.

- `gc_current_0form`, `push_gc_pullback`, `push_gc_em_pullback_stage`, `push_gc_parallel_implicit` and
  `dk_parallel_implicit` run one thread per marker, with the arguments, order and arithmetic of pyccel. The pushers write
  only their own marker; `dk_parallel_implicit` stores `c` and the mid-point in the rows of its own marker (mode 0) and
  adds to its two vectors atomically.
- `sph_physical_positions` runs one thread per column of the marker array (`_n_threads` in its `__init__.py`), since the
  ghost particles need their position too. The loop body is `sph_eval_kernels::physical_positions`.
- The propagators pass Python floats and device Butcher arrays (`DriftKineticPullbackRK4`,
  `DriftKineticParallelImplicit`, `MarkerParallelShift`).
