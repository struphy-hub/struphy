"""Inputs for the pyccel/CUDA parity tests: for every kernel with a CUDA version, the cases it is checked on.

Test-only: ``test_cuda_parity.py`` (on a GPU) and ``test_cuda_emulation.py`` (without one) run each case on both
kernel versions and compare the arrays of the arguments the kernel declares as outputs (``OUTPUTS`` in its folder's
``__init__.py``); the other arrays must stay unchanged. ``build(case)`` returns the kernel's positional arguments on
the active backend; a kernel that is ported to CUDA gets an entry here.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np

from struphy.geometry.base import inside_logical_cube
from struphy.geometry.domains import Cuboid
from struphy.kernel_arguments.local_projectors_args_cuda import CudaLocalProjectorsArguments
from struphy.kernel_arguments.pusher_args_cuda import CudaDerhamArguments, CudaDomainArguments, CudaMarkerArguments
from struphy.kernel_arguments.pusher_args_kernels import MarkerArguments
from struphy.kernel_arguments.spline_args_cuda import CudaSplineArguments
from struphy.ode.utils import ButcherTableau
from struphy.pic.tests.kernel_test_args import (
    BOUNDARY_CONDITIONS,
    DERHAM_CELLS,
    DERHAM_DEGREE,
    MARKER_INDICES,
    N_ANALYTIC_DOMAINS,
    N_GEOMETRY_DOMAINS,
    N_MARKERS,
    analytic_domains,
    butcher_arguments,
    derham_arguments,
    evaluation_grid,
    geometry_domain,
    logical_markers,
    marker_arguments,
    spline_coefficients,
    spline_evaluation_arguments,
    v1_symm_accumulation_data,
)


@dataclass(frozen=True)
class ParityCases:
    """The cases of one kernel, how to build its arguments, and how to compare."""

    cases: Sequence[Any]
    build: Callable[[Any], tuple]
    """The kernel's positional arguments for one case, on the active backend."""
    rtol: float = 1e-12
    atol: float = 0.0
    n_threads: Callable[[tuple], int] | None = None
    """Launch size, if it is not one thread per row (first axis) of the first array."""


# pyccel argument class name -> the fields of its CUDA struct, the data of an argument object (the pyccel scratch
# arrays bn1, ..., bd3 of DerhamArguments are not fields)
STRUCT_FIELDS = {
    cls.__name__.removeprefix("Cuda"): tuple(field.name for field in cls.struct.fields)
    for cls in (
        CudaMarkerArguments,
        CudaDerhamArguments,
        CudaDomainArguments,
        CudaLocalProjectorsArguments,
        CudaSplineArguments,
    )
}


def argument_arrays(args, indices=None):
    """Host copies of the arrays among `args` (or among the arguments `indices`), by name.

    An array argument is named ``"argument <i>"``; a pyccel argument object contributes the arrays among its struct
    fields, ``"argument <i>.<field>"`` (the names of ``cunumpy.kernel_testing.assert_kernels_agree``).
    """
    found = {}
    for i in range(len(args)) if indices is None else (i % len(args) for i in indices):
        value = args[i]
        if isinstance(value, np.ndarray):
            found[f"argument {i}"] = value.copy()
        for field in STRUCT_FIELDS.get(type(value).__name__, ()):
            item = getattr(value, field, None)
            if isinstance(item, np.ndarray):
                found[f"argument {i}.{field}"] = item.copy()
    return found


# ---------------------------------------------------------------- pushers


def push_eta_stage_args(case):
    from struphy.pic.pushing.kernels.push_eta_stage import push_eta_stage

    bc, method, stage = case
    args = (*marker_arguments(bc), *butcher_arguments(method))
    # reach this stage independently on each backend (one thread per marker, as Pusher launches it)
    for previous in range(stage):
        push_eta_stage(0.2, previous, *args, n_threads=args[0].n_markers)
    return (0.2, stage, *args)


def push_weights_with_efield_lin_va_args(bc):
    f0_values = xp.asarray(np.random.default_rng(13).random(N_MARKERS))
    return (0.2, 0, *marker_arguments(bc), derham_arguments(), *spline_coefficients(), f0_values, 1.3, 0.8)


def reflect_args(axis):
    """Reverse one logical velocity component of 10 markers in a Cuboid."""
    markers = np.random.default_rng(32).random((8, 140))
    outside_inds = np.arange(139, 129, -1, dtype=np.int64)
    return (xp.asarray(markers), Cuboid(r1=2.0, r2=3.0, r3=4.0).args_domain, xp.asarray(outside_inds), axis)


# guiding-centre evaluation kernels: every mapping, the evaluation point at the new position (alpha = 1), the old one
# (alpha = 0) and in between; the output column alternates. (index into geometry_domain(), alpha, output column)
BSTAR_PARALLEL_ALPHAS = ((1.0,) * 6, (0.0,) * 6, (0.3, 0.6, 0.9, 0.5, 0.0, 0.0))
BSTAR_PARALLEL_3FORM_CASES = tuple(
    (domain, BSTAR_PARALLEL_ALPHAS[domain % 3], 19 if domain % 2 == 0 else 24) for domain in range(N_GEOMETRY_DOMAINS)
)


def bstar_parallel_3form_args(case):
    """Markers with shifts in [0, 1), so eta + shift wraps around, a negative eta_n in marker 0 and a hole in
    marker 2."""
    domain, alpha, output_column = case
    args_markers, _ = marker_arguments((0, 0, 0))
    args_markers.markers[8, 0] = -0.75  # eta_n[0] = mod(-0.75, 1.0) = 0.25 (not 0, where some Jacobians are singular)
    args_markers.markers[0, 2] = -1.0  # a hole: pyccel tests markers[0, ip] == -1, not valid_mks
    return (
        xp.asarray(alpha),
        xp.asarray([output_column], dtype=np.int64),
        args_markers,
        geometry_domain(domain).args_domain,
        derham_arguments(),
        0.37,
        *spline_coefficients(n=2, seed=23),
    )


# ---------------------------------------------------------------- guiding-centre (5D) kernels

# Cuboid, Colella, HollowTorus, ShafranovDshapedCylinder (non-diagonal DF) and a 3d spline mapping, by index into
# geometry_domain()
GC_DOMAINS = (0, 2, 5, 9, 12)
# IGAPolarCylinder: a mapping with a pole at eta1 = 0, for the regular position update (args_markers.pole)
POLE_DOMAIN = 10
# domains whose Jacobian determinant vanishes at eta1 = 0 (ShafranovDshapedCylinder, IGAPolarCylinder): near the axis,
# B*_parallel ~ det DF is small and the guiding-centre drifts amplify round-off beyond the tolerances
AXIS_DOMAINS = (9, POLE_DOMAIN)


def offset_coefficients(n, seed, offset):
    """`n` random coefficient arrays (as :func:`spline_coefficients`) plus `offset`: fields such as B, b_0 and
    B . b keep away from zero, so that B*_parallel, by which the guiding-centre kernels divide, is well conditioned."""
    return tuple(c + offset for c in spline_coefficients(n=n, seed=seed))


# time step of the guiding-centre pushers: the random test fields give logical velocities of order 10, so markers
# move by about 0.05 per step; with larger steps the later Runge-Kutta stages are evaluated far from the marker, where
# round-off differences of the earlier stages are amplified beyond the tolerances
GC_DT = 0.005


def gc_marker_arguments(bc, domain, pole=False):
    """Markers of :func:`marker_arguments` in domain `domain` of geometry_domain(): marker 0 is a hole, marker 1 a
    boundary particle, marker 3 is refilled (first_pusher_idx == -1, skipped by kernels that check it) and
    marker 4 has no shift (eta^{n+1,k} = eta^n, the zero-distance branch of the discrete gradient). In the AXIS_DOMAINS
    (and with a pole), the markers keep eta1 >= 0.1, away from the singular Jacobian at the axis."""
    args_markers, _ = marker_arguments(bc, pole=pole)
    markers = args_markers.markers
    if pole or domain in AXIS_DOMAINS:
        markers[0, 1:] = 0.1 + 0.8 * markers[0, 1:]
        markers[8, 1:] = markers[0, 1:]
    markers[8, 3] = -1.0
    markers[14:17, 4] = 0.0
    # Hamiltonians at n and (n+1, k) of the discrete-gradient pushers
    markers[18:20, 2:] = xp.asarray(np.random.default_rng(15).normal(size=(2, N_MARKERS - 2)))
    return args_markers, geometry_domain(domain).args_domain


# guiding-centre evaluation: the evaluation point at the new position, the old one and in between (alpha), with and
# without the electric potential, two output columns. (index into BSTAR_PARALLEL_ALPHAS, output column, evaluate_e_field)
DRIFTKINETIC_HAMILTONIAN_CASES = tuple((n % 3, 19 if n % 2 == 0 else 24, n < 3) for n in range(6))


def driftkinetic_hamiltonian_args(case):
    alpha, output_column, evaluate_e_field = case
    args_markers, _ = marker_arguments((0, 0, 0))
    args_markers.markers[8, 0] = -0.75  # eta_n[0] = mod(-0.75, 1.0) = 0.25
    args_markers.markers[0, 2] = -1.0  # a hole: pyccel tests markers[0, ip] == -1, not valid_mks
    return (
        xp.asarray(BSTAR_PARALLEL_ALPHAS[alpha]),
        xp.asarray([output_column], dtype=np.int64),
        args_markers,
        geometry_domain(0).args_domain,
        derham_arguments(),
        0.37,
        *spline_coefficients(n=2, seed=24),
        evaluate_e_field,
    )


# (boundary conditions, index into geometry_domain(), evaluate_e_field)
PUSH_GC_BXESTAR_DG_2ND_CASES = tuple(
    (bc, domain, n % 2 == 0) for n, (bc, domain) in enumerate((bc, d) for bc in BOUNDARY_CONDITIONS for d in GC_DOMAINS)
)


def push_gc_bxEstar_discrete_gradient_2nd_order_args(case):
    bc, domain, evaluate_e_field = case
    return (
        GC_DT,
        0,
        *gc_marker_arguments(bc, domain),
        derham_arguments(),
        0.37,
        *spline_coefficients(n=6, seed=25),  # unit_b1, grad_b_full
        *offset_coefficients(1, 26, 5.0),  # B_dot_b
        *spline_coefficients(n=4, seed=27),  # curl_unit_b_dot_b0, e_field
        evaluate_e_field,
    )


# (boundary conditions, Butcher method, stage, index into geometry_domain(), pole, evaluate_e_field)
GC_STAGE_CASES = tuple(
    (bc, method, stage, GC_DOMAINS[n % len(GC_DOMAINS)], False, n % 2 == 0)
    for n, (bc, method, stage) in enumerate(
        (bc, method, stage)
        for bc in BOUNDARY_CONDITIONS
        for method in ("forward_euler", "rk4")
        for stage in range(ButcherTableau(method).n_stages)
    )
) + tuple(((0, 0, 0), "rk4", stage, POLE_DOMAIN, True, stage % 2 == 0) for stage in range(4))


def push_gc_Bstar_explicit_multistage_args(case):
    from struphy.pic.pushing.kernels.push_gc_Bstar_explicit_multistage import push_gc_Bstar_explicit_multistage

    bc, method, stage, domain, pole, evaluate_e_field = case
    # B*_parallel = (B . b_0 + epsilon v_parallel (curl b_0) . b_0) det DF: a small (curl b_0) . b_0, as in a tokamak,
    # keeps it well away from zero. With order-one values it nearly cancelled for a marker of the spline mapping in the
    # last RK4 stage, which amplified round-off by 1e6 (compiler-dependent failures).
    curl_unit_b_dot_b0, *e_field = spline_coefficients(n=4, seed=32)
    args = (
        *gc_marker_arguments(bc, domain, pole=pole),
        derham_arguments(),
        0.37,
        *spline_coefficients(n=3, seed=28),  # grad_b_full
        *offset_coefficients(3, 29, 3.0),  # b2
        *spline_coefficients(n=3, seed=30),  # curl_unit_b2
        *offset_coefficients(1, 31, 5.0),  # B_dot_b
        0.1 * curl_unit_b_dot_b0,
        *e_field,
        evaluate_e_field,
        *butcher_arguments(method)[:3],
    )
    # reach this stage independently on each backend (one thread per marker, as Pusher launches it)
    for previous in range(stage):
        push_gc_Bstar_explicit_multistage(GC_DT, previous, *args, n_threads=args[0].n_markers)
    return (GC_DT, stage, *args)


def gc_coupling_fields(seed):
    """B (2-form), b_0 (1-form), both offset so that B*_parallel = b_0 . (B + epsilon v curl b_0) stays away from zero,
    and curl b_0 (2-form): the nine coefficient arrays of the current-coupling kernels."""
    return (
        *offset_coefficients(3, seed, 3.0),
        *offset_coefficients(3, seed + 1, 1.0),
        *spline_coefficients(3, seed + 2),
    )


def push_gc_cc_J1_Hdiv_args(domain):
    return (
        GC_DT,
        0,
        *gc_marker_arguments((0, 0, 0), domain),
        derham_arguments(),
        0.37,
        *gc_coupling_fields(33),
        *spline_coefficients(n=3, seed=36),  # u
    )


def push_gc_cc_J2_stage_Hdiv_args(case):
    from struphy.pic.pushing.kernels.push_gc_cc_J2_stage_Hdiv import push_gc_cc_J2_stage_Hdiv

    bc, method, stage, domain, pole, _ = case
    args = (
        *gc_marker_arguments(bc, domain, pole=pole),
        derham_arguments(),
        0.37,
        *gc_coupling_fields(37),
        *spline_coefficients(n=3, seed=40),  # u
        *butcher_arguments(method)[:3],
    )
    # reach this stage independently on each backend (one thread per marker, as Pusher launches it)
    for previous in range(stage):
        push_gc_cc_J2_stage_Hdiv(GC_DT, previous, *args, n_threads=args[0].n_markers)
    return (GC_DT, stage, *args)


def gc_mag_density_0form_args(scale):
    args_markers, args_domain = marker_arguments((0, 0, 0))
    return (args_markers, derham_arguments(), args_domain, xp.zeros((18, 20, 16)), scale)


# (basis_u, index into geometry_domain(), first marker column of the filling)
CC_LIN_MHD_5D_D_MF_CASES = tuple(
    (basis_u, domain, 19 if n % 2 == 0 else 21)
    for n, (basis_u, domain) in enumerate((basis_u, domain) for basis_u in (0, 1, 2) for domain in GC_DOMAINS)
)


def cc_lin_mhd_5d_D_mf_args(case):
    basis_u, domain, column = case
    return (
        *gc_marker_arguments((0, 0, 0), domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        0.37,
        0.8,
        *gc_coupling_fields(41),
        basis_u,
        column,
    )


# (basis_u, index into geometry_domain(), first marker column of the filling)
CC_LIN_MHD_5D_CURLB_MF_CASES = tuple(
    (basis_u, domain, 19 if n % 2 == 0 else 20)
    for n, (basis_u, domain) in enumerate((basis_u, domain) for basis_u in (0, 2) for domain in GC_DOMAINS)
)


def cc_lin_mhd_5d_curlb_mf_args(case):
    basis_u, domain, column = case
    return (
        *gc_marker_arguments((0, 0, 0), domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *(xp.zeros((18, 20, 16)) for _ in range(3)),
        0.37,
        0.8,
        *gc_coupling_fields(44),
        basis_u,
        column,
    )


# (basis_u, index into geometry_domain())
CC_LIN_MHD_5D_GRADB_CASES = tuple((basis_u, domain) for basis_u in (0, 2) for domain in GC_DOMAINS)


def cc_lin_mhd_5d_gradB_args(case):
    basis_u, domain = case
    return (
        *gc_marker_arguments((0, 0, 0), domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *(xp.zeros((18, 20, 16)) for _ in range(3)),
        0.37,
        0.8,
        *gc_coupling_fields(47),
        *spline_coefficients(n=6, seed=50),  # grad_PB, grad_PBeq
        basis_u,
    )


# (basis_u, first marker column of the filling)
MARKER_OPERATOR_CASES = ((0, 19), (1, 20), (2, 19), (1, 19))


def marker_operator_dot_args(case):
    """The filling data of :class:`~struphy.pic.accumulation.particles_to_grid.MarkerOperator` in the (random) marker
    columns from `column`, applied to random coefficients s of the space `basis_u`."""
    basis_u, column = case
    args_markers, args_domain = marker_arguments((0, 0, 0))
    return (
        args_markers,
        derham_arguments(),
        args_domain,
        *(xp.zeros((18, 20, 16)) for _ in range(3)),
        *spline_coefficients(n=3, seed=53),
        basis_u,
        column,
    )


def eval_magnetic_energy_PBb_args(domain):
    """129 markers in domain `domain` of geometry_domain(): marker 0 is a hole, markers 1 and 2 have positions outside
    [0, 1) (folded in the non-periodic eta1, wrapped in the periodic eta2); the result goes to the diagnostics column."""
    args_markers, _ = marker_arguments((0, 0, 0))
    markers = args_markers.markers
    markers[0, 1] = 1.3
    markers[1, 2] = -0.4
    return (
        markers,
        derham_arguments(),
        geometry_domain(domain).args_domain,
        args_markers.first_diagnostics_idx,
        args_markers.mu_idx,
        *offset_coefficients(1, 56, 2.0),  # abs_B0
        *spline_coefficients(n=1, seed=57),  # PBb
        xp.array([False, True, True]),  # periodic
    )


def eval_gradB_ediff_args(domain):
    """129 markers in domain `domain` of geometry_domain(): marker 0 is a hole, the old positions (first_pusher_idx)
    are shifted by up to 0.05 and the midpoint of marker 2 lies outside [0, 1) (folded in the non-periodic eta1); the
    result goes to column 19."""
    args_markers, _ = marker_arguments((0, 0, 0))
    markers = args_markers.markers
    first = args_markers.first_pusher_idx
    markers[first : first + 3, 1:] += xp.asarray(np.random.default_rng(58).uniform(-0.05, 0.05, (3, N_MARKERS - 1)))
    markers[0, 2] = 1.3
    markers[first, 2] = 1.2
    return (
        args_markers,
        geometry_domain(domain).args_domain,
        derham_arguments(),
        *spline_coefficients(n=6, seed=59),  # gradB, grad_PB_b
        19,
        xp.array([False, True, True]),  # periodic
    )


# ---------------------------------------------------------------- hybrid MHD-kinetic 6D kernels (current and pressure coupling)

# the three spaces of u, by the basis_u argument of the accumulation kernels
U_SPACES = ("H1vec", "Hcurl", "Hdiv")


def hybrid_6d_markers(domain):
    """Markers of :func:`marker_arguments` (marker 0 a hole, marker 1 a boundary particle) in domain `domain` of
    geometry_domain()."""
    args_markers, _ = marker_arguments((0, 0, 0))
    return args_markers, geometry_domain(domain).args_domain


def accumulation_blocks(n):
    """`n` zeroed blocks of stencil matrix data for :func:`derham_arguments`, large enough for every space: N-splines
    (``8 + p`` functions) plus padding ``p`` on both sides per axis, and ``2 p + 1`` diagonals."""
    degree = np.array(DERHAM_DEGREE)
    shape = tuple(DERHAM_CELLS + 3 * degree) + tuple(2 * degree + 1)
    return tuple(xp.zeros(shape) for _ in range(n))


def accumulation_vectors(n):
    """`n` zeroed stencil vector data arrays, large enough for every span of :func:`derham_arguments`."""
    return tuple(xp.zeros((18, 20, 16)) for _ in range(n))


# (index into geometry_domain(), boundary_cut): the GC_DOMAINS, with and without markers in the boundary cut
BXU_CASES = tuple((domain, 0.1 if n % 2 == 0 else 0.0) for n, domain in enumerate(GC_DOMAINS))


def push_bxu_args(case):
    domain, boundary_cut = case
    return (0.2, 0, *hybrid_6d_markers(domain), derham_arguments(), *spline_coefficients(n=6, seed=60), boundary_cut)


def push_pc_GXu_args(domain):
    return (0.2, 0, *hybrid_6d_markers(domain), derham_arguments(), *spline_coefficients(n=9, seed=61))


# (boundary conditions, Butcher method, stage, index into geometry_domain(), use_perp_model)
PC_ETA_STAGE_CASES = tuple(
    (bc, method, stage, GC_DOMAINS[n % len(GC_DOMAINS)], n % 2 == 0)
    for n, (bc, method, stage) in enumerate(
        (bc, method, stage)
        for bc in BOUNDARY_CONDITIONS
        for method in ("forward_euler", "rk4")
        for stage in range(ButcherTableau(method).n_stages)
    )
)

# time step of push_pc_eta_stage: the random U and the velocities give logical velocities of order 10
PC_ETA_DT = 0.01


def push_pc_eta_stage_args(space):
    """The cases of push_pc_eta_stage_<space>: each stage is reached independently on each backend."""

    def build(case):
        import importlib

        name = f"push_pc_eta_stage_{space}"
        kernel = getattr(importlib.import_module(f"struphy.pic.pushing.kernels.{name}"), name)
        bc, method, stage, domain, use_perp_model = case
        args_markers, _ = marker_arguments(bc)
        args = (
            args_markers,
            geometry_domain(domain).args_domain,
            derham_arguments(),
            *spline_coefficients(n=3, seed=62),
            use_perp_model,
            *butcher_arguments(method)[:3],
        )
        # one thread per marker, as Pusher launches it
        for previous in range(stage):
            kernel(PC_ETA_DT, previous, *args, n_threads=args[0].n_markers)
        return (PC_ETA_DT, stage, *args)

    return build


# (basis_u, index into geometry_domain(), boundary_cut)
CC_6D_CASES = tuple(
    (basis_u, domain, 0.1 if n % 2 == 0 else 0.0)
    for n, (basis_u, domain) in enumerate((basis_u, domain) for basis_u in range(3) for domain in GC_DOMAINS)
)


def cc_lin_mhd_6d_1_args(case):
    basis_u, domain, boundary_cut = case
    return (
        *hybrid_6d_markers(domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *accumulation_blocks(3),
        *spline_coefficients(n=3, seed=63),
        basis_u,
        0.37,
        boundary_cut,
    )


def cc_lin_mhd_6d_2_args(case):
    basis_u, domain, boundary_cut = case
    return (
        *hybrid_6d_markers(domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *accumulation_blocks(6),
        *accumulation_vectors(3),
        *spline_coefficients(n=3, seed=64),
        basis_u,
        0.37,
        0.8,
        boundary_cut,
    )


def cc_lin_mhd_6d_1_mf_args(case):
    """The fillings go to the free marker columns 18 to 20 (as first_free_idx) or 20 to 22."""
    basis_u, domain, boundary_cut = case
    return (
        *hybrid_6d_markers(domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *spline_coefficients(n=3, seed=63),
        basis_u,
        0.37,
        boundary_cut,
        18 if domain % 2 == 0 else 20,
    )


def cc_lin_mhd_6d_2_mf_args(case):
    """The fillings go to the free marker columns 18 to 23."""
    basis_u, domain, boundary_cut = case
    return (
        *hybrid_6d_markers(domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *accumulation_vectors(3),
        *spline_coefficients(n=3, seed=64),
        basis_u,
        0.37,
        0.8,
        boundary_cut,
        18,
    )


# the pressure-coupling accumulation has 36 matrix blocks; three domains (diagonal, non-diagonal, spline Jacobian)
PC_DOMAINS = (0, 9, 12)


def pc_lin_mhd_6d_args(domain):
    return (
        *hybrid_6d_markers(domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *accumulation_blocks(36),
        *accumulation_vectors(9),
        0.37,
    )


# (n_v, index into geometry_domain())
PC_MF_CASES = tuple((n_v, domain) for n_v in (2, 3) for domain in GC_DOMAINS)


def pc_lin_mhd_6d_mf_args(case):
    """The fillings go to the free marker columns 18 to 23."""
    n_v, domain = case
    return (
        *hybrid_6d_markers(domain)[:1],
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *accumulation_vectors(9),
        0.37,
        n_v,
        18,
    )


# (basis_u, first of the six marker columns of the filling); column 19 reads the last marker column
MARKER_OPERATOR_SYMM_CASES = ((0, 18), (1, 18), (2, 18), (1, 19))


def marker_operator_pressure_dot_args(n_v):
    """The filling data of the pressure-coupling MarkerOperator in the (random) marker columns 18 to 23, applied to
    random 1-form coefficients s_1, s_2, s_3."""
    args_markers, args_domain = marker_arguments((0, 0, 0))
    return (
        args_markers,
        derham_arguments(),
        args_domain,
        *accumulation_vectors(9),
        *spline_coefficients(n=9, seed=65),
        n_v,
        18,
    )


# ---------------------------------------------------------------- accumulation


def charge_density_0form_args(bc):
    args_markers, args_domain = marker_arguments(bc)
    return (args_markers, derham_arguments(), args_domain, xp.zeros((18, 20, 16)))


def linear_vlasov_ampere_args(domain):
    """129 markers (a hole and a boundary particle) in domain `domain` of geometry_domain(); zeroed V1 data."""
    args_markers, _ = marker_arguments((0, 0, 0))
    f0_values = xp.asarray(np.random.default_rng(14).random(N_MARKERS))
    return (
        args_markers,
        derham_arguments(),
        geometry_domain(domain).args_domain,
        *v1_symm_accumulation_data(),
        f0_values,
    )


def vlasov_maxwell_args(domain):
    """129 markers (a hole, marker 0, and a boundary particle, marker 1, which is accumulated as in pyccel) in domain
    `domain` of geometry_domain(); zeroed V1 data."""
    args_markers, _ = marker_arguments((0, 0, 0))
    args_markers.markers[0, 0] = -1.0
    return (args_markers, derham_arguments(), geometry_domain(domain).args_domain, *v1_symm_accumulation_data())


# ---------------------------------------------------------------- spline evaluation


def eval_spline_mpi_markers_args(kind):
    """Spline values at 129 markers, one of them flagged."""
    markers = np.random.default_rng(5).random((3, 129))
    markers[0, 0] = -1.0  # not on the process domain: skipped
    return (xp.asarray(markers), *spline_evaluation_arguments(kind), xp.zeros(129))


def eval_spline_mpi_grid_args(sparse):
    """Spline values on a 7 x 5 x 4 grid (full or sparse meshgrid), one point flagged."""
    return lambda kind: (*evaluation_grid(sparse=sparse), *spline_evaluation_arguments(kind), xp.zeros((7, 5, 4)))


def eval_spline_mpi_tensor_product_fixed_args(kind):
    """Spline values on a 5 x 4 x 3 grid from pre-evaluated spans and (random) basis values."""
    _data, args_spline = spline_evaluation_arguments(kind)
    kind, pn, starts = args_spline.kind, args_spline.pn, args_spline.starts
    rng = np.random.default_rng(7)
    degree, kinds = (2, 3, 1), xp.to_numpy(kind)
    # spans of the 8 cells: p <= span <= p + 7
    spans = [xp.asarray(rng.integers(p, p + 8, size=n)) for p, n in zip(degree, (5, 4, 3))]
    bases = [xp.asarray(rng.random((n, p - k + 1))) for p, k, n in zip(degree, kinds, (5, 4, 3))]
    return (*spans, *bases, _data, kind, pn, starts, xp.zeros((5, 4, 3)))


# ---------------------------------------------------------------- geometry

# metric coefficients at 129 markers: every mapping for F, det(DF), DF^(-1) and G^(-1); the identity, DF and G for
# a diagonal, two non-diagonal analytic and three spline mappings; remove_outside and avoid_round_off alternate.
# (index into geometry_domain(), kind_coeff, remove_outside, avoid_round_off)
KERNEL_EVALUATE_PIC_CASES = tuple(
    (domain, kind_coeff, (domain + n) % 2 == 0, n % 2 == 1)
    for domain in range(N_GEOMETRY_DOMAINS)
    for n, kind_coeff in enumerate((0, 2, 3, 5))
) + tuple((domain, kind_coeff, kind_coeff == 1, True) for domain in (1, 2, 6, 10, 11, 12) for kind_coeff in (-1, 1, 4))


def kernel_evaluate_pic_args(case):
    domain, kind_coeff, remove_outside, avoid_round_off = case
    markers = logical_markers()
    mat_f = np.random.default_rng(6).random((markers.shape[1], 3, 3))
    return (
        xp.asarray(markers),
        kind_coeff,
        geometry_domain(domain).args_domain,
        xp.asarray(mat_f),
        remove_outside,
        avoid_round_off,
    )


# metric coefficients on a 7 x 5 x 4 grid: every mapping on a full and a sparse meshgrid, kind_coeff -1 to 5 and
# avoid_round_off varying. (index into geometry_domain(), kind_coeff, is_sparse_meshgrid, avoid_round_off)
KIND_COEFFS = (-1, 0, 1, 2, 3, 4, 5)
KERNEL_EVALUATE_CASES = tuple(
    (domain, KIND_COEFFS[(2 * domain + sparse) % len(KIND_COEFFS)], bool(sparse), (domain + sparse) % 2 == 0)
    for domain in range(N_GEOMETRY_DOMAINS)
    for sparse in (0, 1)
)


def kernel_evaluate_args(case):
    domain, kind_coeff, is_sparse_meshgrid, avoid_round_off = case
    eta1, eta2, eta3 = evaluation_grid(sparse=is_sparse_meshgrid)
    mat_f = np.random.default_rng(8).random((7, 5, 4, 3, 3))
    return (
        eta1,
        eta2,
        eta3,
        kind_coeff,
        geometry_domain(domain).args_domain,
        xp.asarray(mat_f),
        is_sparse_meshgrid,
        avoid_round_off,
    )


# every kind_fun of pull (0, 1, 10, 11, 12), push (the same) and tran (0, 1, 10-21) once, cycling through the
# analytic mappings; each spline mapping gets three further transforms
PULLPUSH_KINDS = (0, 1, 10, 11, 12)
TRAN_KINDS = (0, 1, *range(10, 22))
TRANSFORMS = (
    tuple((0, k) for k in PULLPUSH_KINDS) + tuple((1, k) for k in PULLPUSH_KINDS) + tuple((2, k) for k in TRAN_KINDS)
)
N_SPLINE_DOMAINS = N_GEOMETRY_DOMAINS - N_ANALYTIC_DOMAINS

# (index into geometry_domain(), kind_transform, kind_fun, a_has_holes, remove_outside)
KERNEL_PULLPUSH_PIC_CASES = tuple(
    (n % N_ANALYTIC_DOMAINS, kind_transform, kind_fun, n % 3 != 2, n % 2 == 0)
    for n, (kind_transform, kind_fun) in enumerate(TRANSFORMS)
) + tuple(
    (N_ANALYTIC_DOMAINS + n // 3, kind_transform, kind_fun, n % 3 != 2, n % 2 == 1)
    for n, (kind_transform, kind_fun) in enumerate(
        TRANSFORMS[(7 * j + 3 * s) % len(TRANSFORMS)] for s in range(N_SPLINE_DOMAINS) for j in range(3)
    )
)


def kernel_pullpush_pic_args(case):
    """Every third case passes `a` without holes (one row per inside marker); `a` and `out` have one row per
    marker."""
    domain, kind_transform, kind_fun, a_has_holes, remove_outside = case
    markers = logical_markers()
    rng = np.random.default_rng(9)
    n_comp = 1 if kind_fun < 10 else 3
    a = rng.normal(size=(markers.shape[1], n_comp))
    if not a_has_holes:
        a = a[inside_logical_cube(markers)]
    out = rng.random((markers.shape[1], 3))
    return (
        xp.asarray(a),
        xp.asarray(markers),
        kind_transform,
        kind_fun,
        geometry_domain(domain).args_domain,
        xp.asarray(out),
        remove_outside,
    )


# (index into geometry_domain(), kind_transform, kind_fun, is_sparse_meshgrid)
KERNEL_PULLPUSH_CASES = tuple(
    ((3 * n) % N_ANALYTIC_DOMAINS, kind_transform, kind_fun, n % 2 == 1)
    for n, (kind_transform, kind_fun) in enumerate(TRANSFORMS)
) + tuple(
    (N_ANALYTIC_DOMAINS + n // 3, kind_transform, kind_fun, n % 2 == 0)
    for n, (kind_transform, kind_fun) in enumerate(
        TRANSFORMS[(8 * j + 3 * s + 1) % len(TRANSFORMS)] for s in range(N_SPLINE_DOMAINS) for j in range(3)
    )
)


def kernel_pullpush_args(case):
    domain, kind_transform, kind_fun, is_sparse_meshgrid = case
    eta1, eta2, eta3 = evaluation_grid(sparse=is_sparse_meshgrid)
    rng = np.random.default_rng(10)
    n_comp = 1 if kind_fun < 10 else 3
    return (
        xp.asarray(rng.normal(size=(7, 5, 4, n_comp))),
        eta1,
        eta2,
        eta3,
        kind_transform,
        kind_fun,
        geometry_domain(domain).args_domain,
        is_sparse_meshgrid,
        xp.asarray(rng.random((7, 5, 4, 3))),
    )


def kernel_3d_mat_threads(args):
    """One thread per (element, codomain basis function, domain basis function), as the kernel's launch size."""
    from struphy.feec.kernels.kernel_3d_mat import _n_threads

    return _n_threads(args)


def kernel_3d_mat_args(case):
    """Mass-matrix assembly on 3 x 2 x 2 elements with mixed degrees and random quadrature data; `case` is the start
    index of the rows in direction 1 (1: the first row is a ghost row, local index -1)."""
    rng = np.random.default_rng(20 + case)
    ne, nq = (3, 2, 2), (3, 2, 2)
    pi, pj, pads = (2, 1, 1), (1, 2, 1), (2, 2, 2)
    starts = (case, 0, 0)
    spans = [xp.asarray(np.arange(n, dtype=np.int64) + p) for n, p in zip(ne, pi)]
    w = [xp.asarray(rng.random((n, q))) for n, q in zip(ne, nq)]
    bi = [xp.asarray(rng.random((n, p + 1, 1, q))) for n, p, q in zip(ne, pi, nq)]
    bj = [xp.asarray(rng.random((n, p + 1, 1, q))) for n, p, q in zip(ne, pj, nq)]
    mat_fun = xp.asarray(rng.normal(size=tuple(n * q for n, q in zip(ne, nq))))
    rows = tuple(n + p + 2 * pad for n, p, pad in zip(ne, pi, pads))
    data = xp.asarray(rng.normal(size=rows + tuple(2 * pad + 1 for pad in pads)))  # added to, not overwritten
    return (*spans, *pi, *pj, *starts, *pads, *w, *bi, *bj, mat_fun, data)


# ---------------------------------------------------------------- all kernels with a CUDA version

PUSHER_TOLERANCES = {"rtol": 1e-13, "atol": 1e-14}
GEOMETRY_TOLERANCES = {"rtol": 1e-10, "atol": 1e-10}
SPLINE_KINDS = ((0, 0, 0), (1, 0, 1))


def markers_of(index):
    """One thread per marker of argument `index`, a marker argument object."""
    return lambda args: args[index].n_markers


def columns_of(index):
    """One thread per column of argument `index`, an array of markers (one column per marker)."""
    return lambda args: args[index].shape[1]


def size_of(index, per_thread=1):
    """One thread per `per_thread` entries of argument `index`."""
    return lambda args: args[index].size // per_thread


# ---------------------------------------------------------------- diagnostics

# ---------------------------------------------------------------- marker diagnostics


def canonical_kinetic_particles_args(domain):
    """The markers of gc_marker_arguments (marker 0 is a hole); the result must be zero before the CUDA launch."""
    args_markers, args_domain = gc_marker_arguments((0, 0, 0), domain)
    return (xp.zeros(1), args_markers.markers, derham_arguments(), args_domain, *spline_coefficients(n=3, seed=101))


# maximum of |B| on 11 flux surfaces: larger than one and not linear in the table index
CANONICAL_MOMENTUM_BMAX_TABLE = 1.2 + np.linspace(0.0, 1.0, 11) ** 2


def eval_canonical_toroidal_moment_5d_args(shift_mode):
    """The energy (row 7) and psi (row 8) are in [0, 1), mu (row 4) in (-2, 2): markers with and without shift; the
    flux range (0.3, 0.7) leaves markers on both sides of the bmax table. Marker 2 has v_para = 0 (no shift)."""
    args_markers, _ = marker_arguments((0, 0, 0))
    args_markers.markers[3, 2] = 0.0
    return (
        args_markers.markers,
        derham_arguments(),
        args_markers.first_diagnostics_idx,
        args_markers.mu_idx,
        8,  # idx_can_momentum
        0.37,
        1.2,
        1.5,
        *offset_coefficients(1, 102, 5.0),  # absB
        shift_mode,
        0.3,
        0.7,
        xp.asarray(CANONICAL_MOMENTUM_BMAX_TABLE),
    )


def eval_canonical_toroidal_moment_6d_args(shift_mode):
    """As eval_canonical_toroidal_moment_5d_args, with the energy in row 10, mu, psi and v_para in rows 11 to 13."""
    args_markers, _ = marker_arguments((0, 0, 0))
    args_markers.markers[13, 2] = 0.0
    return (
        args_markers.markers,
        derham_arguments(),
        args_markers.first_diagnostics_idx,
        0.37,
        1.2,
        1.5,
        *offset_coefficients(1, 103, 5.0),  # absB
        shift_mode,
        -1.0,
        1.0,
        xp.asarray(CANONICAL_MOMENTUM_BMAX_TABLE),
    )


def eval_energy_5d_args(first_diagnostics_idx):
    args_markers, _ = marker_arguments((0, 0, 0))
    return (
        args_markers.markers,
        derham_arguments(),
        first_diagnostics_idx,
        args_markers.mu_idx,
        *offset_coefficients(1, 104, 2.0),  # absB
    )


def eval_magnetic_background_energy_args(first_diagnostics_idx):
    args_markers, args_domain = marker_arguments((0, 0, 0))
    return (
        args_markers.markers,
        derham_arguments(),
        args_domain,
        first_diagnostics_idx,
        args_markers.mu_idx,
        *offset_coefficients(1, 105, 2.0),  # abs_B0
    )


def eval_magnetic_moment_5d_args(first_diagnostics_idx):
    args_markers, _ = marker_arguments((0, 0, 0))
    return (
        args_markers.markers,
        derham_arguments(),
        first_diagnostics_idx,
        *offset_coefficients(1, 106, 5.0),  # absB
    )


def eval_guiding_center_from_6d_args(domain):
    """The Cartesian positions are read from the marker rows 17 to 19, the results go to the rows 17 to 23."""
    args_markers, args_domain = gc_marker_arguments((0, 0, 0), domain)
    return (
        args_markers.markers,
        derham_arguments(),
        args_domain,
        17,
        0.37,
        *offset_coefficients(3, 107, 3.0),  # b2
        *offset_coefficients(1, 108, 5.0),  # absB
    )


def thermal_energy_threads(args):
    """One thread per quadrature point, as the kernel's launch size."""
    from struphy.pic.diagnostics.kernels.thermal_energy import _n_threads

    return _n_threads(args)


def thermal_energy_args(domain):
    """Random positive density on 3 x 2 x 4 cells with 2 x 3 x 1 quadrature points each, partly below the threshold;
    the result must be zero before the CUDA launch."""
    rng = np.random.default_rng(109)
    pads, nel, nq = (1, 3, 2), (3, 2, 4), (2, 3, 1)
    density = rng.uniform(0.1, 3.0, tuple(n + 2 * p for n, p in zip(nel, pads)) + nq)
    density[2, 3, :, 1] = 1e-6  # replaced by 1
    density[1, 4, 3] = -1e-7  # replaced by 1
    return (
        xp.zeros(1),
        xp.asarray(density),
        *pads,
        *nel,
        *nq,
        *(xp.asarray(rng.random((n, q))) for n, q in zip(nel, nq)),  # w1, w2, w3
        *(xp.asarray(rng.uniform(0.1, 0.95, (n, q))) for n, q in zip(nel, nq)),  # pts1, pts2, pts3
        geometry_domain(domain).args_domain,
    )


# ---------------------------------------------------------------- field_pushers

# ---------------------------------------------------------------- field pushers (1-form fields, Pauli, diffusion)


def push_bxu_Hdiv_pauli_args(domain):
    return (
        0.2,
        0,
        *hybrid_6d_markers(domain),
        derham_arguments(),
        *DERHAM_DEGREE,
        *spline_coefficients(n=7, seed=121),  # b2, u2, b0
        xp.asarray(np.random.default_rng(122).random(N_MARKERS)),  # mu
    )


def push_vxb_1form_args(domain):
    """The first planes of the coefficients vanish, and with them the field at markers with small eta1, whose velocity
    must not change; markers 0 and 3 are skipped, marker 1 (a boundary particle) by the analytic kernel only."""
    coefficients = spline_coefficients(n=3, seed=123)
    for c in coefficients:
        c[:7] = 0.0
    return (0.2, 0, *gc_marker_arguments((0, 0, 0), domain), derham_arguments(), *coefficients)


def push_v_with_efield_mu_args(domain):
    """The magnetic moment is in marker row 7 (row 4, the default of marker_arguments, holds a velocity here)."""
    args_markers, args_domain = hybrid_6d_markers(domain)
    args_markers = type(args_markers)(
        args_markers.markers.copy(),
        args_markers.valid_mks.copy(),
        N_MARKERS,
        *MARKER_INDICES[:-1],
        7,  # mu_idx
        args_markers.bc_type.copy(),
        False,
    )
    return (0.2, 0, args_markers, args_domain, derham_arguments(), *spline_coefficients(n=6, seed=124), 0.7)


def push_vpar_with_efield_args(domain):
    """The fields keep B*_parallel, by which the kernel divides, away from zero."""
    (curl_unit_b_dot_b0,) = spline_coefficients(n=1, seed=129)
    return (
        0.2,
        0,
        *gc_marker_arguments((0, 0, 0), domain),
        derham_arguments(),
        0.37,
        *spline_coefficients(n=3, seed=125),  # e1
        *offset_coefficients(3, 126, 3.0),  # b2
        *spline_coefficients(n=3, seed=127),  # curl_unit_b2
        *offset_coefficients(1, 128, 5.0),  # B_dot_b
        0.1 * curl_unit_b_dot_b0,
        0.7,
    )


# (boundary conditions, Butcher method, stage, index into geometry_domain()): the GC_DOMAINS without a singular
# Jacobian at eta1 = 0, since markers are placed next to every boundary
DIFFUSION_DOMAINS = (0, 2, 5, 12)
DIFFUSION_STAGE_CASES = tuple(
    (bc, method, stage, DIFFUSION_DOMAINS[n % len(DIFFUSION_DOMAINS)])
    for n, (bc, method, stage) in enumerate(
        (bc, method, stage)
        for bc in BOUNDARY_CONDITIONS
        for method in ("forward_euler", "rk4")
        for stage in range(ButcherTableau(method).n_stages)
    )
)


def diffusion_markers(bc, domain):
    """Markers of :func:`marker_arguments`; markers 5 to 34 are next to a boundary (distance 2e-4), ten per axis on
    alternating sides, so that the small steps of the diffusion pushers take some of them across it."""
    args_markers, _ = marker_arguments(bc)
    markers = args_markers.markers
    for axis in range(3):
        markers[axis, 5 + axis : 35 : 6] = 2e-4
        markers[axis, 8 + axis : 35 : 6] = 1.0 - 2e-4
    markers[8:11] = markers[:3]  # the start positions, at first_pusher_idx
    return args_markers, geometry_domain(domain).args_domain


def push_deterministic_diffusion_stage_args(case):
    from struphy.pic.pushing.kernels.push_deterministic_diffusion_stage import push_deterministic_diffusion_stage

    bc, method, stage, domain = case
    args = (
        *diffusion_markers(bc, domain),
        derham_arguments(),
        *offset_coefficients(1, 130, 5.0),  # pi_u, a positive density
        *spline_coefficients(n=3, seed=131),  # pi_grad_u
        1.3,
        *butcher_arguments(method)[:3],
    )
    # reach this stage independently on each backend (one thread per marker, as Pusher launches it)
    for previous in range(stage):
        push_deterministic_diffusion_stage(0.05, previous, *args, n_threads=args[0].n_markers)
    return (0.05, stage, *args)


def push_random_diffusion_stage_args(case):
    from struphy.pic.pushing.kernels.push_random_diffusion_stage import push_random_diffusion_stage

    bc, method, stage, domain = case
    args = (
        *diffusion_markers(bc, domain),
        xp.asarray(np.random.default_rng(132).normal(size=(3, N_MARKERS))),  # noise
        0.5,
        *butcher_arguments(method)[:3],
    )
    # reach this stage independently on each backend (one thread per marker, as Pusher launches it)
    for previous in range(stage):
        push_random_diffusion_stage(0.02, previous, *args, n_threads=args[0].n_markers)
    return (0.02, stage, *args)


# ---------------------------------------------------------------- gc_pushers

# ---------------------------------------------------------------- guiding-centre evaluation kernels and pushers

# marker columns that the evaluation kernels write to; -1 skips a component
GC_EVAL_OUTPUT_COLUMNS = ((18, 19, 20), (24, -1, 21), (-1, 22, -1))
# (index into geometry_domain(), index into BSTAR_PARALLEL_ALPHAS, index into GC_EVAL_OUTPUT_COLUMNS)
GC_EVAL_CASES = tuple((0, alpha, output) for alpha in range(3) for output in range(3))
BSTAR_1FORM_CASES = tuple((domain, domain % 3, (domain // 3) % 3) for domain in range(N_GEOMETRY_DOMAINS))


def gc_evaluation_arguments(case):
    """``alpha, output_indices, args_markers, args_domain, args_derham`` of the evaluations of three components.

    The shifts are in [-0.5, 0.5), so eta + shift wraps around at both ends, v_parallel differs between n and
    (n+1, k), and markers 0 and 2 are holes."""
    domain, alpha, output = case
    args_markers, _ = marker_arguments((0, 0, 0))
    args_markers.markers[14:17] -= 0.5
    args_markers.markers[11] += 0.7
    args_markers.markers[0, 2] = -1.0  # a hole: pyccel tests markers[0, ip] == -1, not valid_mks
    return (
        xp.asarray(BSTAR_PARALLEL_ALPHAS[alpha]),
        xp.asarray(GC_EVAL_OUTPUT_COLUMNS[output], dtype=np.int64),
        args_markers,
        geometry_domain(domain).args_domain,
        derham_arguments(),
    )


def bstar_args(case):
    """The magnetic field as a 2-form (bstar_2form) or a 1-form (bstar_1form), and curl b_0 as a 2-form."""
    return (*gc_evaluation_arguments(case), 0.37, *spline_coefficients(n=6, seed=60))


def unit_b_1form_args(case):
    return (*gc_evaluation_arguments(case), *spline_coefficients(n=3, seed=61))


def grad_driftkinetic_hamiltonian_args(case):
    *evaluation, evaluate_e_field = case
    return (*gc_evaluation_arguments(evaluation), 0.37, *spline_coefficients(n=6, seed=62), evaluate_e_field)


def gc_iteration_arguments(bc, domain, scheme):
    """Markers of :func:`gc_marker_arguments` in the middle of an iterative discrete-gradient push, with ten free
    columns filled as the init and evaluation kernels of `scheme` do ("1st_order", "newton" or "2nd_order").

    The shifts have size 0.1 to 0.4 and either sign: eta^{n+1,k} - eta^n, by which the discrete gradients divide,
    keeps away from zero (round-off), and the Newton update moves markers across both boundaries. In the AXIS_DOMAINS
    the shift in eta1 is ten times smaller, so mid-points keep away from the axis. Exceptions, for the branches: marker
    4 has no shift and the same v_parallel at n and (n+1, k) (zero-distance branch), marker 5 no shift in eta2 only,
    marker 6 the same v_parallel, marker 7 v_parallel = 0 at (n+1, k) (absolute residual), and marker 8 shifts of 1e-9
    (below the threshold of the Newton kernels)."""
    args_markers, args_domain = gc_marker_arguments(bc, domain)
    old = args_markers.markers
    # ten free columns before the last one (the ID), more than marker_arguments() has
    markers = xp.concatenate([old[:-1], xp.zeros((5, N_MARKERS)), old[-1:]])

    rng = np.random.default_rng(63)
    shifts = rng.uniform(0.1, 0.4, (3, N_MARKERS)) * rng.choice([-1.0, 1.0], (3, N_MARKERS))
    if domain in AXIS_DOMAINS:
        shifts[0] *= 0.1
    shifts[:, 4] = 0.0
    shifts[1, 5] = 0.0
    shifts[:, 8] = 1e-9
    v_n = rng.uniform(0.5, 2.0, N_MARKERS)
    v_k = v_n + rng.uniform(0.1, 0.4, N_MARKERS)
    v_k[[4, 6]] = v_n[[4, 6]]
    v_k[7] = 0.0
    free = rng.normal(size=(10, N_MARKERS))  # Hamiltonians, B*^2 or b_0^1, gradients of the Hamiltonian
    if scheme != "2nd_order":
        free[1] = 5.0 + 0.5 * rng.random(N_MARKERS)  # sqrt(g) B*_parallel, by which the pushers divide

    # marker 0 stays a hole
    markers[3, 1:] = xp.asarray(v_k[1:])
    markers[11, 1:] = xp.asarray(v_n[1:])
    markers[14:17, 1:] = xp.asarray(shifts[:, 1:])
    markers[18:28, 1:] = xp.asarray(free[:, 1:])

    args_markers = type(args_markers)(
        markers,
        args_markers.valid_mks,
        N_MARKERS,
        *MARKER_INDICES,
        xp.asarray(bc, dtype=np.int64),
        False,
    )
    return args_markers, args_domain


def push_gc_discrete_gradient_1st_order_args(case):
    """Picard iteration, for push_gc_bxEstar_ and push_gc_Bstar_discrete_gradient_1st_order."""
    bc, domain, evaluate_e_field = case
    return (
        GC_DT,
        0,
        *gc_iteration_arguments(bc, domain, "1st_order"),
        derham_arguments(),
        0.37,
        *spline_coefficients(n=6, seed=64),  # grad_b_full, e_field
        evaluate_e_field,
    )


def push_gc_discrete_gradient_newton_args(case):
    """Newton iteration, for push_gc_bxEstar_dg_ and push_gc_Bstar_discrete_gradient_1st_order_newton."""
    bc, domain, evaluate_e_field = case
    return (
        GC_DT,
        0,
        *gc_iteration_arguments(bc, domain, "newton"),
        derham_arguments(),
        0.37,
        *spline_coefficients(n=8, seed=65),  # grad_b_full, B_dot_b, e_field, phi
        evaluate_e_field,
    )


def push_gc_Bstar_discrete_gradient_2nd_order_args(case):
    """The magnetic field as a 2-form, or as a 1-form for the _1form kernel."""
    bc, domain, evaluate_e_field = case
    curl_unit_b_dot_b0, *e_field = spline_coefficients(n=4, seed=66)
    return (
        GC_DT,
        0,
        *gc_iteration_arguments(bc, domain, "2nd_order"),
        derham_arguments(),
        0.37,
        *spline_coefficients(n=3, seed=67),  # grad_b_full
        *offset_coefficients(3, 68, 3.0),  # b2 or b1
        *spline_coefficients(n=3, seed=69),  # curl_unit_b2
        *offset_coefficients(1, 70, 5.0),  # B_dot_b
        0.1 * curl_unit_b_dot_b0,  # small: B*_parallel keeps away from zero
        *e_field,
        evaluate_e_field,
    )


def push_gc_bxEstar_explicit_multistage_args(case):
    from struphy.pic.pushing.kernels.push_gc_bxEstar_explicit_multistage import push_gc_bxEstar_explicit_multistage

    bc, method, stage, domain, pole, evaluate_e_field = case
    curl_unit_b_dot_b0, *e_field = spline_coefficients(n=4, seed=71)
    args = (
        *gc_marker_arguments(bc, domain, pole=pole),
        derham_arguments(),
        0.37,
        *spline_coefficients(n=6, seed=72),  # unit_b1, grad_b_full
        *offset_coefficients(1, 73, 5.0),  # B_dot_b
        0.1 * curl_unit_b_dot_b0,  # small: B*_parallel keeps away from zero
        *e_field,
        evaluate_e_field,
        *butcher_arguments(method)[:3],
    )
    # reach this stage independently on each backend (one thread per marker, as Pusher launches it)
    for previous in range(stage):
        push_gc_bxEstar_explicit_multistage(GC_DT, previous, *args, n_threads=args[0].n_markers)
    return (GC_DT, stage, *args)


def push_gc_Bstar_explicit_multistage_1form_args(case):
    """The arguments of push_gc_Bstar_explicit_multistage, with the magnetic field as a 1-form."""
    from struphy.pic.pushing.kernels.push_gc_Bstar_explicit_multistage_1form import (
        push_gc_Bstar_explicit_multistage_1form,
    )

    bc, method, stage, domain, pole, evaluate_e_field = case
    dt, _, *args = push_gc_Bstar_explicit_multistage_args((bc, method, 0, domain, pole, evaluate_e_field))
    # reach this stage with the 1-form kernel, as above
    for previous in range(stage):
        push_gc_Bstar_explicit_multistage_1form(dt, previous, *args, n_threads=args[0].n_markers)
    return (dt, stage, *args)


# ---------------------------------------------------------------- gc_coupling


def gc_coupling_aligned_fields(seed):
    """As :func:`gc_coupling_fields`, but B is parallel to b_0 up to a tenth of its size and curl b_0 is small, as in a
    tokamak: b_0 . B stays away from zero for B as a 2-form and as a 1-form (b_0 . G^{-1} B, on every mapping)."""
    norm_b = offset_coefficients(3, seed + 1, 2.0)
    return (
        *(3.0 * b_0 + 0.3 * b for b_0, b in zip(norm_b, spline_coefficients(3, seed))),
        *norm_b,
        *(0.1 * c for c in spline_coefficients(3, seed + 2)),
    )


def gc_coupling_velocity(space, seed):
    """Coefficients of U in `space` ("Hdiv", "H1vec", "Hcurl"); the 2-form is smaller by a factor of ten, because its
    D-splines are of order 8 (cells) per axis."""
    factor = 0.1 if space == "Hdiv" else 1.0
    return tuple(factor * c for c in spline_coefficients(3, seed))


def push_gc_cc_J1_args(space):
    """The arguments of push_gc_cc_J1_<space>(_1form) for a domain; marker 0 is a hole."""

    def build(domain):
        return (
            GC_DT,
            0,
            *gc_marker_arguments((0, 0, 0), domain),
            derham_arguments(),
            0.37,
            *gc_coupling_aligned_fields(130),
            *gc_coupling_velocity(space, 133),
        )

    return build


def push_gc_cc_J2_stage_args(name, space):
    """The GC_STAGE_CASES of the kernel `name`, each stage reached independently on each backend. Markers 5 to 28 start
    at a distance of 1e-4 from a face of the logical cube (not at eta1 = 0 or 1 in the AXIS_DOMAINS), so that some of
    them cross it: wrapped, reflected (and skipped in the later stages) or removed, by the boundary conditions."""

    def build(case):
        import importlib

        kernel = getattr(importlib.import_module(f"struphy.pic.pushing.kernels.{name}"), name)
        bc, method, stage, domain, pole, _ = case
        args_markers, args_domain = gc_marker_arguments(bc, domain, pole=pole)
        first = args_markers.first_pusher_idx
        for n in range(24):
            axis = n % 3
            if axis == 0 and (pole or domain in AXIS_DOMAINS):
                continue
            eta = 1e-4 if (n // 3) % 2 == 0 else 1.0 - 1e-4
            args_markers.markers[axis, 5 + n] = eta
            args_markers.markers[first + axis, 5 + n] = eta
        args = (
            args_markers,
            args_domain,
            derham_arguments(),
            0.37,
            *gc_coupling_aligned_fields(136),
            *gc_coupling_velocity(space, 139),
            *butcher_arguments(method)[:3],
        )
        # one thread per marker, as CurrentCoupling5DGradB launches it
        for previous in range(stage):
            kernel(GC_DT, previous, *args, n_threads=args[0].n_markers)
        return (GC_DT, stage, *args)

    return build


def push_gc_cc_J2_dg_init_Hdiv_args(domain):
    """Marker 0 is a hole, marker 3 has first_pusher_idx == -1 (both skipped)."""
    return (
        GC_DT,
        *gc_marker_arguments((0, 0, 0), domain),
        derham_arguments(),
        0.37,
        *gc_coupling_aligned_fields(140),
        *gc_coupling_velocity("Hdiv", 143),
    )


# (index into geometry_domain(), alpha, periodic): with and without the relaxation, eta1 folded or wrapped
GC_COUPLING_DG_CASES = tuple(
    (domain, alpha, (periodic1, True, True))
    for domain, (alpha, periodic1) in zip(GC_DOMAINS, ((0.5, False), (1.0, True), (1.0, False)) * 2)
)


def push_gc_cc_J2_dg_Hdiv_args(case):
    """The old positions (first_pusher_idx) are shifted by up to 0.05; the mid-point of marker 2 is above 1 and that of
    marker 3 (first_pusher_idx == -1, not skipped by this kernel) below 0, both wrapped in periodic directions and folded in the
    others."""
    domain, alpha, periodic = case
    args_markers, args_domain = gc_marker_arguments((0, 0, 0), domain)
    markers = args_markers.markers
    first = args_markers.first_pusher_idx
    markers[first : first + 3, 4:] += xp.asarray(np.random.default_rng(144).uniform(-0.05, 0.05, (3, N_MARKERS - 4)))
    markers[0, 2] = 1.3
    markers[first, 2] = 1.2
    return (
        GC_DT,
        args_markers,
        args_domain,
        derham_arguments(),
        0.37,
        *gc_coupling_aligned_fields(145),
        *gc_coupling_velocity("Hdiv", 148),
        alpha,
        xp.array(periodic),
    )


# ---------------------------------------------------------------- accum_5d

# ---------------------------------------------------------------- hybrid MHD-kinetic 5D accumulation (current coupling)


def gc_coupling_fields_1form(seed):
    """As :func:`gc_coupling_fields` for the 1-form kernels: B and b_0 are 1-forms, B*_parallel = b_0 . (G^{-1} B +
    epsilon v curl b_0 / sqrt(g)). The larger b_0 and the smaller curl keep it away from zero for every metric."""
    return (
        *offset_coefficients(3, seed, 3.0),
        *offset_coefficients(3, seed + 1, 2.0),
        *(0.3 * c for c in spline_coefficients(3, seed + 2)),
    )


# (basis_u, index into geometry_domain())
CC_LIN_MHD_5D_D_CASES = tuple((basis_u, domain) for basis_u in (0, 1, 2) for domain in GC_DOMAINS)
CC_LIN_MHD_5D_CURLB_CASES = tuple((basis_u, domain) for basis_u in (0, 2) for domain in GC_DOMAINS)


def cc_lin_mhd_5d_head(domain):
    """The first three arguments of the 5D accumulation kernels."""
    args_markers, args_domain = gc_marker_arguments((0, 0, 0), domain)
    return args_markers, derham_arguments(), args_domain


def cc_lin_mhd_5d_D_args(fields):
    """Arguments of cc_lin_mhd_5d_D(_1form); `fields` builds B, b_0 and curl b_0."""

    def build(case):
        basis_u, domain = case
        return (*cc_lin_mhd_5d_head(domain), *accumulation_blocks(3), 0.37, 0.8, *fields(70), basis_u)

    return build


def cc_lin_mhd_5d_D_mf_1form_args(case):
    basis_u, domain, column = case
    return (*cc_lin_mhd_5d_head(domain), 0.37, 0.8, *gc_coupling_fields_1form(73), basis_u, column)


def cc_lin_mhd_5d_M_args(domain):
    """The six matrix blocks are arguments of the kernel but not filled."""
    return (
        *cc_lin_mhd_5d_head(domain),
        *accumulation_blocks(6),
        *accumulation_vectors(3),
        *offset_coefficients(3, 76, 1.0),  # unit_b1
        0.8,
    )


def cc_lin_mhd_5d_curlb_args(fields):
    """Arguments of cc_lin_mhd_5d_curlb(_1form); `fields` builds B, b_0 and curl b_0."""

    def build(case):
        basis_u, domain = case
        return (
            *cc_lin_mhd_5d_head(domain),
            *accumulation_blocks(6),
            *accumulation_vectors(3),
            0.37,
            0.8,
            *fields(77),
            basis_u,
        )

    return build


def cc_lin_mhd_5d_curlb_mf_1form_args(case):
    basis_u, domain, column = case
    return (
        *cc_lin_mhd_5d_head(domain),
        *accumulation_vectors(3),
        0.37,
        0.8,
        *gc_coupling_fields_1form(80),
        basis_u,
        column,
    )


def cc_lin_mhd_5d_gradB_1form_args(case):
    basis_u, domain = case
    return (
        *cc_lin_mhd_5d_head(domain),
        *accumulation_vectors(3),
        0.37,
        0.8,
        *gc_coupling_fields_1form(83),
        *spline_coefficients(n=6, seed=86),  # grad_PB, grad_PBeq
        basis_u,
    )


def cc_lin_mhd_5d_gradB_dg_init_args(fields):
    """Arguments of cc_lin_mhd_5d_gradB_dg_init(_1form); `fields` builds B_eq, b_0 and curl b_0."""

    def build(case):
        basis_u, domain = case
        return (
            *cc_lin_mhd_5d_head(domain),
            *accumulation_vectors(3),
            0.37,
            0.8,
            *(0.3 * c for c in spline_coefficients(n=3, seed=87)),  # the perturbation b
            *fields(88),  # beq, unit_b1, curl_unit_b2
            *spline_coefficients(n=6, seed=91),  # grad_PB, grad_PBeq
            basis_u,
        )

    return build


def cc_lin_mhd_5d_gradB_dg_args(fields):
    """As the initial guess, with old positions (first_pusher_idx) shifted by up to 0.05; the midpoints of markers 2 and
    5 lie outside [0, 1), above (folded in the non-periodic eta1) and below (wrapped in the periodic eta2)."""
    init = cc_lin_mhd_5d_gradB_dg_init_args(fields)

    def build(case):
        args = init(case)
        args_markers = args[0]
        markers, first = args_markers.markers, args_markers.first_pusher_idx
        shift = np.random.default_rng(92).uniform(-0.05, 0.05, (3, N_MARKERS - 1))
        markers[first : first + 3, 1:] += xp.asarray(shift)
        markers[0, 2] = 1.3
        markers[first, 2] = 1.2
        markers[1, 5] = -0.2
        markers[first + 1, 5] = -0.3
        return (*args, 1.7, xp.array([False, True, True]))

    return build


# ---------------------------------------------------------------- accum_other


def div_u_weak_1form_args(bc):
    """The density at the markers (column first_free_idx) is positive; marker 1 is not a hole, but not valid either."""
    args_markers, args_domain = marker_arguments(bc)
    density = np.random.default_rng(71).uniform(0.5, 2.0, N_MARKERS)
    args_markers.markers[args_markers.first_free_idx] = xp.asarray(density)
    return (args_markers, derham_arguments(), args_domain, *accumulation_vectors(3))


# (index into geometry_domain(), first of the four marker columns of the filling)
LINEAR_VLASOV_AMPERE_MF_CASES = ((0, 18), (2, 20), (5, 18), (9, 20), (12, 18))


def linear_vlasov_ampere_mf_args(case):
    """As :func:`linear_vlasov_ampere_args`; the boundary particle (marker 1) gets a zero factor of the filling."""
    domain, column = case
    f0_values = xp.asarray(np.random.default_rng(14).random(N_MARKERS))
    args_markers, args_domain = hybrid_6d_markers(domain)
    return (args_markers, derham_arguments(), args_domain, *accumulation_vectors(3), f0_values, column)


# (index into geometry_domain(), first of the six marker columns of the filling)
VLASOV_MAXWELL_MF_CASES = ((0, 18), (2, 19), (5, 18), (9, 19), (12, 18))


def vlasov_maxwell_mf_args(case):
    domain, column = case
    args_markers, args_domain = hybrid_6d_markers(domain)
    return (args_markers, derham_arguments(), args_domain, *accumulation_vectors(3), column)


def dk_maxwell_fields():
    """B (2-form), curl b_0 (2-form), b_0 (1-form), B . b_0 and curl b_0 . b_0 (0-forms); B, b_0 and B . b_0 are offset
    so that B*_parallel stays away from zero."""
    return (
        *offset_coefficients(3, 72, 3.0),
        *spline_coefficients(n=3, seed=73),
        *offset_coefficients(3, 74, 1.0),
        *offset_coefficients(1, 75, 6.0),
        *spline_coefficients(n=1, seed=76),
    )


# (index into geometry_domain(), factor of the antisymmetric E x B part)
DK_MAXWELL_CASES = tuple((domain, 1.3 if n % 2 == 0 else 0.0) for n, domain in enumerate(GC_DOMAINS)) + ((2, -0.7),)


def dk_maxwell_args(case):
    domain, skew = case
    args_markers, args_domain = gc_marker_arguments((0, 0, 0), domain)
    return (
        args_markers,
        derham_arguments(),
        args_domain,
        *accumulation_blocks(9),
        *accumulation_vectors(3),
        0.37,
        skew,
        *dk_maxwell_fields(),
    )


# (index into geometry_domain(), first of the seven marker columns of the fillings, exb_cv)
DK_MAXWELL_MF_CASES = tuple((domain, 18 if n % 2 == 0 else 17, n // 2 % 2) for n, domain in enumerate(GC_DOMAINS))


def dk_maxwell_mf_args(case):
    domain, column, exb_cv = case
    args_markers, args_domain = gc_marker_arguments((0, 0, 0), domain)
    return (
        args_markers,
        derham_arguments(),
        args_domain,
        *accumulation_vectors(3),
        0.37,
        *dk_maxwell_fields(),
        column,
        exb_cv,
    )


# ---------------------------------------------------------------- pullback and implicit parallel drift-kinetic kernels


def push_gc_pullback_args(case):
    """dt = 0: only the shift by the 0-form; the mapping and the 1-form are then not evaluated."""
    domain, dt = case
    return (
        dt,
        0,
        *gc_marker_arguments((0, 0, 0), domain),
        derham_arguments(),
        0.37,
        *spline_coefficients(n=4, seed=110),  # c, grad
        *offset_coefficients(3, 111, 1.0),  # unit_b2
    )


def push_gc_em_pullback_stage_args(case):
    from struphy.pic.pushing.kernels.push_gc_em_pullback_stage import push_gc_em_pullback_stage

    bc, method, stage, domain, pole, _ = case
    args = (
        *gc_marker_arguments(bc, domain, pole=pole),
        derham_arguments(),
        0.37,
        *offset_coefficients(3, 112, 3.0),  # b2
        *spline_coefficients(n=3, seed=113),  # curl_unit_b2
        *offset_coefficients(3, 114, 1.0),  # unit_b1
        *spline_coefficients(n=3, seed=115),  # grad_b
        *offset_coefficients(1, 116, 5.0),  # abs_b0
        # small, so that B*_parallel stays away from zero (see push_gc_Bstar_explicit_multistage_args)
        0.1 * spline_coefficients(n=1, seed=117)[0],
        *spline_coefficients(n=11, seed=118),  # grad_phi, grad_a_s, a_h, grad_a_h, dt_a_s
        *butcher_arguments(method)[:3],
    )
    # reach this stage independently on each backend (one thread per marker, as Pusher launches it)
    for previous in range(stage):
        push_gc_em_pullback_stage(GC_DT, previous, *args, n_threads=args[0].n_markers)
    return (GC_DT, stage, *args)


# first of the six marker rows with c = B* / (sqrt(g) B*_parallel) and the mid-point
DK_IMPLICIT_COLUMN = 17


def dk_implicit_arguments(bc, domain):
    """Markers with random c and mid-points in the six rows from DK_IMPLICIT_COLUMN, and the coefficients of the
    magnetic field: B, curl b_0, |B_0| and a small curl b_0 . b_0 (B*_parallel stays away from zero)."""
    args_markers, args_domain = gc_marker_arguments(bc, domain)
    rng = np.random.default_rng(120)
    rows = np.concatenate((rng.normal(size=(3, N_MARKERS)), rng.random((3, N_MARKERS))))
    args_markers.markers[DK_IMPLICIT_COLUMN : DK_IMPLICIT_COLUMN + 6] = xp.asarray(rows)
    fields = (
        *offset_coefficients(3, 121, 3.0),
        *spline_coefficients(n=3, seed=122),
        *offset_coefficients(1, 123, 5.0),
        0.1 * spline_coefficients(n=1, seed=124)[0],
    )
    return args_markers, args_domain, fields


# (index into geometry_domain(), mode): the right-hand side (0) and the matrix-vector product (1)
DK_PARALLEL_IMPLICIT_CASES = tuple((domain, mode) for domain in GC_DOMAINS for mode in (0, 1))


def dk_parallel_implicit_args(case):
    domain, mode = case
    args_markers, args_domain, fields = dk_implicit_arguments((0, 0, 0), domain)
    return (
        args_markers,
        derham_arguments(),
        args_domain,
        *accumulation_vectors(2),
        mode,
        *spline_coefficients(n=2, seed=125),  # x_phi, x_b
        0.05,
        0.37,
        1.7,
        DK_IMPLICIT_COLUMN,
        *fields,
    )


# (boundary conditions, index into geometry_domain(), stage): the predictor (0) and the update (1)
PUSH_GC_PARALLEL_IMPLICIT_CASES = tuple(
    (bc, GC_DOMAINS[(n + stage) % len(GC_DOMAINS)], stage)
    for n, bc in enumerate(BOUNDARY_CONDITIONS)
    for stage in (0, 1)
) + tuple(((0, 0, 0), domain, 0) for domain in GC_DOMAINS)


def push_gc_parallel_implicit_args(case):
    bc, domain, stage = case
    args_markers, args_domain, fields = dk_implicit_arguments(bc, domain)
    return (
        GC_DT,
        stage,
        args_markers,
        args_domain,
        derham_arguments(),
        0.37,
        DK_IMPLICIT_COLUMN,
        *fields,
        *spline_coefficients(n=3, seed=126),  # grad_b
        *spline_coefficients(n=2, seed=127),  # x_phi, x_b
    )


# ---------------------------------------------------------------- splines

EVALUATE_DEGREES = (2, 3, 1)
EVALUATE_CELLS = 8


def evaluate_spline_space(ndim):
    """``*knots, *degrees, *ind, coeff`` of the serial evaluation kernels: degrees 2, 3, 1 on 8 cells, clamped knots.

    The global indices of the last spline of each element wrap around, so ``ind`` is not just span - degree + i.
    """
    degrees = EVALUATE_DEGREES[:ndim]
    knots = [np.r_[np.zeros(p), np.linspace(0, 1, EVALUATE_CELLS + 1), np.ones(p)] for p in degrees]
    ind = [(np.arange(EVALUATE_CELLS)[:, None] + np.arange(p + 1)[None, :]) % (EVALUATE_CELLS + p - 1) for p in degrees]
    coeff = np.random.default_rng(41).normal(size=tuple(EVALUATE_CELLS + p for p in degrees))
    return (
        *(xp.asarray(t) for t in knots),
        *degrees,
        *(xp.asarray(i.astype(np.int64)) for i in ind),
        xp.asarray(coeff),
    )


def evaluate_points(ndim, layout):
    """Evaluation points on 7 (x 5 (x 4)) values per axis, both boundaries included, and the shape of the output.

    `layout`: ``"tensor_product"`` (1d arrays), ``"matrix"`` (full arrays, different points per entry) or ``"sparse"``.
    """
    shape = (7, 5, 4)[:ndim]
    rng = np.random.default_rng(42)
    if layout == "matrix":
        points = [rng.random(shape) for _ in shape]
        for axis in range(ndim):
            points[axis].flat[axis] = 0.0
            points[axis].flat[-1 - axis] = 1.0
    else:
        points = [np.r_[0.0, rng.random(n - 2), 1.0] for n in shape]
        if layout == "sparse":
            points = [x.reshape([-1 if i == axis else 1 for i in range(ndim)]) for axis, x in enumerate(points)]
    return [xp.asarray(x) for x in points], shape


def evaluate_spline_args(ndim, layout):
    """Builder of the arguments of evaluate_vector and evaluate_<layout>(_2d); a case is the kind of the spline."""

    def build(kind):
        points, shape = evaluate_points(ndim, layout)
        return (*evaluate_spline_space(ndim), *points, xp.zeros(shape), kind)

    return build


def eval_spline_mpi_tensor_product_args(kind):
    """Spline values at the tensor product of 7, 5 and 4 points, one flagged point per axis (entries unchanged)."""
    points = [np.linspace(0.0, 1.0, n) for n in (7, 5, 4)]
    for axis, x in enumerate(points):
        x[axis + 1] = -1.0  # not on the process domain: skipped
    return (*(xp.asarray(x) for x in points), *spline_evaluation_arguments(kind), xp.full((7, 5, 4), 17.0))


EVALUATE_KINDS_1D = (0, 1, 2, 3)
EVALUATE_KINDS_2D = (0, 11, 12, 2, 31, 32, 41, 42, 43)
EVALUATE_KINDS_3D = (0, 11, 12, 13, 21, 22, 23, 3, 41, 42, 43)
# derivatives and sums over normal coefficients cancel: compare absolutely (second derivatives reach O(1e3))
EVALUATE_TOLERANCES = {"rtol": 1e-11, "atol": 1e-10}


# ---------------------------------------------------------------- shared_modules

# ---------------------------------------------------------------- array kernels (stencils, sampling, filter, orbits)


def band_to_stencil_1d_args(p):
    """8 x 8 banded matrix (more columns than the 2 p + 1 diagonals), which wraps around periodically."""
    rng = np.random.default_rng(70)
    return xp.asarray(rng.normal(size=(8, 8))), xp.asarray(rng.random((8, 2 * p + 1)))


def band_to_stencil_2d_args(degree):
    rng = np.random.default_rng(71)
    rows = (6, 7)
    diagonals = tuple(2 * p + 1 for p in degree)
    return xp.asarray(rng.normal(size=rows + rows)), xp.asarray(rng.random(rows + diagonals))


def band_to_stencil_3d_args(degree):
    """Different numbers of rows and columns in direction 3 (the rows of one process)."""
    rng = np.random.default_rng(72)
    rows, columns = (4, 5, 3), (4, 5, 6)
    diagonals = tuple(2 * p + 1 for p in degree)
    return xp.asarray(rng.normal(size=rows + columns)), xp.asarray(rng.random(rows + diagonals))


def l2_projection_V0_args(starts0):
    """9 x 7 x 5 quadrature points in random order on the splines of derham_arguments(); vec is added to."""
    rng = np.random.default_rng(73)
    knots = [np.r_[np.zeros(p), np.linspace(0, 1, DERHAM_CELLS + 1), np.ones(p)] for p in DERHAM_DEGREE]
    nr_points = (9, 7, 5)
    return (
        xp.asarray(DERHAM_DEGREE, dtype=np.int64),
        *(xp.asarray(t) for t in knots),
        xp.asarray(starts0, dtype=np.int64),
        xp.asarray(rng.normal(size=(18, 20, 16))),
        *(xp.asarray(rng.random(n)) for n in nr_points),  # quad_locs
        *(xp.asarray(rng.random(n)) for n in nr_points),  # scaled_wts
        xp.asarray(rng.normal(size=nr_points)),
    )


def weighted_arc_lengths_flux_surface_args(kind):
    """A closed, up-down asymmetric flux surface with 34 unevenly spaced points (the first one repeated at the end)."""
    xi = np.linspace(0.0, 1.0, 34)
    theta = 2 * np.pi * (xi + 0.05 * np.sin(2 * np.pi * xi))
    r = 3.0 + np.cos(theta + 0.3 * np.sin(theta))
    z = 1.6 * np.sin(theta) + 0.1 * np.cos(theta)
    grad_psi = 1.5 + 0.5 * np.cos(theta)
    return *(xp.asarray(a) for a in (r, z, grad_psi)), xp.zeros(xi.size - 1), kind


def matvec_1d_kernel_args(add):
    """Rows 4 to 13 with different paddings of domain and codomain; the padding of `out` keeps its random values."""
    rng = np.random.default_rng(74)
    s_in, p_in, s_out, e_out, p_out = 3, 2, 4, 13, 3
    rows = e_out - s_out + 1 + 2 * p_out
    return (
        xp.asarray(rng.normal(size=(rows, 2 * p_in + 1))),
        xp.asarray(rng.normal(size=16)),
        xp.asarray(rng.random(rows)),
        *(s_in, p_in, add, s_out, e_out, p_out),
    )


# `add` of the last row in each direction
STENCIL_ADD_CASES = ((0, 0, 0), (1, 1, 1), (1, 0, 1), (0, 1, 0))


def matvec_3d_kernel_args(add):
    """5 x 4 x 3 rows with different start indices and paddings of domain and codomain."""
    rng = np.random.default_rng(75)
    n_rows, p_in, p_out = np.array([5, 4, 3]), np.array([1, 2, 1]), np.array([2, 1, 1])
    s_in, s_out = np.array([2, 0, 2]), np.array([3, 0, 2])
    e_out = s_out + n_rows - 1
    rows = tuple(n_rows + 2 * p_out)
    return (
        xp.asarray(rng.normal(size=rows + tuple(2 * p_in + 1))),
        xp.asarray(rng.normal(size=tuple(n_rows + 2 * p_in + 1))),
        xp.asarray(rng.random(rows)),
        *(xp.asarray(a, dtype=np.int64) for a in (s_in, p_in, add, s_out, e_out, p_out)),
    )


def transpose_1d_kernel_args(add):
    """Rows 4 to 13 of matT with 2 * p_in + 1 diagonals, from a matrix with 2 * p_out + 1 diagonals."""
    rng = np.random.default_rng(76)
    s_in, p_in, s_out, e_out, p_out = 4, 2, 4, 13, 3
    n_rows = e_out - s_out + 1
    return (
        xp.asarray(rng.normal(size=(n_rows + 2 * p_in, 2 * p_out + 1))),
        xp.asarray(rng.random((n_rows + 2 * p_out, 2 * p_in + 1))),
        *(s_in, p_in, add, s_out, e_out, p_out),
    )


def transpose_3d_kernel_args(add):
    rng = np.random.default_rng(77)
    n_rows, p_in, p_out = np.array([4, 3, 3]), np.array([1, 2, 1]), np.array([2, 2, 1])
    s_in = s_out = np.array([3, 0, 2])
    e_out = s_out + n_rows - 1
    return (
        xp.asarray(rng.normal(size=tuple(n_rows + 2 * p_in) + tuple(2 * p_out + 1))),
        xp.asarray(rng.random(tuple(n_rows + 2 * p_out) + tuple(2 * p_in + 1))),
        *(xp.asarray(a, dtype=np.int64) for a in (s_in, p_in, add, s_out, e_out, p_out)),
    )


# every form with every component, periodic and clamped directions, on the whole domain and on an inner block of it.
# (form, component dir, spl_kind, whether the process owns the whole domain, alpha)
THREE_POINT_FILTER_CASES = (
    (0, 0, (False, True, False), True, 0.5),
    (1, 0, (False, False, False), True, 0.3),
    (1, 1, (True, False, True), True, 0.5),
    (1, 2, (False, True, False), True, 0.7),
    (2, 0, (False, False, False), True, 0.5),
    (2, 1, (False, False, True), True, 0.3),
    (2, 2, (True, True, False), True, 0.5),
    (3, 0, (False, False, False), True, 0.6),
    (1, 1, (False, False, False), False, 0.5),
)


def apply_three_point_filter_3d_args(case):
    form, axis, spl_kind, whole_domain, alpha = case
    num_elements, pn = np.array([6, 5, 4]), np.array([2, 3, 1])
    is_d_spline = {0: np.zeros(3, bool), 1: np.arange(3) == axis, 2: np.arange(3) != axis, 3: np.ones(3, bool)}[form]
    ends = np.where(spl_kind, num_elements - 1, num_elements + pn - 1 - is_d_spline)
    starts = np.zeros(3, dtype=np.int64)
    if not whole_domain:  # no left boundary in direction 1, no right boundary in direction 2, neither in direction 3
        starts += (2, 0, 1)
        ends -= (0, 2, 1)
    vec = xp.asarray(np.random.default_rng(78).normal(size=tuple(ends + 1 - starts + 2 * pn)))
    return (
        vec,
        vec.copy(),
        axis,
        form,
        xp.asarray(num_elements, dtype=np.int64),
        xp.asarray(spl_kind, dtype=bool),
        xp.asarray(pn, dtype=np.int64),
        xp.asarray(starts, dtype=np.int64),
        xp.asarray(ends, dtype=np.int64),
        alpha,
    )


def set_particles_symmetric_args(n_images, n_dims):
    """Builder for `n_images` images of each of `case` random points with `n_dims` coordinates."""

    def build(n_points):
        rng = np.random.default_rng(79)
        return xp.asarray(rng.random((n_points, n_dims))), xp.asarray(rng.random((6, n_images * n_points)))

    return build


def tile_int_kernel_args(n_quad):
    """3 x 2 x 4 tiles with `n_quad` quadrature points in each direction."""
    rng = np.random.default_rng(80)
    n_tiles = (3, 2, 4)
    return (
        xp.asarray(rng.normal(size=tuple(n * q for n, q in zip(n_tiles, n_quad)))),
        *(xp.asarray(rng.random(q)) for q in n_quad),
        xp.asarray(rng.random(n_tiles)),
    )


def eval_magnetic_energy_args(domain):
    """129 markers with eta1 >= 0.1 in domain `domain` of geometry_domain(): marker 0 is a hole; the result goes to the
    diagnostics column, the magnetic moment is in the next one."""
    args_markers, _ = marker_arguments((0, 0, 0))
    markers = args_markers.markers
    markers[0, 1:] = 0.1 + 0.8 * markers[0, 1:]
    return (
        markers,
        derham_arguments(),
        geometry_domain(domain).args_domain,
        args_markers.first_diagnostics_idx,
        *offset_coefficients(1, 81, 2.0),  # abs_B0
        *spline_coefficients(n=6, seed=82),  # norm_b1, b
    )


def calculate_guiding_center_from_6d_args(n_cols):
    """40 saved orbits (one row per marker) with `n_cols` columns; marker 3 is lost (zero position)."""
    rng = np.random.default_rng(83)
    markers = rng.normal(size=(40, n_cols))
    markers[3] = 0.0
    B_cart = rng.normal(size=(40, 3)) + 3.0
    B_cart[3] = 0.0
    return xp.asarray(markers), xp.asarray(B_cart)


# ---------------------------------------------------------------- feec

# ---------------------------------------------------------------- FEEC assembly kernels


def feec_threads(name):
    """The launch size of the FEEC kernel `name`, as its folder declares it (``_n_threads``)."""
    import importlib

    return lambda args: importlib.import_module(f"struphy.feec.kernels.{name}")._n_threads(args)


# elements and quadrature points per direction
FEEC_ELEMENTS, FEEC_QUADS = (3, 2, 2), (3, 2, 2)
# degrees of the codomain and of the domain, paddings (at least the degrees)
FEEC_PI, FEEC_PJ, FEEC_PADS = (2, 1, 1), (1, 2, 1), (2, 3, 2)
FEEC_TOLERANCES = {"rtol": 1e-12, "atol": 1e-13}


def feec_grid(rng, dims, degree):
    """Spans, quadrature weights and random basis values of the directions `dims`, for splines of degrees `degree`
    (one per entry of `dims`)."""
    sizes = [(FEEC_ELEMENTS[d], FEEC_QUADS[d]) for d in dims]
    spans = [xp.asarray(np.arange(n, dtype=np.int64) + p) for (n, _), p in zip(sizes, degree)]
    wts = [xp.asarray(rng.random((n, q))) for n, q in sizes]
    # two derivatives, as in the quadrature grids: the kernels take the values, index 0
    bases = [xp.asarray(rng.random((n, p + 1, 2, q))) for (n, q), p in zip(sizes, degree)]
    return spans, wts, bases


def feec_weight(rng, dims):
    """Random function values at the quadrature points (flattened per direction)."""
    return xp.asarray(rng.normal(size=tuple(FEEC_ELEMENTS[d] * FEEC_QUADS[d] for d in dims)))


def feec_rows(dims, degree, pads):
    """Shape of the vector data (the rows of the matrix data), with ghost regions."""
    return tuple(FEEC_ELEMENTS[d] + p + 2 * pad for d, p, pad in zip(dims, degree, pads))


def feec_mat_args(ndim):
    """Arguments of kernel_1d_mat and kernel_2d_mat; `case` is the start index of the rows in direction 1 (1: the first
    row is a ghost row, local index -1)."""

    def build(case):
        rng = np.random.default_rng(40 + case)
        dims = range(ndim)
        pi, pj, pads, starts = FEEC_PI[:ndim], FEEC_PJ[:ndim], FEEC_PADS[:ndim], (case, 0)[:ndim]
        spans, wts, bi = feec_grid(rng, dims, pi)
        _, _, bj = feec_grid(rng, dims, pj)
        # added to, not overwritten
        data = xp.asarray(rng.normal(size=feec_rows(dims, pi, pads) + tuple(2 * pad + 1 for pad in pads)))
        return (*spans, *pi, *pj, *starts, *pads, *wts, *bi, *bj, feec_weight(rng, dims), data)

    return build


def feec_vec_args(ndim):
    """Arguments of kernel_1d_vec, kernel_2d_vec, kernel_3d_vec and kernel_3d_diag; `case` as in feec_mat_args."""

    def build(case):
        rng = np.random.default_rng(50 + case)
        dims = range(ndim)
        pi, pads, starts = FEEC_PI[:ndim], FEEC_PADS[:ndim], (case, 0, 0)[:ndim]
        spans, wts, bi = feec_grid(rng, dims, pi)
        data = xp.asarray(rng.normal(size=feec_rows(dims, pi, pads)))  # added to, not overwritten
        return (*spans, *pi, *starts, *pads, *wts, *bi, feec_weight(rng, dims), data)

    return build


def feec_eval_args(ndim):
    """Arguments of kernel_1d_eval, kernel_2d_eval and kernel_3d_eval; `case` as in feec_mat_args. The output is larger
    than the quadrature grid by one entry per direction, which the kernels set to zero."""

    def build(case):
        rng = np.random.default_rng(60 + case)
        dims = range(ndim)
        pi, pads, starts = FEEC_PI[:ndim], FEEC_PADS[:ndim], (case, 0, 0)[:ndim]
        spans, _, bi = feec_grid(rng, dims, pi)
        coeffs_data = xp.asarray(rng.normal(size=feec_rows(dims, pi, pads)))
        values = xp.asarray(rng.normal(size=tuple(FEEC_ELEMENTS[d] * FEEC_QUADS[d] + 1 for d in dims)))
        return (*spans, *pi, *starts, *pads, *bi, coeffs_data, values)

    return build


def kernel_3d_matrixfree_args(case):
    """Different degrees and paddings of the domain and the codomain; `case` = (start index of the codomain, of the
    domain) in direction 1."""
    rng = np.random.default_rng(70 + 2 * case[0] + case[1])
    dims, padsj = range(3), (1, 2, 3)
    spansi, wts, bi = feec_grid(rng, dims, FEEC_PI)
    spansj, _, bj = feec_grid(rng, dims, FEEC_PJ)
    return (
        *spansi,
        *spansj,
        *FEEC_PI,
        *FEEC_PJ,
        *(case[0], 0, 0),
        *(case[1], 0, 0),
        *FEEC_PADS,
        *padsj,
        *wts,
        *bi,
        *bj,
        feec_weight(rng, dims),
        xp.asarray(rng.normal(size=feec_rows(dims, FEEC_PI, FEEC_PADS))),  # added to, not overwritten
        xp.asarray(rng.normal(size=feec_rows(dims, FEEC_PJ, padsj))),
    )


def surface_kernel_3d_mat_args(case):
    """`case` = (normal direction, first or last basis function of that direction, start index in direction 0)."""
    normal_dir, at_end, start = case
    rng = np.random.default_rng(80 + 10 * normal_dir + 2 * at_end + start)
    dims = [d for d in range(3) if d != normal_dir]
    spans, wts, bi = feec_grid(rng, dims, [FEEC_PI[d] for d in dims])
    _, _, bj = feec_grid(rng, dims, [FEEC_PJ[d] for d in dims])
    boundary_index = FEEC_ELEMENTS[normal_dir] + FEEC_PI[normal_dir] - 1 if at_end else 0
    rows = feec_rows(range(3), FEEC_PI, FEEC_PADS)
    data = xp.asarray(rng.normal(size=rows + tuple(2 * pad + 1 for pad in FEEC_PADS)))  # added to, not overwritten
    return (
        *spans,
        *FEEC_PI,
        *FEEC_PJ,
        *(start, 0, 0),
        *FEEC_PADS,
        *wts,
        *bi,
        *bj,
        boundary_index,
        normal_dir,
        feec_weight(rng, dims),
        data,
    )


def surface_kernel_3d_vec_args(case):
    """`case` = (global index of the surface in direction 0, start index in direction 1)."""
    boundary_index, start = case
    rng = np.random.default_rng(110 + 2 * boundary_index + start)
    dims = (1, 2)
    spans, wts, bi = feec_grid(rng, dims, FEEC_PI[1:])
    data = xp.asarray(rng.normal(size=feec_rows(range(3), FEEC_PI, FEEC_PADS)))  # added to, not overwritten
    return (
        *spans,
        *FEEC_PI,
        *(0, start, 0),
        *FEEC_PADS,
        *wts,
        *bi,
        boundary_index,
        feec_weight(rng, dims),
        data,
    )


def assemble_dofs_direction(rng, kind):
    """One direction of the assemble_dofs kernels: the 5 DOFs (rows) 1, ..., 5 of a periodic space with 8 basis
    functions of degree 2.

    `kind` is "interpolation" (one point per DOF), "histopolation" (three points per cell, all cells split in two, as
    for an even degree) or "larger_output" (as "interpolation", with more output than input basis functions and output
    splines of degree 1, i.e. another cut-off for the column index).
    """
    n_dofs, start, dim_in, p = 5, 1, 8, 2
    n_sub, nq = (2, 3) if kind == "histopolation" else (1, 1)
    sub = np.tile(np.arange(n_sub, dtype=np.int64), n_dofs)
    dof = np.repeat(np.arange(start, start + n_dofs), n_sub)
    # the non-zero basis functions are dof - 1, dof, dof + 1; for "larger_output" they are dof, dof + 1, dof + 2, where
    # the cut-off 1 moves the last one to another column
    span = np.repeat((dof + (2 if kind == "larger_output" else 1))[:, None], nq, axis=1)
    # periodic images, so that both corrections of the column index are used
    span[dof == start] += dim_in
    span[dof == start + n_dofs - 1] -= dim_in
    if nq > 1:
        span[0, -1] += 1  # the span may change inside an interval
    return {
        "wts": rng.random((sub.size, nq)),
        "span": span.astype(np.int64),
        "basis": rng.random((sub.size, nq, p + 1)),
        "sub": sub,
        "dim_in": dim_in,
        "dim_out": dim_in + 1 if kind == "larger_output" else dim_in,
        "p_out": 1 if kind == "larger_output" else p,
        "points": sub.size * nq,
        "rows": n_dofs,
        "start": start,
    }


ASSEMBLE_DOFS_KINDS = ("interpolation", "histopolation", "larger_output")


def assemble_dofs_args(kinds):
    """Arguments of assemble_dofs_for_weighted_basisfuns_{1,2,3}d, with one kind of :func:`assemble_dofs_direction` per
    direction. The output starts with random values, which the kernels overwrite."""
    rng = np.random.default_rng(120 + sum(3**n * ASSEMBLE_DOFS_KINDS.index(kind) for n, kind in enumerate(kinds)))
    ndim = len(kinds)
    dirs = [assemble_dofs_direction(rng, kind) for kind in kinds]
    starts = np.array([d["start"] for d in dirs], dtype=np.int64)
    ends = starts + np.array([d["rows"] - 1 for d in dirs], dtype=np.int64)
    # the paddings of the input space (columns) hold the largest index difference after the correction, 2 - 8 = -6
    pads_in, pads_out = np.full(ndim, 6, dtype=np.int64), np.full(ndim, 1, dtype=np.int64)
    if ndim == 3:
        pads_in[1:] = 2  # smaller matrix; no "larger_output" in these directions
    mat = rng.normal(size=(*(d["rows"] + 2 * pad for d, pad in zip(dirs, pads_out)), *(2 * pads_in + 1)))
    return (
        xp.asarray(mat),
        *(xp.asarray(index) for index in (starts, ends, pads_in, starts, ends, pads_out)),
        xp.asarray(rng.normal(size=tuple(d["points"] for d in dirs))),
        *(xp.asarray(d[key]) for key in ("wts", "span", "basis", "sub") for d in dirs),
        *(d[key] for key in ("dim_in", "dim_out", "p_out") for d in dirs),
    )


def hybrid_weight_args(domain):
    """Every mapping on 2 x 1 x 2 elements; the density is below the threshold 0.001 at some points."""
    rng = np.random.default_rng(130)
    ne, nq, pads = (2, 1, 2), (2, 3, 2), (1, 2, 1)
    pts = [xp.asarray(rng.uniform(0.1, 0.9, (n, q))) for n, q in zip(ne, nq)]
    spans = [xp.asarray(np.arange(n, dtype=np.int64)) for n in ne]
    wts = [xp.asarray(rng.random((n, q))) for n, q in zip(ne, nq)]
    data = [xp.asarray(rng.normal(size=tuple(n * q for n, q in zip(ne, nq)))) for _ in range(3)]
    n_data = rng.uniform(0.5, 1.5, tuple(n + 2 * pad for n, pad in zip(ne, pads)) + nq)
    n_data[..., 0, 1, :] = 1e-4
    return (*pads, *pts, *spans, *nq, *wts, *data, xp.asarray(n_data), geometry_domain(domain).args_domain)


# ---------------------------------------------------------------- local_projectors

# ---------------------------------------------------------------- local projector kernels

# number of B-splines per direction, and the degrees with periodic and with clamped splines (clamped local projectors
# need a degree of at least 3; degree 4 on 9 splines reaches every branch of select_quasi_points, periodic degree 1 is
# the special case of compute_shifts)
LOCAL_PROJ_NBASIS = (7, 9, 8)
LOCAL_PROJ_DEGREE_PERIODIC = (2, 3, 1)
LOCAL_PROJ_DEGREE_CLAMPED = (3, 4, 3)
LOCAL_PROJ_PADS = (2, 1, 3)
LOCAL_PROJ_DOFS_SHAPE = (5, 4, 6)  # points or intervals of the degrees-of-freedom kernels


def local_proj_arguments(space_key, IoH, periodic, offset):
    """Arguments of a local projector with random weights, on the active backend, and the host data the builders need.

    The first `offset` rows of each direction belong to another process, and so does the last row of direction 2 if
    `offset` is not zero. As in the clamped local projectors, weights without a quasi-interpolation point are zero
    (the kernels must not look up their points).

    Returns ``args_solve``, the degrees, the number of quasi-points and the number of local rows per direction.
    """
    from struphy.feec.local_projectors_kernels import compute_shifts, get_local_problem_size, select_quasi_points
    from struphy.kernel_arguments.local_projectors_args_kernels import LocalProjectorsArguments

    rng = np.random.default_rng(50 + space_key)
    degree = np.array(
        [
            per if is_per else cl
            for per, cl, is_per in zip(LOCAL_PROJ_DEGREE_PERIODIC, LOCAL_PROJ_DEGREE_CLAMPED, periodic)
        ],
        dtype=np.int64,
    )
    n_basis = np.array(LOCAL_PROJ_NBASIS, dtype=np.int64)
    IoH, periodic = np.array(IoH, dtype=bool), np.array(periodic, dtype=bool)
    shift = np.zeros(3, dtype=np.int64)
    compute_shifts(IoH, degree, n_basis, shift)
    n_weights = [int(n) for n in get_local_problem_size(periodic, degree, IoH)]

    n_points, n_rows, wij, wts, translation, inv_translation = [], [], [], [], [], []
    for d in range(3):
        p, n = int(degree[d]), int(n_basis[d])
        if periodic[d]:
            points = 2 * n if p == 1 else 2 * (n + p - 1) - 1
        else:
            points = int(select_quasi_points(n - 1, p, n, False)[1])
        points -= int(IoH[d])  # intervals between the points
        rows = n - int(IoH[d] and not periodic[d])
        # weights away from zero, except for some of them
        weights = rng.uniform(0.5, 1.5, (rows, n_weights[d])) * rng.choice([-1.0, 1.0], (rows, n_weights[d]))
        weights[rng.random(weights.shape) < 0.1] = 0.0
        if not periodic[d]:
            for i in range(rows):
                start = int(select_quasi_points(i, p, n, False)[0])
                weights[i, max(points - start, 0) :] = 0.0
        n_points.append(points)
        n_rows.append(rows)
        wij.append(weights)
        wts.append(rng.random((points, p)))
        translation.append(rng.permutation(points).astype(np.int64))
        inv_translation.append(np.argsort(translation[-1]).astype(np.int64))

    starts = np.array([offset] * 3, dtype=np.int64)
    ends = np.array(n_rows, dtype=np.int64) - 1
    ends[1] -= min(offset, 1)
    args_class = CudaLocalProjectorsArguments if xp.get_backend() == "cupy" else LocalProjectorsArguments
    args_solve = args_class(
        space_key,
        *(xp.asarray(a) for a in (IoH, shift, np.array(n_points, dtype=np.int64), *translation, starts, ends)),
        *(xp.asarray(a) for a in (np.array(LOCAL_PROJ_PADS, dtype=np.int64), n_basis, periodic, degree)),
        *(xp.asarray(a) for a in (*wij, *wts, *inv_translation)),
    )
    return args_solve, tuple(int(p) for p in degree), tuple(n_points), tuple(int(n) for n in ends + 1 - starts)


# (space_key, interpolation or histopolation, periodic or clamped, first local row): every space
LOCAL_PROJ_SOLVE_CASES = (
    (0, (False, False, False), (True, True, True), 0),
    (0, (False, False, False), (False, False, False), 1),
    (1, (True, False, False), (False, True, False), 0),
    (1, (False, False, True), (True, False, True), 2),
    (2, (False, True, True), (True, False, True), 0),
    (3, (True, True, True), (False, False, False), 0),
    (3, (True, True, True), (True, True, True), 1),
    (4, (False, False, False), (True, False, False), 0),
)


def solve_local_main_loop_args(case):
    args_solve, _, n_points, n_local = local_proj_arguments(*case)
    rng = np.random.default_rng(51)
    out = rng.normal(size=tuple(n + 2 * pad for n, pad in zip(n_local, LOCAL_PROJ_PADS)))
    return args_solve, xp.asarray(rng.normal(size=n_points)), xp.asarray(out)


def local_proj_row_regions(n_local):
    """``rows0, rows1, rows2, rowe0, rowe1, rowe2``: two regions of local rows in directions 1 and 3, one in
    direction 2; local row 2 is in none of them in directions 1 and 3, local row 0 in direction 2."""
    rows = ([0, 3], [1], [0, 3])
    rowe = ([1, n_local[0] - 1], [n_local[1] - 1], [1, n_local[2] - 1])
    return tuple(xp.asarray(np.array(region, dtype=np.int64)) for region in (*rows, *rowe))


def solve_local_main_loop_weighted_args(case):
    args_solve, _, n_points, n_local = local_proj_arguments(*case)
    rng = np.random.default_rng(52)
    return (
        args_solve,
        xp.asarray(rng.normal(size=n_points)),
        *local_proj_row_regions(n_local),
        xp.asarray(rng.normal(size=n_local)),  # rows outside of the regions keep their value
        *(xp.asarray(rng.random(n)) for n in n_points),
    )


# (component c, periodic or clamped): the degrees differ between the directions
LOCAL_PROJ_DOFS_CASES = tuple((c, periodic) for c in range(3) for periodic in ((True,) * 3, (False,) * 3))


def local_proj_dofs_arguments(space_key, quadrature, periodic):
    """``args_solve``, random function values at the points and the zeroed degrees of freedom; `quadrature` flags the
    directions with histopolation, which have ``degree`` quadrature points per interval."""
    args_solve, degree, _, _ = local_proj_arguments(space_key, quadrature, periodic, 0)
    shape = tuple(n * p if quad else n for n, p, quad in zip(LOCAL_PROJ_DOFS_SHAPE, degree, quadrature))
    values = xp.asarray(np.random.default_rng(53).normal(size=shape))
    return args_solve, values, xp.zeros(LOCAL_PROJ_DOFS_SHAPE), degree


def local_proj_basis(shape, quadrature, degree):
    """Values of a basis function at the points (three arrays) and the flags of the intervals on which it is not zero.

    In each direction the function vanishes at interpolation point 1 (exactly) and 2 (below the threshold 1e-16), or on
    histopolation interval 1 (flag 0; the values are kept, so that a kernel ignoring the flag would be noticed).
    """
    rng = np.random.default_rng(54)
    basis, are_zero = [], []
    for d in range(3):
        values = rng.uniform(0.1, 1.0, shape[d])
        if not quadrature[d]:
            values[1:3] = 0.0, 1e-17
        flags = np.ones(LOCAL_PROJ_DOFS_SHAPE[d], dtype=np.int64)
        flags[1] = 0
        basis.append(xp.asarray(values))
        are_zero.append(xp.asarray(flags))
    return basis, are_zero


def local_proj_1_form_directions(c):
    return tuple(d == c for d in range(3))


def local_proj_2_form_directions(c):
    return tuple(d != c for d in range(3))


def get_dofs_local_1_form_ec_component_args(case):
    c, periodic = case
    args_solve, f3, f_eval_aux, _ = local_proj_dofs_arguments(1, local_proj_1_form_directions(c), periodic)
    return args_solve, f3, f_eval_aux, c


def get_dofs_local_1_form_ec_component_weighted_args(case):
    c, periodic = case
    quadrature = local_proj_1_form_directions(c)
    args_solve, fc, f_eval_aux, degree = local_proj_dofs_arguments(1, quadrature, periodic)
    basis, are_zero = local_proj_basis(fc.shape, quadrature, degree)
    return args_solve, fc, *basis, are_zero[c], f_eval_aux, c


def get_dofs_local_2_form_ec_component_args(case):
    c, periodic = case
    args_solve, fc, f_eval_aux, _ = local_proj_dofs_arguments(2, local_proj_2_form_directions(c), periodic)
    return args_solve, fc, f_eval_aux, c


def get_dofs_local_2_form_ec_component_weighted_args(case):
    c, periodic = case
    quadrature = local_proj_2_form_directions(c)
    args_solve, fc, f_eval_aux, degree = local_proj_dofs_arguments(2, quadrature, periodic)
    basis, are_zero = local_proj_basis(fc.shape, quadrature, degree)
    return args_solve, fc, *basis, *(are_zero[d] for d in range(3) if d != c), f_eval_aux, c


def get_dofs_local_3_form_args(periodic):
    return local_proj_dofs_arguments(3, (True,) * 3, periodic)[:3]


def get_dofs_local_3_form_weighted_args(periodic):
    args_solve, faux, f_eval, degree = local_proj_dofs_arguments(3, (True,) * 3, periodic)
    basis, are_zero = local_proj_basis(faux.shape, (True,) * 3, degree)
    return args_solve, faux, *basis, *are_zero, f_eval


# (periodic or clamped, column, first local row): columns that reach their rows directly and around the periodic
# boundary, from both sides
LOCAL_PROJ_ASSEMBLY_CASES = (
    ((True, True, True), (0, 8, 3), 0),
    ((True, False, True), (6, 4, 0), 0),
    ((False, False, False), (3, 4, 4), 0),
    ((False, True, False), (4, 0, 5), 1),
)


def assemble_basis_projection_operator_local_args(case):
    periodic, col, offset = case
    rng = np.random.default_rng(55)
    n_basis, p = np.array(LOCAL_PROJ_NBASIS, dtype=np.int64), np.array(LOCAL_PROJ_DEGREE_PERIODIC, dtype=np.int64)
    pds = np.array(LOCAL_PROJ_PADS, dtype=np.int64)
    starts, ends = np.full(3, offset, dtype=np.int64), n_basis - 1
    n_local = tuple(int(n) for n in ends + 1 - starts)
    mat = rng.normal(size=tuple(int(n) for n in (*(n_local + 2 * pds), *(2 * p + 1))))
    return (
        *(xp.asarray(a) for a in (starts, ends, pds, np.array(periodic, dtype=bool), p, np.array(col, dtype=np.int64))),
        xp.asarray(n_basis),
        xp.asarray(mat),
        xp.asarray(rng.normal(size=n_local)),
        *local_proj_row_regions(n_local),
    )


def fill_matrix_column_args(case):
    """The rows from `offset` on belong to this process; the matrix has one row per global coefficient."""
    offset, col = case
    rng = np.random.default_rng(56)
    n_basis, pds = np.array((4, 5, 3), dtype=np.int64), np.array(LOCAL_PROJ_PADS, dtype=np.int64)
    starts, ends = np.array((offset, 0, offset), dtype=np.int64), n_basis - 1
    coeff = rng.normal(size=tuple(int(n) for n in ends + 1 - starts + 2 * pds))
    return (
        *(xp.asarray(a) for a in (starts, ends, pds)),
        col,
        xp.asarray(n_basis),
        xp.asarray(rng.normal(size=(60, 6))),
        xp.asarray(coeff),
    )


def are_quadrature_points_zero_args(p):
    """Eight intervals: the spline is zero on two of them, and at all points but the last on another one."""
    basis = np.random.default_rng(57).uniform(0.1, 1.0, (8, p))
    basis[[0, 5]] = 0.0
    basis[3, :-1] = 0.0
    return xp.ones(8, dtype=np.int64), p, xp.asarray(basis.ravel())


# (column, first row, degree, periodic, IoH, BoD) for 10 B-splines: every sparsity pattern, with a column at each end
# and one in the middle; periodic splines of degree 1 are a special case, degree 4 has clamped rows of every kind
GET_ROWS_CASES = tuple(
    (col, starts, p, periodic, IoH, BoD)
    for periodic in (True, False)
    for IoH in (False, True)
    for BoD in (False, True)
    for p in ((1, 3) if periodic else (3, 4))
    for col, starts in ((0, 0), (4, 2), (8 if BoD and not periodic else 9, 0))
)


def get_rows_args(case):
    col, starts, p, periodic, IoH, BoD = case
    n_b_splines = 10
    n_d_splines = n_b_splines if periodic else n_b_splines - 1
    ends = (n_d_splines if IoH else n_b_splines) - 1
    n_basis = n_d_splines if BoD else n_b_splines
    return col, starts, ends, p, n_basis, periodic, IoH, BoD, xp.zeros(ends + 1 - starts, dtype=np.int64)


# ---------------------------------------------------------------- SPH and box sorting kernels

# number of boxes per direction, and the domain of the process: [0, 1] x [0, 1] x [0, 1/2]
SPH_BOXES = (3, 3, 2)
SPH_DOMAIN_ARRAY = (0.0, 1.0, 8.0, 0.0, 1.0, 8.0, 0.0, 0.5, 4.0)
# box widths in logical space
SPH_BOX_WIDTHS = (1 / 3, 1 / 3, 1 / 4)
# rows of the marker buffer: twelve free rows from first_free_idx (18) on for the viscosity kernels, the physical
# position, then the box number (row -2) and the marker id (row -1)
SPH_X_IDX = 30
SPH_N_COLS = 35
# x = SPH_MAPPING @ eta: the kernels read the physical positions from the markers, whatever the mapping
SPH_MAPPING = np.array([[1.5, 0.2, 0.0], [-0.1, 1.2, 0.3], [0.0, 0.1, 2.0]])
SPH_PERIODIC = ((True, True, True), (False, True, False))


def sph_box_threads(name):
    """The launch size of the box kernel `name`, as its folder declares it (``_n_threads``)."""
    import importlib

    return lambda args: importlib.import_module(f"struphy.pic.kernels.{name}")._n_threads(args)


def sph_markers():
    """Markers in SPH_BOXES with their box array, on the active backend.

    Marker 0 is a hole that is still listed in a box, marker 1 is not valid. The last 40 markers are ghost particles
    (id -2, not valid): the periodic images of markers at large eta1, listed in the ghost boxes at eta1 < 0 but with
    eta1 not shifted, so only a periodic distance finds them near.

    Returns
    -------
    args_markers, args_domain, boxes, neighbours, holes
    """
    rng = np.random.default_rng(90)
    n1, n2, n3 = (n + 2 for n in SPH_BOXES)
    markers = rng.random((SPH_N_COLS, N_MARKERS))
    markers[0] = 0.1 + 0.9 * markers[0]  # away from the poles
    markers[2] *= 0.5
    markers[3:6] = rng.uniform(-2, 2, (3, N_MARKERS))
    markers[18:30] = rng.uniform(0.5, 2.0, (12, N_MARKERS))  # density and coefficients
    ghosts = np.arange(N_MARKERS) >= N_MARKERS - 40
    markers[0, ghosts] = rng.uniform(0.7, 0.99, 40)
    markers[-1, ghosts] = -2.0
    markers[SPH_X_IDX : SPH_X_IDX + 3] = SPH_MAPPING @ markers[:3]

    index = [np.floor(markers[d] / SPH_BOX_WIDTHS[d]).astype(np.int64) + 1 for d in range(3)]
    index[0][ghosts] = 0
    box = index[0] + n1 * (index[1] + n2 * index[2])
    markers[:, 0] = -1.0  # a hole, listed in the box of its former position
    markers[-2] = box

    boxes = np.full((n1 * n2 * n3 + 1, N_MARKERS + 1), -1, dtype=np.int64)
    for b in range(boxes.shape[0]):
        rows = np.flatnonzero(box == b)
        boxes[b, : rows.size] = rows
    neighbours = np.array(
        [
            [
                (i + ii) % n1 + n1 * ((j + jj) % n2 + n2 * ((k + kk) % n3))
                for kk in (-1, 0, 1)
                for jj in (-1, 0, 1)
                for ii in (-1, 0, 1)
            ]
            for k in range(n3)
            for j in range(n2)
            for i in range(n1)
        ],
        dtype=np.int64,
    )
    holes = np.zeros(N_MARKERS, dtype=bool)
    holes[0] = True
    valid = ~(holes | ghosts)
    valid[1] = False
    args_class = CudaMarkerArguments if xp.get_backend() == "cupy" else MarkerArguments
    args_markers = args_class(
        xp.asarray(markers),
        xp.asarray(valid),
        N_MARKERS,
        *MARKER_INDICES,
        xp.zeros(3, dtype=np.int64),
        False,
    )
    return (
        args_markers,
        geometry_domain(0).args_domain,
        xp.asarray(boxes),
        xp.asarray(neighbours),
        xp.asarray(holes),
    )


# (smoothing kernel, number of resolved directions, periodic directions)
SPH_PUSH_CASES = tuple(
    (kernel, dim, SPH_PERIODIC[n % 2])
    for n, (kernel, dim) in enumerate((kernel, dim) for kernel in (1, 2, 3) for dim in (1, 2, 3))
)


def sph_kernel_args(kernel, dim, periodic):
    """The arguments ``periodic1, periodic2, periodic3, period, proj, x_idx`` and ``kernel, dim, h, scale`` of the SPH
    kernels: a 1D or 2D kernel projects onto directions that are not aligned with the axes."""
    period = SPH_MAPPING.T * np.array(periodic, dtype=float)[:, None]
    basis = np.linalg.qr(np.array([[1.0, 0.3, 0.0], [0.2, 1.0, 0.4], [0.1, -0.2, 1.0]]))[0][:, :dim]
    # copies: contiguous arrays
    arrays = (xp.asarray(np.array(a, order="C")) for a in (period, basis @ basis.T))
    return (*periodic, *arrays, SPH_X_IDX), (kernel, dim, 0.45, 1.0 if dim == 3 else 1.7)


def sph_push_args(*last):
    """Arguments of the SPH velocity pushers, with the kernel-specific ones `last` (a sequence is a float array)."""

    def build(case):
        args_markers, args_domain, *box_args = sph_markers()
        distance_args, kernel_args = sph_kernel_args(*case)
        extra = (xp.asarray(np.array(a, dtype=float)) if isinstance(a, tuple) else a for a in last)
        return (0.05, 0, args_markers, args_domain, *box_args, *distance_args, *kernel_args, *extra)

    return build


def sph_coeffs_args(output_indices, *last):
    """Arguments of the SPH evaluations at the markers. In every other case (by the periodic directions) the second
    result is not stored (index -1)."""

    def build(case):
        args_markers, args_domain, *box_args = sph_markers()
        distance_args, kernel_args = sph_kernel_args(*case)
        indices = np.array(output_indices, dtype=np.int64)
        if not all(case[2]):
            indices[1] = -1
        return (
            xp.zeros(3),
            xp.asarray(indices),
            args_markers,
            args_domain,
            *box_args,
            *distance_args,
            *kernel_args,
            *last,
        )

    return build


def sph_isotherm_kappa_args(column):
    args_markers, args_domain, *_ = sph_markers()
    return (xp.zeros(3), xp.asarray([column], dtype=np.int64), args_markers, args_domain)


def sph_physical_positions_args(domain):
    """All markers of :func:`sph_markers`, the last 40 (ghost particles) mirrored at the walls of the unit cube."""
    args_markers, _, _, _, holes = sph_markers()
    etas = np.random.default_rng(92).random((3, 40))
    outside = np.random.default_rng(93).integers(-1, 2, (3, 40))  # below 0, inside, above 1
    args_markers.markers[:3, -40:] = xp.asarray(np.where(outside < 0, -etas, np.where(outside > 0, 2 - etas, etas)))
    return (args_markers, geometry_domain(domain).args_domain, holes, SPH_X_IDX)


# (arguments as in SPH_PUSH_CASES, marker row of the coefficient, value (0) or derivative (1, 2, 3))
SPH_EVALUATION_CASES = tuple(
    (case, 6 if n % 3 else 18, component) for n, case in enumerate(SPH_PUSH_CASES) for component in range(4)
)


def sph_evaluation_args(box_based):
    """Evaluation points inside the domain of the process, on its boundaries and outside of it (in the ghost boxes and
    beyond). `out` is not zero before the call."""

    def build(case):
        kernel_case, index, component = case
        args_markers, _, boxes, neighbours, holes = sph_markers()
        distance_args, kernel_args = sph_kernel_args(*kernel_case)
        etas = np.random.default_rng(91).uniform(-0.2, 1.2, (3, 60))
        etas[2] *= 0.5
        etas[:, 0] = 0.0
        etas[:, 1] = (1.0, 1.0, 0.5)
        etas[:, 2] = (1.0, 1.0, 0.3)
        etas[0, 3] = 1.6
        etas[2, 4] = -0.9
        # copies: contiguous arrays
        points = [xp.asarray(np.array(a, order="C")) for a in (*etas, *(SPH_MAPPING @ etas))]
        box_args = (*SPH_BOXES, xp.asarray(np.array(SPH_DOMAIN_ARRAY)), boxes, neighbours) if box_based else ()
        out = xp.full(60, 7.0)
        return (args_markers, *points, *box_args, holes, *distance_args, index, *kernel_args, component, out)

    return build


# box sorting: every step of the kernels
SORTING_N_COLS, SORTING_N_MARKERS = 8, 150
SORTING_N_BOXES = 101  # (3 + 2) (3 + 2) (2 + 2) boxes and the one for particles outside of them


def sorting_arrays():
    """Markers with 15 holes, some of them outside of the boxes or on a boundary, and box arrays with old content.

    Returns
    -------
    markers, holes, boxes, next_index, max_in_box : NumPy arrays; the box row (-2) holds boxes of a few markers each.
    """
    rng = np.random.default_rng(92)
    markers = rng.random((SORTING_N_COLS, SORTING_N_MARKERS))
    markers[0, 20:30] = rng.uniform(1.0, 1.5, 10)  # in a ghost box or outside
    markers[1, 30:35] = rng.uniform(-0.6, 0.0, 5)
    # on the boundaries of the domain, and on the outer boundary of the ghost boxes
    markers[:3, 40] = 0.0
    markers[:3, 41] = (1.0, 1.0, 0.5)
    markers[2, 42] = 0.75
    markers[-2] = 5 * rng.integers(0, 21, SORTING_N_MARKERS)  # box 100: outside
    hole_columns = rng.choice(np.arange(50, SORTING_N_MARKERS), 14, replace=False)
    markers[:, [0, *hole_columns]] = -1.0
    holes = markers[0] == -1.0
    markers[-2, holes] = SORTING_N_BOXES - 1
    boxes = np.full((SORTING_N_BOXES, 100), 7, dtype=np.int64)
    next_index = np.full(SORTING_N_BOXES, 5, dtype=np.int64)
    max_in_box = np.array([9], dtype=np.int64)
    return markers, holes, boxes, next_index, max_in_box


def sorting_scratch():
    """cumul_next_index, sources, sorted_row with old content."""
    return (
        np.full(SORTING_N_BOXES + 1, 3, dtype=np.int64),
        np.full(SORTING_N_MARKERS, 4, dtype=np.int64),
        np.full(SORTING_N_MARKERS, 0.5),
    )


def sorting_step(name, args, step):
    """Run the steps before `step` of the box kernel `name` on the active backend and return the arguments of `step`."""
    import importlib

    kernel = getattr(importlib.import_module(f"struphy.pic.kernels.{name}"), name)
    args = tuple(xp.asarray(a) if isinstance(a, np.ndarray) else a for a in args)
    for previous in range(step):
        kernel(*args, previous)
    return (*args, step)


def box_particles_args(step):
    markers, holes, boxes, next_index, max_in_box = sorting_arrays()
    domain_array = np.array(SPH_DOMAIN_ARRAY)
    return sorting_step(
        "box_particles",
        (markers, holes, *SPH_BOXES, domain_array, boxes, next_index, max_in_box, -2),
        step,
    )


def fill_boxes_args(step):
    return sorting_step("fill_boxes", (*sorting_arrays(), -2), step)


def sort_and_fill_boxes_args(step):
    """The state after fill_boxes: next_index holds the number of particles per box."""
    markers, holes, boxes, _, _ = sorting_arrays()
    next_index = np.bincount(markers[-2, ~holes].astype(np.int64), minlength=SORTING_N_BOXES).astype(np.int64)
    return sorting_step("sort_and_fill_boxes", (markers, holes, boxes, next_index, *sorting_scratch(), -2), step)


def box_and_sort_particles_args(step):
    markers, holes, boxes, next_index, max_in_box = sorting_arrays()
    domain_array = np.array(SPH_DOMAIN_ARRAY)
    return sorting_step(
        "box_and_sort_particles",
        (markers, holes, *SPH_BOXES, domain_array, boxes, next_index, *sorting_scratch(), max_in_box, -2),
        step,
    )


def initialize_neighbours_args(n_boxes):
    nx, ny, nz = n_boxes
    return (xp.full(((nx + 2) * (ny + 2) * (nz + 2), 27), -7, dtype=np.int64), nx, ny, nz)


PARITY_CASES = {
    # atomic additions: the summation order over elements differs from pyccel
    "kernel_3d_mat": ParityCases((0, 1), kernel_3d_mat_args, rtol=1e-12, atol=1e-13, n_threads=kernel_3d_mat_threads),
    "push_eta_stage": ParityCases(
        [
            (bc, method, stage)
            for bc in BOUNDARY_CONDITIONS
            for method in ("forward_euler", "rk4")
            for stage in range(ButcherTableau(method).n_stages)
        ],
        push_eta_stage_args,
        n_threads=markers_of(2),
        **PUSHER_TOLERANCES,
    ),
    "push_v_with_efield": ParityCases(
        BOUNDARY_CONDITIONS,
        lambda bc: (0.2, 0, *marker_arguments(bc), derham_arguments(), *spline_coefficients(), 0.7),
        n_threads=markers_of(2),
        **PUSHER_TOLERANCES,
    ),
    "push_vxb_analytic": ParityCases(
        BOUNDARY_CONDITIONS,
        lambda bc: (0.2, 0, *marker_arguments(bc), derham_arguments(), *spline_coefficients()),
        n_threads=markers_of(2),
        **PUSHER_TOLERANCES,
    ),
    "push_vxb_implicit": ParityCases(
        BOUNDARY_CONDITIONS,
        lambda bc: (0.2, 0, *marker_arguments(bc), derham_arguments(), *spline_coefficients()),
        n_threads=markers_of(2),
        **PUSHER_TOLERANCES,
    ),
    "push_weights_with_efield_lin_va": ParityCases(
        BOUNDARY_CONDITIONS, push_weights_with_efield_lin_va_args, n_threads=markers_of(2), **PUSHER_TOLERANCES
    ),
    "reflect": ParityCases((0, 1, 2), reflect_args, n_threads=size_of(2)),
    # one thread per marker
    "bstar_parallel_3form": ParityCases(
        BSTAR_PARALLEL_3FORM_CASES,
        bstar_parallel_3form_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    # guiding-centre (5D) pushers and evaluation, one thread per marker
    "driftkinetic_hamiltonian": ParityCases(
        DRIFTKINETIC_HAMILTONIAN_CASES, driftkinetic_hamiltonian_args, n_threads=markers_of(2), **PUSHER_TOLERANCES
    ),
    "push_gc_bxEstar_discrete_gradient_2nd_order": ParityCases(
        PUSH_GC_BXESTAR_DG_2ND_CASES,
        push_gc_bxEstar_discrete_gradient_2nd_order_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_gc_Bstar_explicit_multistage": ParityCases(
        GC_STAGE_CASES, push_gc_Bstar_explicit_multistage_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "push_gc_cc_J1_Hdiv": ParityCases(
        GC_DOMAINS, push_gc_cc_J1_Hdiv_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "push_gc_cc_J2_stage_Hdiv": ParityCases(
        GC_STAGE_CASES, push_gc_cc_J2_stage_Hdiv_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    # guiding-centre (5D) accumulation: atomics add in another order than the serial loop
    "gc_mag_density_0form": ParityCases(
        (1.0, 0.37), gc_mag_density_0form_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-13
    ),
    # writes marker columns only (no atomics)
    "cc_lin_mhd_5d_D_mf": ParityCases(
        CC_LIN_MHD_5D_D_MF_CASES, cc_lin_mhd_5d_D_mf_args, n_threads=markers_of(0), **GEOMETRY_TOLERANCES
    ),
    "cc_lin_mhd_5d_curlb_mf": ParityCases(
        CC_LIN_MHD_5D_CURLB_MF_CASES, cc_lin_mhd_5d_curlb_mf_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    "cc_lin_mhd_5d_gradB": ParityCases(
        CC_LIN_MHD_5D_GRADB_CASES, cc_lin_mhd_5d_gradB_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    "marker_operator_asym_dot": ParityCases(
        MARKER_OPERATOR_CASES, marker_operator_dot_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-12
    ),
    "marker_operator_rank1_dot": ParityCases(
        MARKER_OPERATOR_CASES, marker_operator_dot_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-12
    ),
    # one thread per marker (column of the markers)
    "eval_magnetic_energy_PBb": ParityCases(
        (0, 5, 12), eval_magnetic_energy_PBb_args, n_threads=columns_of(0), **PUSHER_TOLERANCES
    ),
    # one thread per marker
    "eval_gradB_ediff": ParityCases((0, 5, 12), eval_gradB_ediff_args, n_threads=markers_of(0), **GEOMETRY_TOLERANCES),
    # hybrid MHD-kinetic 6D (LinearMHDVlasovCC and LinearMHDVlasovPC), one thread per marker
    **{
        f"push_bxu_{space}": ParityCases(BXU_CASES, push_bxu_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES)
        for space in U_SPACES
    },
    "push_pc_GXu": ParityCases(GC_DOMAINS, push_pc_GXu_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES),
    "push_pc_GXu_full": ParityCases(GC_DOMAINS, push_pc_GXu_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES),
    **{
        f"push_pc_eta_stage_{space}": ParityCases(
            PC_ETA_STAGE_CASES, push_pc_eta_stage_args(space), n_threads=markers_of(2), **GEOMETRY_TOLERANCES
        )
        for space in U_SPACES
    },
    # atomics add in another order than the serial loop (entries reach 1e3 on the spline mapping)
    "cc_lin_mhd_6d_1": ParityCases(CC_6D_CASES, cc_lin_mhd_6d_1_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10),
    "cc_lin_mhd_6d_2": ParityCases(CC_6D_CASES, cc_lin_mhd_6d_2_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10),
    "pc_lin_mhd_6d": ParityCases(PC_DOMAINS, pc_lin_mhd_6d_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10),
    "pc_lin_mhd_6d_full": ParityCases(PC_DOMAINS, pc_lin_mhd_6d_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10),
    # matrix-free: the fillings go to marker columns (no atomics), the vectors are accumulated atomically
    "cc_lin_mhd_6d_1_mf": ParityCases(
        CC_6D_CASES, cc_lin_mhd_6d_1_mf_args, n_threads=markers_of(0), **GEOMETRY_TOLERANCES
    ),
    "cc_lin_mhd_6d_2_mf": ParityCases(
        CC_6D_CASES, cc_lin_mhd_6d_2_mf_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    "pc_lin_mhd_6d_mf": ParityCases(
        PC_MF_CASES, pc_lin_mhd_6d_mf_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    "marker_operator_symm_dot": ParityCases(
        MARKER_OPERATOR_SYMM_CASES, marker_operator_dot_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-12
    ),
    "marker_operator_pressure_dot": ParityCases(
        (2, 3), marker_operator_pressure_dot_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-12
    ),
    # atomics add in another order than the serial loop
    "charge_density_0form": ParityCases(
        ((0, 0, 0), (2, 0, 1)), charge_density_0form_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-13
    ),
    # Cuboid, Colella and HollowTorus (non-diagonal DF) and a 3d spline mapping, by index into geometry_domain();
    # atomics add in another order than the serial loop, and the entries reach 1e4 (atol for cancelling sums)
    "linear_vlasov_ampere": ParityCases(
        (0, 2, 5, 12), linear_vlasov_ampere_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-10
    ),
    # Cuboid, then Colella, HollowTorus, ShafranovDshapedCylinder (non-diagonal DF) and a 3d spline mapping, by index into
    # geometry_domain(); atomics add in another order than the serial loop, and G^{-1} of the spline mapping makes
    # entries of 6e5 (atol for cancelling sums)
    "vlasov_maxwell": ParityCases(
        (0, 2, 5, 9, 12), vlasov_maxwell_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-8
    ),
    "eval_spline_mpi_markers": ParityCases(SPLINE_KINDS, eval_spline_mpi_markers_args, n_threads=columns_of(0)),
    "eval_spline_mpi_matrix": ParityCases(SPLINE_KINDS, eval_spline_mpi_grid_args(sparse=False), n_threads=size_of(-1)),
    "eval_spline_mpi_sparse_meshgrid": ParityCases(
        SPLINE_KINDS, eval_spline_mpi_grid_args(sparse=True), n_threads=size_of(-1)
    ),
    "eval_spline_mpi_tensor_product_fixed": ParityCases(
        SPLINE_KINDS, eval_spline_mpi_tensor_product_fixed_args, n_threads=size_of(-1)
    ),
    "kernel_evaluate_pic": ParityCases(
        KERNEL_EVALUATE_PIC_CASES, kernel_evaluate_pic_args, n_threads=columns_of(0), **GEOMETRY_TOLERANCES
    ),
    # one thread per grid point: the first three axes of mat_f, shape (n1, n2, n3, 3, 3)
    "kernel_evaluate": ParityCases(
        KERNEL_EVALUATE_CASES, kernel_evaluate_args, n_threads=size_of(5, per_thread=9), **GEOMETRY_TOLERANCES
    ),
    # one thread per marker (column of the markers); the first array, a, has fewer rows when it has no holes
    "kernel_pullpush_pic": ParityCases(
        KERNEL_PULLPUSH_PIC_CASES, kernel_pullpush_pic_args, n_threads=columns_of(1), **GEOMETRY_TOLERANCES
    ),
    # one thread per grid point: the first three axes of out, shape (n1, n2, n3, 3)
    "kernel_pullpush": ParityCases(
        KERNEL_PULLPUSH_CASES, kernel_pullpush_args, n_threads=size_of(-1, per_thread=3), **GEOMETRY_TOLERANCES
    ),
    # diagnostics
    # marker diagnostics, one thread per marker (column of the markers); res is accumulated atomically
    "canonical_kinetic_particles": ParityCases(
        GC_DOMAINS, canonical_kinetic_particles_args, n_threads=columns_of(1), rtol=1e-10, atol=1e-10
    ),
    "eval_canonical_toroidal_moment_5d": ParityCases(
        (0, 1, 2), eval_canonical_toroidal_moment_5d_args, n_threads=columns_of(0), rtol=1e-12, atol=1e-12
    ),
    "eval_canonical_toroidal_moment_6d": ParityCases(
        (0, 1, 2), eval_canonical_toroidal_moment_6d_args, n_threads=columns_of(0), rtol=1e-12, atol=1e-12
    ),
    # the case is first_diagnostics_idx
    "eval_energy_5d": ParityCases((7, 19), eval_energy_5d_args, n_threads=columns_of(0), rtol=1e-12, atol=1e-13),
    "eval_magnetic_background_energy": ParityCases(
        (7, 19), eval_magnetic_background_energy_args, n_threads=columns_of(0), rtol=1e-12, atol=1e-13
    ),
    "eval_magnetic_moment_5d": ParityCases(
        (7, 19), eval_magnetic_moment_5d_args, n_threads=columns_of(0), rtol=1e-12, atol=1e-13
    ),
    "eval_guiding_center_from_6d": ParityCases(
        GC_DOMAINS, eval_guiding_center_from_6d_args, n_threads=columns_of(0), **GEOMETRY_TOLERANCES
    ),
    # one thread per quadrature point
    "thermal_energy": ParityCases(
        GC_DOMAINS, thermal_energy_args, n_threads=thermal_energy_threads, rtol=1e-10, atol=1e-10
    ),
    # field_pushers
    # pushers with 1-form fields, a magnetic moment or diffusion, one thread per marker
    **{
        f"push_bxu_{space}_1form": ParityCases(BXU_CASES, push_bxu_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES)
        for space in U_SPACES
    },
    "push_bxu_Hdiv_pauli": ParityCases(
        GC_DOMAINS, push_bxu_Hdiv_pauli_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    **{
        f"push_vxb_{algo}_1form": ParityCases(
            GC_DOMAINS, push_vxb_1form_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
        )
        for algo in ("analytic", "implicit")
    },
    "push_v_with_efield_mu": ParityCases(
        GC_DOMAINS, push_v_with_efield_mu_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "push_vpar_with_efield": ParityCases(
        GC_DOMAINS, push_vpar_with_efield_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "push_deterministic_diffusion_stage": ParityCases(
        DIFFUSION_STAGE_CASES,
        push_deterministic_diffusion_stage_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_random_diffusion_stage": ParityCases(
        DIFFUSION_STAGE_CASES, push_random_diffusion_stage_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    # gc_pushers
    # guiding-centre (5D) evaluation and pushers, one thread per marker
    "bstar_1form": ParityCases(BSTAR_1FORM_CASES, bstar_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES),
    "bstar_2form": ParityCases(GC_EVAL_CASES, bstar_args, n_threads=markers_of(2), **PUSHER_TOLERANCES),
    "unit_b_1form": ParityCases(GC_EVAL_CASES, unit_b_1form_args, n_threads=markers_of(2), **PUSHER_TOLERANCES),
    "grad_driftkinetic_hamiltonian": ParityCases(
        tuple((*case, evaluate_e_field) for case in GC_EVAL_CASES for evaluate_e_field in (True, False)),
        grad_driftkinetic_hamiltonian_args,
        n_threads=markers_of(2),
        **PUSHER_TOLERANCES,
    ),
    "push_gc_bxEstar_discrete_gradient_1st_order": ParityCases(
        PUSH_GC_BXESTAR_DG_2ND_CASES,
        push_gc_discrete_gradient_1st_order_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_gc_Bstar_discrete_gradient_1st_order": ParityCases(
        PUSH_GC_BXESTAR_DG_2ND_CASES,
        push_gc_discrete_gradient_1st_order_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_gc_bxEstar_dg_1st_order_newton": ParityCases(
        PUSH_GC_BXESTAR_DG_2ND_CASES,
        push_gc_discrete_gradient_newton_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_gc_Bstar_discrete_gradient_1st_order_newton": ParityCases(
        PUSH_GC_BXESTAR_DG_2ND_CASES,
        push_gc_discrete_gradient_newton_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_gc_Bstar_discrete_gradient_2nd_order": ParityCases(
        PUSH_GC_BXESTAR_DG_2ND_CASES,
        push_gc_Bstar_discrete_gradient_2nd_order_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_gc_Bstar_discrete_gradient_2nd_order_1form": ParityCases(
        PUSH_GC_BXESTAR_DG_2ND_CASES,
        push_gc_Bstar_discrete_gradient_2nd_order_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_gc_bxEstar_explicit_multistage": ParityCases(
        GC_STAGE_CASES, push_gc_bxEstar_explicit_multistage_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "push_gc_Bstar_explicit_multistage_1form": ParityCases(
        GC_STAGE_CASES, push_gc_Bstar_explicit_multistage_1form_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    # gc_coupling
    # guiding-centre current coupling (CurrentCoupling5DCurlb, CurrentCoupling5DGradB and their 1-form versions), one
    # thread per marker
    **{
        f"push_gc_cc_J1_{space}{form}": ParityCases(
            GC_DOMAINS, push_gc_cc_J1_args(space), n_threads=markers_of(2), **GEOMETRY_TOLERANCES
        )
        for space, form in (("H1vec", ""), ("H1vec", "_1form"), ("Hcurl", ""), ("Hdiv", "_1form"))
    },
    **{
        f"push_gc_cc_J2_stage_{space}{form}": ParityCases(
            GC_STAGE_CASES,
            push_gc_cc_J2_stage_args(f"push_gc_cc_J2_stage_{space}{form}", space),
            n_threads=markers_of(2),
            **GEOMETRY_TOLERANCES,
        )
        for space, form in (("H1vec", ""), ("H1vec", "_1form"), ("Hdiv", "_1form"))
    },
    **{
        f"push_gc_cc_J2_dg_init_Hdiv{form}": ParityCases(
            GC_DOMAINS, push_gc_cc_J2_dg_init_Hdiv_args, n_threads=markers_of(1), **GEOMETRY_TOLERANCES
        )
        for form in ("", "_1form")
    },
    **{
        f"push_gc_cc_J2_dg_Hdiv{form}": ParityCases(
            GC_COUPLING_DG_CASES, push_gc_cc_J2_dg_Hdiv_args, n_threads=markers_of(1), **GEOMETRY_TOLERANCES
        )
        for form in ("", "_1form")
    },
    # accum_5d
    # hybrid 5D current coupling, one thread per marker; atomics add in another order than the serial loop
    "cc_lin_mhd_5d_D": ParityCases(
        CC_LIN_MHD_5D_D_CASES,
        cc_lin_mhd_5d_D_args(gc_coupling_fields),
        n_threads=markers_of(0),
        **GEOMETRY_TOLERANCES,
    ),
    "cc_lin_mhd_5d_D_1form": ParityCases(
        CC_LIN_MHD_5D_D_CASES,
        cc_lin_mhd_5d_D_args(gc_coupling_fields_1form),
        n_threads=markers_of(0),
        **GEOMETRY_TOLERANCES,
    ),
    "cc_lin_mhd_5d_D_mf_1form": ParityCases(
        CC_LIN_MHD_5D_D_MF_CASES, cc_lin_mhd_5d_D_mf_1form_args, n_threads=markers_of(0), **GEOMETRY_TOLERANCES
    ),
    "cc_lin_mhd_5d_M": ParityCases(GC_DOMAINS, cc_lin_mhd_5d_M_args, n_threads=markers_of(0), **GEOMETRY_TOLERANCES),
    "cc_lin_mhd_5d_curlb": ParityCases(
        CC_LIN_MHD_5D_CURLB_CASES,
        cc_lin_mhd_5d_curlb_args(gc_coupling_fields),
        n_threads=markers_of(0),
        **GEOMETRY_TOLERANCES,
    ),
    "cc_lin_mhd_5d_curlb_1form": ParityCases(
        CC_LIN_MHD_5D_CURLB_CASES,
        cc_lin_mhd_5d_curlb_args(gc_coupling_fields_1form),
        n_threads=markers_of(0),
        **GEOMETRY_TOLERANCES,
    ),
    "cc_lin_mhd_5d_curlb_mf_1form": ParityCases(
        CC_LIN_MHD_5D_CURLB_MF_CASES, cc_lin_mhd_5d_curlb_mf_1form_args, n_threads=markers_of(0), **GEOMETRY_TOLERANCES
    ),
    "cc_lin_mhd_5d_gradB_1form": ParityCases(
        CC_LIN_MHD_5D_GRADB_CASES, cc_lin_mhd_5d_gradB_1form_args, n_threads=markers_of(0), **GEOMETRY_TOLERANCES
    ),
    "cc_lin_mhd_5d_gradB_dg_init": ParityCases(
        CC_LIN_MHD_5D_GRADB_CASES,
        cc_lin_mhd_5d_gradB_dg_init_args(gc_coupling_fields),
        n_threads=markers_of(0),
        **GEOMETRY_TOLERANCES,
    ),
    "cc_lin_mhd_5d_gradB_dg_init_1form": ParityCases(
        CC_LIN_MHD_5D_GRADB_CASES,
        cc_lin_mhd_5d_gradB_dg_init_args(gc_coupling_fields_1form),
        n_threads=markers_of(0),
        **GEOMETRY_TOLERANCES,
    ),
    "cc_lin_mhd_5d_gradB_dg": ParityCases(
        CC_LIN_MHD_5D_GRADB_CASES,
        cc_lin_mhd_5d_gradB_dg_args(gc_coupling_fields),
        n_threads=markers_of(0),
        **GEOMETRY_TOLERANCES,
    ),
    "cc_lin_mhd_5d_gradB_dg_1form": ParityCases(
        CC_LIN_MHD_5D_GRADB_CASES,
        cc_lin_mhd_5d_gradB_dg_args(gc_coupling_fields_1form),
        n_threads=markers_of(0),
        **GEOMETRY_TOLERANCES,
    ),
    # accum_other
    # magnetic field as a 1-form: the arguments of the 2-form kernels
    "cc_lin_mhd_6d_1_1form": ParityCases(
        CC_6D_CASES, cc_lin_mhd_6d_1_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    "cc_lin_mhd_6d_2_1form": ParityCases(
        CC_6D_CASES, cc_lin_mhd_6d_2_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    "cc_lin_mhd_6d_1_mf_1form": ParityCases(
        CC_6D_CASES, cc_lin_mhd_6d_1_mf_args, n_threads=markers_of(0), **GEOMETRY_TOLERANCES
    ),
    "cc_lin_mhd_6d_2_mf_1form": ParityCases(
        CC_6D_CASES, cc_lin_mhd_6d_2_mf_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    # atomics add in another order than the serial loop
    "gc_density_0form": ParityCases(
        ((0, 0, 0), (2, 0, 1)), charge_density_0form_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-13
    ),
    "div_u_weak_1form": ParityCases(
        ((0, 0, 0), (2, 0, 1)), div_u_weak_1form_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-12
    ),
    # matrix-free: the fillings go to marker columns (no atomics), the vectors are accumulated atomically
    "linear_vlasov_ampere_mf": ParityCases(
        LINEAR_VLASOV_AMPERE_MF_CASES, linear_vlasov_ampere_mf_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    "vlasov_maxwell_mf": ParityCases(
        VLASOV_MAXWELL_MF_CASES, vlasov_maxwell_mf_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-8
    ),
    "dk_maxwell": ParityCases(DK_MAXWELL_CASES, dk_maxwell_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10),
    "dk_maxwell_mf": ParityCases(
        DK_MAXWELL_MF_CASES, dk_maxwell_mf_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    "gc_current_0form": ParityCases(
        ((0, 0, 0), (2, 0, 1)), charge_density_0form_args, n_threads=markers_of(0), rtol=1e-12, atol=1e-13
    ),
    # pullback and implicit parallel drift-kinetic step
    "push_gc_pullback": ParityCases(
        tuple((domain, dt) for domain in GC_DOMAINS for dt in (0.0, GC_DT)),
        push_gc_pullback_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "push_gc_em_pullback_stage": ParityCases(
        GC_STAGE_CASES, push_gc_em_pullback_stage_args, n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "push_gc_parallel_implicit": ParityCases(
        PUSH_GC_PARALLEL_IMPLICIT_CASES,
        push_gc_parallel_implicit_args,
        n_threads=markers_of(2),
        **GEOMETRY_TOLERANCES,
    ),
    "dk_parallel_implicit": ParityCases(
        DK_PARALLEL_IMPLICIT_CASES, dk_parallel_implicit_args, n_threads=markers_of(0), rtol=1e-10, atol=1e-10
    ),
    # splines
    "evaluate_vector": ParityCases(
        EVALUATE_KINDS_1D, evaluate_spline_args(1, "tensor_product"), n_threads=size_of(-2), **EVALUATE_TOLERANCES
    ),
    "evaluate_tensor_product_2d": ParityCases(
        EVALUATE_KINDS_2D, evaluate_spline_args(2, "tensor_product"), n_threads=size_of(-2), **EVALUATE_TOLERANCES
    ),
    "evaluate_matrix_2d": ParityCases(
        EVALUATE_KINDS_2D, evaluate_spline_args(2, "matrix"), n_threads=size_of(-2), **EVALUATE_TOLERANCES
    ),
    "evaluate_sparse_2d": ParityCases(
        EVALUATE_KINDS_2D, evaluate_spline_args(2, "sparse"), n_threads=size_of(-2), **EVALUATE_TOLERANCES
    ),
    "evaluate_tensor_product": ParityCases(
        EVALUATE_KINDS_3D, evaluate_spline_args(3, "tensor_product"), n_threads=size_of(-2), **EVALUATE_TOLERANCES
    ),
    "evaluate_matrix": ParityCases(
        EVALUATE_KINDS_3D, evaluate_spline_args(3, "matrix"), n_threads=size_of(-2), **EVALUATE_TOLERANCES
    ),
    "evaluate_sparse": ParityCases(
        EVALUATE_KINDS_3D, evaluate_spline_args(3, "sparse"), n_threads=size_of(-2), **EVALUATE_TOLERANCES
    ),
    "eval_spline_mpi_tensor_product": ParityCases(
        SPLINE_KINDS, eval_spline_mpi_tensor_product_args, n_threads=size_of(-1), atol=1e-13
    ),
    "eval_spline_mpi_tensor_product_fast": ParityCases(
        SPLINE_KINDS, eval_spline_mpi_tensor_product_args, n_threads=size_of(-1), atol=1e-13
    ),
    # shared_modules
    # one thread per entry of the output array
    "band_to_stencil_1d": ParityCases((1, 2, 3), band_to_stencil_1d_args, n_threads=size_of(1)),
    "band_to_stencil_2d": ParityCases(((1, 2), (2, 3)), band_to_stencil_2d_args, n_threads=size_of(1)),
    "band_to_stencil_3d": ParityCases(((1, 2, 1), (1, 1, 2)), band_to_stencil_3d_args, n_threads=size_of(1)),
    "matvec_1d_kernel": ParityCases((0, 1), matvec_1d_kernel_args, n_threads=size_of(2), atol=1e-14),
    "matvec_3d_kernel": ParityCases(STENCIL_ADD_CASES, matvec_3d_kernel_args, n_threads=size_of(2), atol=1e-13),
    "transpose_1d_kernel": ParityCases((0, 1), transpose_1d_kernel_args, n_threads=size_of(1)),
    "transpose_3d_kernel": ParityCases(STENCIL_ADD_CASES, transpose_3d_kernel_args, n_threads=size_of(1)),
    "apply_three_point_filter_3d": ParityCases(
        THREE_POINT_FILTER_CASES, apply_three_point_filter_3d_args, n_threads=size_of(0), atol=1e-14
    ),
    "tile_int_kernel": ParityCases(
        ((1, 1, 1), (2, 3, 1), (3, 2, 4)), tile_int_kernel_args, n_threads=size_of(4), atol=1e-14
    ),
    # one thread per quadrature point; atomics add in another order than the serial loop
    "l2_projection_V0": ParityCases(
        ((0, 0, 0), (1, 2, 1)), l2_projection_V0_args, n_threads=size_of(12), rtol=1e-12, atol=1e-12
    ),
    # one thread per line segment
    "weighted_arc_lengths_flux_surface": ParityCases(
        (1, 2, 3, 4), weighted_arc_lengths_flux_surface_args, n_threads=size_of(3)
    ),
    # one thread per marker, a column of the output; cases: number of points
    "set_particles_symmetric_3d_3v": ParityCases(
        (1, 3), set_particles_symmetric_args(64, 6), n_threads=columns_of(1), atol=1e-15
    ),
    "set_particles_symmetric_2d_3v": ParityCases(
        (1, 3), set_particles_symmetric_args(32, 5), n_threads=columns_of(1), atol=1e-15
    ),
    "eval_magnetic_energy": ParityCases(
        GC_DOMAINS, eval_magnetic_energy_args, n_threads=columns_of(0), **GEOMETRY_TOLERANCES
    ),
    # one thread per marker, a row of the saved orbits
    "calculate_guiding_center_from_6d": ParityCases((7, 8), calculate_guiding_center_from_6d_args, atol=1e-13),
    # feec
    # FEEC assembly: atomic additions, the summation order differs from pyccel
    "kernel_1d_mat": ParityCases((0, 1), feec_mat_args(1), n_threads=feec_threads("kernel_1d_mat"), **FEEC_TOLERANCES),
    "kernel_2d_mat": ParityCases((0, 1), feec_mat_args(2), n_threads=feec_threads("kernel_2d_mat"), **FEEC_TOLERANCES),
    "kernel_1d_vec": ParityCases((0, 1), feec_vec_args(1), n_threads=feec_threads("kernel_1d_vec"), **FEEC_TOLERANCES),
    "kernel_2d_vec": ParityCases((0, 1), feec_vec_args(2), n_threads=feec_threads("kernel_2d_vec"), **FEEC_TOLERANCES),
    "kernel_3d_vec": ParityCases((0, 1), feec_vec_args(3), n_threads=feec_threads("kernel_3d_vec"), **FEEC_TOLERANCES),
    "kernel_3d_diag": ParityCases(
        (0, 1), feec_vec_args(3), n_threads=feec_threads("kernel_3d_diag"), **FEEC_TOLERANCES
    ),
    "kernel_3d_matrixfree": ParityCases(
        ((0, 0), (1, 0), (0, 1)),
        kernel_3d_matrixfree_args,
        n_threads=feec_threads("kernel_3d_matrixfree"),
        **FEEC_TOLERANCES,
    ),
    "surface_kernel_3d_mat": ParityCases(
        [(normal_dir, at_end, start) for normal_dir in range(3) for at_end in (False, True) for start in (0, 1)],
        surface_kernel_3d_mat_args,
        n_threads=feec_threads("surface_kernel_3d_mat"),
        **FEEC_TOLERANCES,
    ),
    "surface_kernel_3d_vec": ParityCases(
        ((0, 0), (4, 0), (0, 1)),
        surface_kernel_3d_vec_args,
        n_threads=feec_threads("surface_kernel_3d_vec"),
        **FEEC_TOLERANCES,
    ),
    # one thread per output entry
    "kernel_1d_eval": ParityCases(
        (0, 1), feec_eval_args(1), n_threads=feec_threads("kernel_1d_eval"), **FEEC_TOLERANCES
    ),
    "kernel_2d_eval": ParityCases(
        (0, 1), feec_eval_args(2), n_threads=feec_threads("kernel_2d_eval"), **FEEC_TOLERANCES
    ),
    "kernel_3d_eval": ParityCases(
        (0, 1), feec_eval_args(3), n_threads=feec_threads("kernel_3d_eval"), **FEEC_TOLERANCES
    ),
    "assemble_dofs_for_weighted_basisfuns_1d": ParityCases(
        [(kind,) for kind in ASSEMBLE_DOFS_KINDS],
        assemble_dofs_args,
        n_threads=feec_threads("assemble_dofs_for_weighted_basisfuns_1d"),
        **FEEC_TOLERANCES,
    ),
    "assemble_dofs_for_weighted_basisfuns_2d": ParityCases(
        [(kind, ASSEMBLE_DOFS_KINDS[n - 1]) for n, kind in enumerate(ASSEMBLE_DOFS_KINDS)],
        assemble_dofs_args,
        n_threads=feec_threads("assemble_dofs_for_weighted_basisfuns_2d"),
        **FEEC_TOLERANCES,
    ),
    "assemble_dofs_for_weighted_basisfuns_3d": ParityCases(
        (
            ("interpolation", "histopolation", "interpolation"),
            ("histopolation", "interpolation", "histopolation"),
            ("larger_output", "histopolation", "histopolation"),
        ),
        assemble_dofs_args,
        n_threads=feec_threads("assemble_dofs_for_weighted_basisfuns_3d"),
        **FEEC_TOLERANCES,
    ),
    # one thread per quadrature point, every mapping
    "hybrid_weight": ParityCases(
        range(N_GEOMETRY_DOMAINS), hybrid_weight_args, n_threads=feec_threads("hybrid_weight"), **GEOMETRY_TOLERANCES
    ),
    # local_projectors
    # local projectors: every thread sums its entry in the order of the pyccel kernel
    "solve_local_main_loop": ParityCases(
        LOCAL_PROJ_SOLVE_CASES, solve_local_main_loop_args, n_threads=size_of(2), rtol=1e-12, atol=1e-13
    ),
    "solve_local_main_loop_weighted": ParityCases(
        LOCAL_PROJ_SOLVE_CASES, solve_local_main_loop_weighted_args, n_threads=size_of(8), rtol=1e-12, atol=1e-13
    ),
    "get_dofs_local_1_form_ec_component": ParityCases(
        LOCAL_PROJ_DOFS_CASES, get_dofs_local_1_form_ec_component_args, n_threads=size_of(2), rtol=1e-12, atol=1e-13
    ),
    "get_dofs_local_1_form_ec_component_weighted": ParityCases(
        LOCAL_PROJ_DOFS_CASES,
        get_dofs_local_1_form_ec_component_weighted_args,
        n_threads=size_of(6),
        rtol=1e-12,
        atol=1e-13,
    ),
    "get_dofs_local_2_form_ec_component": ParityCases(
        LOCAL_PROJ_DOFS_CASES, get_dofs_local_2_form_ec_component_args, n_threads=size_of(2), rtol=1e-12, atol=1e-13
    ),
    "get_dofs_local_2_form_ec_component_weighted": ParityCases(
        LOCAL_PROJ_DOFS_CASES,
        get_dofs_local_2_form_ec_component_weighted_args,
        n_threads=size_of(7),
        rtol=1e-12,
        atol=1e-13,
    ),
    "get_dofs_local_3_form": ParityCases(
        ((True,) * 3, (False,) * 3), get_dofs_local_3_form_args, n_threads=size_of(2), rtol=1e-12, atol=1e-13
    ),
    "get_dofs_local_3_form_weighted": ParityCases(
        ((True,) * 3, (False,) * 3), get_dofs_local_3_form_weighted_args, n_threads=size_of(8), rtol=1e-12, atol=1e-13
    ),
    "assemble_basis_projection_operator_local": ParityCases(
        LOCAL_PROJ_ASSEMBLY_CASES, assemble_basis_projection_operator_local_args, n_threads=size_of(8)
    ),
    "fill_matrix_column": ParityCases(((0, 0), (1, 5)), fill_matrix_column_args, n_threads=size_of(6)),
    "are_quadrature_points_zero": ParityCases((1, 3), are_quadrature_points_zero_args),
    "get_rows": ParityCases(GET_ROWS_CASES, get_rows_args),
    # sph
    # SPH: one thread per marker
    "push_v_sph_pressure": ParityCases(
        SPH_PUSH_CASES, sph_push_args((0.3, -0.2, 0.9), 1.3), n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "push_v_sph_pressure_ideal_gas": ParityCases(
        SPH_PUSH_CASES, sph_push_args((0.3, -0.2, 0.9), 1.3, 1.4), n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "push_v_viscosity": ParityCases(SPH_PUSH_CASES, sph_push_args(), n_threads=markers_of(2), **GEOMETRY_TOLERANCES),
    "sph_isotherm_kappa": ParityCases((18, 21), sph_isotherm_kappa_args, n_threads=markers_of(2)),
    "sph_mean_velocity_coeffs": ParityCases(
        SPH_PUSH_CASES, sph_coeffs_args((18, 19, 20)), n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "sph_pressure_coeffs": ParityCases(
        SPH_PUSH_CASES, sph_coeffs_args((18, 19, 20), 1.4), n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    "sph_viscosity_tensor": ParityCases(
        SPH_PUSH_CASES, sph_coeffs_args(range(21, 30), 0.7), n_threads=markers_of(2), **GEOMETRY_TOLERANCES
    ),
    # one thread per column of the marker array
    "sph_physical_positions": ParityCases(
        range(N_GEOMETRY_DOMAINS),
        sph_physical_positions_args,
        n_threads=lambda args: args[0].markers.shape[1],
        **GEOMETRY_TOLERANCES,
    ),
    # one thread per evaluation point
    "box_based_evaluation_flat": ParityCases(
        SPH_EVALUATION_CASES, sph_evaluation_args(True), n_threads=size_of(1), **GEOMETRY_TOLERANCES
    ),
    "naive_evaluation_flat": ParityCases(
        SPH_EVALUATION_CASES, sph_evaluation_args(False), n_threads=size_of(1), **GEOMETRY_TOLERANCES
    ),
    # box sorting, a case per step: one thread per marker or per box, whichever are more
    "box_particles": ParityCases(range(4), box_particles_args, n_threads=sph_box_threads("box_particles")),
    "fill_boxes": ParityCases(range(4), fill_boxes_args, n_threads=sph_box_threads("fill_boxes")),
    "sort_and_fill_boxes": ParityCases(
        range(SORTING_N_COLS + 5), sort_and_fill_boxes_args, n_threads=sph_box_threads("sort_and_fill_boxes")
    ),
    "box_and_sort_particles": ParityCases(
        range(SORTING_N_COLS + 7), box_and_sort_particles_args, n_threads=sph_box_threads("box_and_sort_particles")
    ),
    "initialize_neighbours": ParityCases(((3, 3, 2), (1, 1, 1), (4, 1, 2)), initialize_neighbours_args),
}
