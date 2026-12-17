"""Tests of the Fourier-mask filter (``FilterParameters(use_filter="fourier_mask")``) and of
:func:`~struphy.pic.accumulation.filter.field_aligned_mask`."""

import numpy as np
import pytest

NEL = (8, 4, 6)
DEGREE = (2, 1, 3)


def _derham():
    from maybempi import MPI

    from struphy.feec.psydac_derham import Derham
    from struphy.io.options import DerhamOptions
    from struphy.topology.grids import TensorProductGrid

    return Derham(TensorProductGrid(num_elements=NEL), DerhamOptions(degree=DEGREE), comm=MPI.COMM_WORLD)


def _random(derham, space_id, seed):
    """Random coefficient vector, the same global values on every rank (each rank fills its own part)."""
    vec = derham.coeff_spaces[derham.space_to_form[space_id]].zeros()
    comps = [vec] if space_id == "H1" else list(vec.blocks)
    for k, comp in enumerate(comps):
        sp = comp.space
        full = np.random.default_rng(seed + k).standard_normal(tuple(sp.npts))
        local = tuple(slice(p * m, p * m + e - s + 1) for p, m, s, e in zip(sp.pads, sp.shifts, sp.starts, sp.ends))
        comp._data[local] = full[tuple(slice(s, e + 1) for s, e in zip(sp.starts, sp.ends))]
    vec.update_ghost_regions()
    return vec


def _global(comp):
    """Global coefficient array of a StencilVector (gathered on all ranks)."""
    from maybempi import MPI

    sp = comp.space
    local = tuple(slice(p * m, p * m + e - s + 1) for p, m, s, e in zip(sp.pads, sp.shifts, sp.starts, sp.ends))
    full = np.zeros(tuple(sp.npts))
    full[tuple(slice(s, e + 1) for s, e in zip(sp.starts, sp.ends))] = comp._data[local]
    comm = MPI.COMM_WORLD
    if comm.Get_size() > 1:
        comm.Allreduce(MPI.IN_PLACE, full, op=MPI.SUM)
    return full


def _keep(n1, n2, n3):
    """Keep |n1| >= 1 and |n3| <= 2 (any n2)."""
    return (np.abs(n1) >= 1) & (np.abs(n3) <= 2) & (n2 == n2)


@pytest.mark.parametrize("space_id", ["H1", "Hcurl", "Hdiv"])
def test_fourier_mask_projector(space_id):
    """The filter removes exactly the masked Fourier modes of each component, keeps the others, and is an idempotent,
    symmetric projector on the coefficients (1 or several ranks)."""
    from struphy.pic.accumulation.filter import AccumFilter, FilterParameters

    derham = _derham()
    filt = AccumFilter(FilterParameters(use_filter="fourier_mask", keep=_keep), derham, space_id)
    x = _random(derham, space_id, 1)
    y = _random(derham, space_id, 7)
    px = filt(x.copy())
    py = filt(y.copy())

    comps_x = [x] if space_id == "H1" else list(x.blocks)
    comps_px = [px] if space_id == "H1" else list(px.blocks)
    for cx, cpx in zip(comps_x, comps_px):
        npts = tuple(cx.space.npts)
        n = [np.rint(np.fft.fftfreq(N) * N).astype(int) for N in npts]
        mask = np.broadcast_to(_keep(n[0][:, None, None], n[1][None, :, None], n[2][None, None, :]), npts)
        fx, fpx = np.fft.fftn(_global(cx)), np.fft.fftn(_global(cpx))
        assert np.allclose(fpx[~mask], 0.0, atol=1e-12)
        assert np.allclose(fpx[mask], fx[mask], atol=1e-12)

    # idempotent and symmetric (with respect to the Euclidean inner product of the coefficients)
    ppx = filt(px.copy())
    assert np.allclose((ppx - px).toarray(), 0.0, atol=1e-12)
    assert abs(px.inner(y) - x.inner(py)) < 1e-12 * abs(x.inner(y)) + 1e-12


@pytest.mark.parametrize("space_id", ["H1", "Hcurl"])
def test_fourier_mask_dirichlet_direction(space_id):
    """With Dirichlet conditions in eta_1 (non-periodic), the filter transforms only eta_2 and eta_3: it removes the
    masked (n2, n3) modes for every coefficient along eta_1 (the mask evaluated at n1 = 0), keeps the others, and is
    an idempotent, symmetric projector (1 or several ranks)."""
    from maybempi import MPI

    from struphy.feec.psydac_derham import Derham
    from struphy.io.options import DerhamOptions
    from struphy.pic.accumulation.filter import AccumFilter, FilterParameters
    from struphy.topology.grids import TensorProductGrid

    derham = Derham(
        TensorProductGrid(num_elements=NEL),
        DerhamOptions(degree=DEGREE, bcs=(("dirichlet", "dirichlet"), None, None)),
        comm=MPI.COMM_WORLD,
    )
    assert derham.spl_kind == (False, True, True)

    def keep(n1, n2, n3):
        # n1 is 0 along the non-periodic direction
        assert np.all(n1 == 0)
        return (np.abs(n2) >= 1) & (np.abs(n3) <= 2)

    filt = AccumFilter(FilterParameters(use_filter="fourier_mask", keep=keep), derham, space_id)
    assert filt.fourier_axes == (1, 2)
    x = _random(derham, space_id, 11)
    y = _random(derham, space_id, 17)
    px = filt(x.copy())
    py = filt(y.copy())

    comps_x = [x] if space_id == "H1" else list(x.blocks)
    comps_px = [px] if space_id == "H1" else list(px.blocks)
    for cx, cpx in zip(comps_x, comps_px):
        npts = tuple(cx.space.npts)
        n2 = np.rint(np.fft.fftfreq(npts[1]) * npts[1]).astype(int)
        n3 = np.rint(np.fft.fftfreq(npts[2]) * npts[2]).astype(int)
        mask = np.broadcast_to(keep(np.zeros(1, dtype=int)[:, None, None], n2[None, :, None], n3[None, None, :]), npts)
        fx = np.fft.fftn(_global(cx), axes=(1, 2))
        fpx = np.fft.fftn(_global(cpx), axes=(1, 2))
        assert np.allclose(fpx[~mask], 0.0, atol=1e-12)
        assert np.allclose(fpx[mask], fx[mask], atol=1e-12)

    ppx = filt(px.copy())
    assert np.allclose((ppx - px).toarray(), 0.0, atol=1e-12)
    assert abs(px.inner(y) - x.inner(py)) < 1e-12 * abs(x.inner(y)) + 1e-12


def test_filter_none_is_identity():
    """use_filter=None leaves the vector unchanged."""
    from struphy.pic.accumulation.filter import AccumFilter, FilterParameters

    derham = _derham()
    x = _random(derham, "Hcurl", 3)
    y = AccumFilter(FilterParameters(), derham, "Hcurl")(x.copy())
    assert np.array_equal(y.toarray(), x.toarray())


@pytest.mark.mpi_skip
def test_field_aligned_mask():
    """In a Cuboid with b0 = (sin th, 0, cos th): the kept modes are those with k_perp >= k_perp_min and |n_i| <=
    n_max (k_perp of mode n: |k x b0| with k = 2 pi (n1/Lx, n2/Ly, n3/Lz))."""
    from struphy import domains, equils
    from struphy.pic.accumulation.filter import field_aligned_mask

    lx, ly, lz, th = 4.0, 1.0, 20.0, np.deg2rad(10.0)
    domain = domains.Cuboid(r1=lx, r2=ly, r3=lz)
    equil = equils.HomogenSlab(B0x=np.sin(th), B0z=np.cos(th))
    equil.domain = domain
    keep = field_aligned_mask(domain, equil, k_perp_min=0.5, n_max=(3, 0, 5))
    b0 = np.array([np.sin(th), 0.0, np.cos(th)])
    for n in [(0, 0, 0), (0, 0, 1), (0, 0, 5), (1, 0, 0), (1, 0, -1), (3, 0, 2), (4, 0, 0), (1, 0, 6), (1, 1, 0)]:
        k = 2 * np.pi * np.array(n) / np.array([lx, ly, lz])
        k_perp = np.linalg.norm(np.cross(k, b0))
        expected = k_perp >= 0.5 and abs(n[0]) <= 3 and abs(n[1]) <= 0 and abs(n[2]) <= 5
        assert bool(keep(np.array(n[0]), np.array(n[1]), np.array(n[2]))) == expected, (n, k_perp)


def test_projected_operator():
    """ProjectedOperator: P A P + (I - P) B (I - P), here with A = M1 and B = 2 M1 (mass matrices commute with the
    Fourier filter on a uniform periodic grid), compared with the operator built from its pieces."""
    from struphy.feec.mass import WeightedMassOperators
    from struphy.pic.accumulation.filter import AccumFilter, FilterParameters, ProjectedOperator

    derham = _derham()
    from struphy import domains

    mass_ops = WeightedMassOperators(derham, domains.Cuboid(r1=2.0, r2=1.0, r3=3.0))
    filt = AccumFilter(FilterParameters(use_filter="fourier_mask", keep=_keep), derham, "Hcurl")
    m1 = mass_ops.M1
    x = _random(derham, "Hcurl", 11)
    out = ProjectedOperator(m1, filt, 2.0 * m1).dot(x)
    px = filt(x.copy())
    rest = x.copy()
    rest -= px
    expected = filt(m1.dot(px))
    b_rest = (2.0 * m1).dot(rest)
    expected += b_rest - filt(b_rest.copy())
    assert np.allclose(out.toarray(), expected.toarray(), atol=1e-12)
    # without complement operator: identity on the removed modes
    out = ProjectedOperator(m1, filt).dot(x)
    expected = filt(m1.dot(px)) + rest
    assert np.allclose(out.toarray(), expected.toarray(), atol=1e-12)


@pytest.mark.mpi_skip
def test_filter_params_serialization():
    """FilterParameters with k_perp_min round-trips through its dict form (run metadata); a callable keep is not
    compared (dataclass equality) and not serialized."""
    import json
    from dataclasses import asdict, fields

    from struphy.pic.accumulation.filter import FilterParameters, as_filter_params

    fp = FilterParameters(use_filter="fourier_mask", k_perp_min=0.05, n_max=(5, 0, 5))
    dct = {f.name: getattr(fp, f.name) for f in fields(fp) if f.metadata.get("serialize", True)}
    restored = as_filter_params(json.loads(json.dumps(dct)))
    assert restored == fp
    assert FilterParameters(use_filter="fourier_mask", keep=_keep) == FilterParameters(use_filter="fourier_mask")
    assert "keep" in asdict(fp) and "keep" not in dct


@pytest.mark.mpi_skip
def test_filter_explicit_dkm_not_supported():
    """The field filter is refused in the explicit scheme of DriftKineticMaxwellCoupling."""
    from struphy.pic.accumulation.filter import FilterParameters
    from struphy.propagators.drift_kinetic_maxwell_coupling import DriftKineticMaxwellCoupling

    fp = FilterParameters(use_filter="fourier_mask", k_perp_min=0.05)
    with pytest.raises(NotImplementedError):
        DriftKineticMaxwellCoupling.Options(algo="explicit", alpha_par=1.0, matrix_free=True, filter_params=fp)
    DriftKineticMaxwellCoupling.Options(algo="implicit", filter_params=fp)
    DriftKineticMaxwellCoupling.Options(algo="explicit", alpha_par=1.0, matrix_free=True)
