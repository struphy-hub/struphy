import logging

import pytest

logger = logging.getLogger("struphy")


# Test matrix for several valid initialization modes of Derham.
@pytest.mark.parametrize("num_elements", [(4, 4, 6)])
@pytest.mark.parametrize(
    "init_kwargs, expected",
    [
        pytest.param(
            {
                "degree": (1, 2, 3),
                "bcs": (("dirichlet", "free"), ("free", "dirichlet"), None),
            },
            {
                "degree": (1, 2, 3),
                "bcs": (("dirichlet", "free"), ("free", "dirichlet"), None),
                "nquads": (2, 3, 4),
                "nquads_proj": (2, 3, 4),
                "mpi_dims_mask": (True, True, True),
                "with_projectors": True,
                "with_local_projectors": False,
                "spl_kind": (False, False, True),
                "dirichlet_bc": ((True, False), (False, True), (False, False)),
            },
            id="mixed-hom-dirichlet-eta12",
        ),
        pytest.param(
            {"degree": (1, 2, 3), "bcs": (("free", "free"), None, ("dirichlet", "dirichlet"))},
            {
                "degree": (1, 2, 3),
                "bcs": (("free", "free"), None, ("dirichlet", "dirichlet")),
                "nquads": (2, 3, 4),
                "nquads_proj": (2, 3, 4),
                "mpi_dims_mask": (True, True, True),
                "with_projectors": True,
                "with_local_projectors": False,
                "spl_kind": (False, True, False),
                "dirichlet_bc": ((False, False), (False, False), (True, True)),
            },
            id="mixed-hom-dirichlet-eta13",
        ),
        pytest.param(
            {},
            {
                "degree": (1, 1, 1),
                "bcs": (None, None, None),
                "nquads": (2, 2, 2),
                "nquads_proj": (2, 2, 2),
                "mpi_dims_mask": (True, True, True),
                "with_projectors": True,
                "with_local_projectors": False,
                "spl_kind": (True, True, True),
                "dirichlet_bc": ((False, False), (False, False), (False, False)),
            },
            id="defaults-only",
        ),
        pytest.param(
            {
                "degree": (1, 2, 3),
                "bcs": (("free", "dirichlet"), None, ("dirichlet", "free")),
                "nquads": (4, 5, 6),
                "nquads_proj": (5, 6, 7),
            },
            {
                "degree": (1, 2, 3),
                "bcs": (("free", "dirichlet"), None, ("dirichlet", "free")),
                "nquads": (4, 5, 6),
                "nquads_proj": (5, 6, 7),
                "mpi_dims_mask": (True, True, True),
                "with_projectors": True,
                "with_local_projectors": False,
                "spl_kind": (False, True, False),
                "dirichlet_bc": ((False, True), (False, False), (True, False)),
            },
            id="custom-quads-without-projectors",
        ),
        pytest.param(
            {
                "degree": (1, 2, 3),
                "bcs": (None, None, ("dirichlet", "free")),
                "local_projectors": True,
            },
            {
                "degree": (1, 2, 3),
                "bcs": (None, None, ("dirichlet", "free")),
                "nquads": (2, 3, 4),
                "nquads_proj": (2, 3, 4),
                "mpi_dims_mask": (True, True, True),
                "with_projectors": True,
                "with_local_projectors": True,
                "spl_kind": (True, True, False),
                "dirichlet_bc": ((False, False), (False, False), (True, False)),
            },
            id="with-local-projectors",
        ),
    ],
)
def test_psydac_derham(num_elements, init_kwargs, expected):
    """Test Derham initialization across multiple valid constructor configurations."""

    from feectools.linalg.block import BlockVector
    from feectools.linalg.stencil import StencilVector
    from maybempi import MPI

    from struphy.feec.psydac_derham import Derham
    from struphy.io.options import DerhamOptions
    from struphy.topology.grids import TensorProductGrid

    comm = MPI.COMM_WORLD
    grid = TensorProductGrid(num_elements=num_elements)
    derham_opts = DerhamOptions(**init_kwargs)
    derham = Derham(grid, derham_opts, comm=comm)

    assert derham.num_elements == tuple(num_elements)
    assert derham.degree == expected["degree"]
    assert derham.bcs == expected["bcs"]
    assert derham.nquads == expected["nquads"]
    assert derham.nquads_proj == expected["nquads_proj"]
    assert derham.mpi_dims_mask == expected["mpi_dims_mask"]
    assert derham.with_projectors is expected["with_projectors"]
    assert derham.with_local_projectors is expected["with_local_projectors"]
    assert derham.spl_kind == expected["spl_kind"]
    assert derham.dirichlet_bc == expected["dirichlet_bc"]
    assert derham.comm is comm

    # Discrete differential operators should always be built.
    assert derham.grad is not None
    assert derham.curl is not None
    assert derham.div is not None

    # All coefficient spaces must be available and instantiable.
    for form in ("0", "1", "2", "3", "v"):
        vec = derham.coeff_spaces[form].zeros()
        assert isinstance(vec, (StencilVector, BlockVector))

    if derham.with_projectors:
        assert all(projector is not None for projector in derham.projectors.values())
    else:
        assert all(projector is None for projector in derham.projectors.values())

    if derham.with_local_projectors:
        assert all(projector is not None for projector in derham.projectors_global.values())
        assert all(projector is not None for projector in derham.projectors_local.values())
        assert derham.P0 is derham.P0loc
        assert derham.P1 is derham.P1loc
        assert derham.P2 is derham.P2loc
        assert derham.P3 is derham.P3loc
        assert derham.Pv is derham.Pvloc

    # serialization
    derham2 = Derham.from_dict(derham.to_dict(), comm=comm)
    assert derham.to_dict() == derham2.to_dict()


@pytest.mark.parametrize("p", [1, 2, 3])
def test_prepare_eval_tp_fixed_derivatives(p):
    """The first derivatives of the N- and D-splines from ``prepare_eval_tp_fixed(..., derivatives=True)`` agree with
    finite differences of the values, in clamped and periodic directions; the spans and values are those of the
    default call."""
    import cunumpy as xp
    from maybempi import MPI

    from struphy.feec.psydac_derham import Derham
    from struphy.io.options import DerhamOptions
    from struphy.topology.grids import TensorProductGrid

    # clamped (free and Dirichlet) and periodic directions
    bcs = (("free", "free"), None, ("dirichlet", "dirichlet"))
    derham = Derham(
        TensorProductGrid(num_elements=(8, 6, 6)), DerhamOptions(degree=(p, p, p), bcs=bcs), comm=MPI.COMM_WORLD
    )
    # local quadrature points: inside the cells, away from the knots (derivatives of splines jump at the knots)
    pts = [pt.flatten() for pt in derham.V0splines.quad_grid_pts[0]]
    spans, bn, bd, dbn, dbd = derham.prepare_eval_tp_fixed(pts, derivatives=True)
    spans_0, bn_0, bd_0 = derham.prepare_eval_tp_fixed(pts)

    h = 1e-6
    for d in range(3):
        assert xp.all(spans[d] == spans_0[d])
        assert xp.allclose(bn[d], bn_0[d]) and xp.allclose(bd[d], bd_0[d])
        _, bn_p, bd_p = derham.prepare_eval_tp_fixed([pts[k] + h if k == d else pts[k] for k in range(3)])
        _, bn_m, bd_m = derham.prepare_eval_tp_fixed([pts[k] - h if k == d else pts[k] for k in range(3)])
        for der, val_p, val_m in ((dbn[d], bn_p[d], bn_m[d]), (dbd[d], bd_p[d], bd_m[d])):
            fd = (val_p - val_m) / (2 * h)
            assert xp.allclose(der, fd, rtol=0.0, atol=1e-5 * max(float(xp.max(xp.abs(fd))), 1.0))


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize("p", [2, 3, 4])
def test_periodic_num_elements_guard(p):
    """A periodic direction with num_elements == degree >= 2 is rejected (its basis functions overlap themselves and
    the projections are wrong, e.g. the interpolant of 1 was 1.2 for 3 cubic elements); with num_elements == degree + 1
    the interpolant of a constant is exact."""
    import numpy as np
    from maybempi import MPI

    from struphy.feec.psydac_derham import Derham
    from struphy.io.options import DerhamOptions
    from struphy.topology.grids import TensorProductGrid

    with pytest.raises(ValueError, match="periodic splines need num_elements >= degree"):
        Derham(TensorProductGrid(num_elements=(8, p, 1)), DerhamOptions(degree=(3, p, 1)), comm=MPI.COMM_WORLD)

    derham = Derham(TensorProductGrid(num_elements=(8, p + 1, 1)), DerhamOptions(degree=(3, p, 1)), comm=MPI.COMM_WORLD)
    # the entries owned by this process (toarray fills those of the other processes with zeros)
    coeffs = derham.projectors["0"](lambda e1, e2, e3: 1.0 + 0.0 * e1).toarray_local()
    assert np.allclose(coeffs, 1.0)
