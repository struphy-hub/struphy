import copy
import importlib.util
import logging
import os
import pickle
import signal
import subprocess
import sys

import cunumpy
import pytest

logger = logging.getLogger("struphy")


@pytest.mark.parametrize("mapping", ["Cuboid", "IGAPolarCylinder"])
def test_domain_deepcopy(mapping):
    """Deepcopy of a domain should preserve behavior and rebuild runtime kernel arguments."""

    import cunumpy as xp

    from struphy import domains

    domain = getattr(domains, mapping)()
    domain_copy = copy.deepcopy(domain)

    assert domain_copy is not domain
    assert domain_copy.__class__ is domain.__class__
    assert domain_copy.args_domain is not domain.args_domain

    # Kernel input arrays are expected to be independent between original and copy.
    assert domain_copy.args_domain.params is not domain.args_domain.params
    assert domain_copy.args_domain.degree is not domain.args_domain.degree

    markers = xp.array([[0.2], [0.4], [0.6]])
    assert xp.allclose(domain(markers), domain_copy(markers))
    assert xp.allclose(domain.jacobian(markers), domain_copy.jacobian(markers))


@pytest.mark.parametrize("mapping", ["Cuboid", "IGAPolarCylinder"])
def test_domain_pickle_roundtrip(mapping):
    """Pickle round-trip of a domain should rebuild runtime kernel arguments."""

    import cunumpy as xp

    from struphy import domains

    domain = getattr(domains, mapping)()
    restored = pickle.loads(pickle.dumps(domain, protocol=pickle.HIGHEST_PROTOCOL))

    assert restored is not domain
    assert restored.__class__ is domain.__class__
    assert restored.args_domain is not None
    assert restored.args_domain.kind_map == domain.args_domain.kind_map

    markers = xp.array([[0.3], [0.5], [0.7]])
    assert xp.allclose(domain(markers), restored(markers))
    assert xp.allclose(domain.jacobian_det(markers), restored.jacobian_det(markers))


def test_spline_default(with_gvec=False):
    """Spline() with default arguments should use the control points of the default GVEC equilibrium."""

    if not with_gvec:
        pytest.skip("GVEC not tested here (with_gvec=False), like the other GVEC tests")
    pytest.importorskip("gvec")

    import cunumpy as xp

    from struphy.fields_background.equils import GVECequilibrium
    from struphy.geometry.base import Spline

    domain = Spline()
    ref = GVECequilibrium().domain

    assert xp.allclose(domain.cx, ref.cx)
    assert xp.allclose(domain.cy, ref.cy)
    assert xp.allclose(domain.cz, ref.cz)

    markers = xp.array([[0.3], [0.5], [0.7]])
    assert xp.allclose(domain(markers), ref(markers))
    assert xp.allclose(domain.jacobian_det(markers), ref.jacobian_det(markers))


def test_prepare_arg():
    """Tests prepare_arg static method in domain base class."""

    import cunumpy as xp

    from struphy.geometry.base import Domain

    def a1(e1, e2, e3):
        return e1 * e2

    def a2(e1, e2, e3):
        return e2 * e3

    def a3(e1, e2, e3):
        return e3 * e1

    def a_vec(e1, e2, e3):
        a_1 = e1 * e2
        a_2 = e2 * e3
        a_3 = e3 * e1

        return xp.stack((a_1, a_2, a_3), axis=0)

    # ========== tensor-product/slice evaluation ===============
    e1 = xp.random.rand(4)
    e2 = xp.random.rand(5)
    e3 = xp.random.rand(6)

    E1, E2, E3, is_sparse_meshgrid = Domain.prepare_eval_pts(e1, e2, e3, flat_eval=False)

    shape_scalar = (E1.shape[0], E2.shape[1], E3.shape[2], 1)
    shape_vector = (E1.shape[0], E2.shape[1], E3.shape[2], 3)

    # ======== callables ============

    # scalar function
    assert Domain.prepare_arg(a1, E1, E2, E3).shape == shape_scalar
    assert Domain.prepare_arg((a1,), E1, E2, E3).shape == shape_scalar
    assert (
        Domain.prepare_arg(
            [
                a1,
            ],
            E1,
            E2,
            E3,
        ).shape
        == shape_scalar
    )

    # vector-valued function
    assert Domain.prepare_arg(a_vec, E1, E2, E3).shape == shape_vector
    assert Domain.prepare_arg((a1, a2, a3), E1, E2, E3).shape == shape_vector
    assert Domain.prepare_arg([a1, a2, a3], E1, E2, E3).shape == shape_vector

    # ======== arrays ===============

    A1 = a1(E1, E2, E3)
    A2 = a2(E1, E2, E3)
    A3 = a3(E1, E2, E3)

    A = a_vec(E1, E2, E3)

    # scalar function
    assert Domain.prepare_arg(A1, E1, E2, E3).shape == shape_scalar
    assert Domain.prepare_arg((A1,), E1, E2, E3).shape == shape_scalar
    assert (
        Domain.prepare_arg(
            [
                A1,
            ],
            E1,
            E2,
            E3,
        ).shape
        == shape_scalar
    )

    # vector-valued function
    assert Domain.prepare_arg(A, E1, E2, E3).shape == shape_vector
    assert Domain.prepare_arg((A1, A2, A3), E1, E2, E3).shape == shape_vector
    assert Domain.prepare_arg([A1, A2, A3], E1, E2, E3).shape == shape_vector

    # ============== markers evaluation ==========================
    markers = xp.random.rand(6, 10)

    shape_scalar = (markers.shape[1], 1)
    shape_vector = (markers.shape[1], 3)

    # ======== callables ============

    # scalar function
    assert Domain.prepare_arg(a1, markers).shape == shape_scalar
    assert Domain.prepare_arg((a1,), markers).shape == shape_scalar
    assert (
        Domain.prepare_arg(
            [
                a1,
            ],
            markers,
        ).shape
        == shape_scalar
    )

    # vector-valued function
    assert Domain.prepare_arg(a_vec, markers).shape == shape_vector
    assert Domain.prepare_arg((a1, a2, a3), markers).shape == shape_vector
    assert Domain.prepare_arg([a1, a2, a3], markers).shape == shape_vector

    # ======== arrays ===============

    A1 = a1(markers[0], markers[1], markers[2])
    A2 = a2(markers[0], markers[1], markers[2])
    A3 = a3(markers[0], markers[1], markers[2])

    A = a_vec(markers[0], markers[1], markers[2])

    # scalar function
    assert Domain.prepare_arg(A1, markers).shape == shape_scalar
    assert Domain.prepare_arg((A1,), markers).shape == shape_scalar
    assert (
        Domain.prepare_arg(
            [
                A1,
            ],
            markers,
        ).shape
        == shape_scalar
    )

    # vector-valued function
    assert Domain.prepare_arg(A, markers).shape == shape_vector
    assert Domain.prepare_arg((A1, A2, A3), markers).shape == shape_vector
    assert Domain.prepare_arg([A1, A2, A3], markers).shape == shape_vector


@pytest.mark.parametrize("sfl, pol_period", [(False, 1), (False, 2), (True, 1)])
def test_hollow_torus_inverse_map(sfl, pol_period):
    """HollowTorus.inverse_map must invert the mapping, also on the midplane z = 0."""

    import cunumpy as xp

    from struphy.geometry.domains import HollowTorus

    domain = HollowTorus(sfl=sfl, pol_period=pol_period)

    xp.random.seed(1234)
    etas = xp.random.rand(3, 50)
    # eta2 = 0 and eta2 = 0.5 lie on the midplane
    etas[1, :10] = 0.0
    etas[1, 10:20] = 0.5

    x, y, z = domain(etas, remove_outside=False)
    e1, e2, e3 = domain.inverse_map(x, y, z)

    assert xp.allclose(domain(xp.stack([e1, e2, e3]), remove_outside=False), xp.stack([x, y, z]))
    assert xp.allclose(e1, etas[0])
    assert xp.allclose(xp.minimum(xp.abs(e2 - etas[1]), 1 - xp.abs(e2 - etas[1])), 0.0)
    assert xp.allclose(e3, etas[2])


@pytest.mark.parametrize(
    "mapping",
    [
        "Cuboid",
        "HollowCylinder",
        "Colella",
        "Orthogonal",
        "HollowTorus",
        "PoweredEllipticCylinder",
        "ShafranovShiftCylinder",
        "ShafranovSqrtCylinder",
        "ShafranovDshapedCylinder",
        # "GVECunit",
        "DESCunit",
        "IGAPolarCylinder",
        "IGAPolarTorus",
        "Tokamak",
    ],
)
def test_evaluation_mappings(mapping):
    """Tests domain object creation with default parameters and evaluation of metric coefficients."""

    import cunumpy as xp

    from struphy import domains
    from struphy.geometry.base import Domain

    # arrays:
    arr1 = xp.linspace(0.0, 1.0, 4)
    arr2 = xp.linspace(0.0, 1.0, 5)
    arr3 = xp.linspace(0.0, 1.0, 6)
    arrm = xp.random.rand(8, 10)
    logger.info("")
    logger.info('Testing "evaluate"...')
    logger.info(f"array shapes: {arr1.shape} {arr2.shape} {arr3.shape} {arrm.shape}")

    domain_class = getattr(domains, mapping)
    domain = domain_class()
    logger.info("")
    logger.info("Domain object set.")

    assert isinstance(domain, Domain)
    logger.info(f"domain's kind_map   : {domain.kind_map}")
    logger.info(f"domain's params : {domain.params}")

    # Test to-from-dict:
    domain_dict = domain.to_dict()
    logger.info("\ndomain_dict:")
    for k, v in domain_dict.items():
        logger.info(f"{k} = {v}")
    domain_from_dict = domain.__class__.from_dict(domain_dict)

    # point-wise evaluation:
    logger.info(f"pointwise evaluation, shape: {domain(0.5, 0.5, 0.5, squeeze_out=True).shape}")
    assert domain(0.5, 0.5, 0.5, squeeze_out=True).shape == (3,)
    assert domain.jacobian(0.5, 0.5, 0.5, squeeze_out=True).shape == (3, 3)
    assert isinstance(domain.jacobian_det(0.5, 0.5, 0.5, squeeze_out=True), float)
    assert domain.jacobian_inv(0.5, 0.5, 0.5, squeeze_out=True).shape == (3, 3)
    assert domain.metric(0.5, 0.5, 0.5, squeeze_out=True).shape == (3, 3)
    assert domain.metric_inv(0.5, 0.5, 0.5, squeeze_out=True).shape == (3, 3)

    # markers evaluation:
    logger.info(f"markers evaluation, shape: {domain(arrm).shape}")
    assert domain(arrm).shape == (3, arrm.shape[1])
    assert domain.jacobian(arrm).shape == (3, 3, arrm.shape[1])
    assert domain.jacobian_det(arrm).shape == (arrm.shape[1],)
    assert domain.jacobian_inv(arrm).shape == (3, 3, arrm.shape[1])
    assert domain.metric(arrm).shape == (3, 3, arrm.shape[1])
    assert domain.metric_inv(arrm).shape == (3, 3, arrm.shape[1])

    # eta1-array evaluation:
    logger.info(f"eta1 array evaluation, shape: {domain(arr1, 0.5, 0.5, squeeze_out=True).shape}")
    assert domain(arr1, 0.5, 0.5, squeeze_out=True).shape == (3,) + arr1.shape
    assert domain.jacobian(arr1, 0.5, 0.5, squeeze_out=True).shape == (3, 3) + arr1.shape
    assert domain.jacobian_inv(arr1, 0.5, 0.5, squeeze_out=True).shape == (3, 3) + arr1.shape
    assert domain.jacobian_det(arr1, 0.5, 0.5, squeeze_out=True).shape == () + arr1.shape
    assert domain.metric(arr1, 0.5, 0.5, squeeze_out=True).shape == (3, 3) + arr1.shape
    assert domain.metric_inv(arr1, 0.5, 0.5, squeeze_out=True).shape == (3, 3) + arr1.shape

    # eta2-array evaluation:
    logger.info(f"eta2 array evaluation, shape: {domain(0.5, arr2, 0.5, squeeze_out=True).shape}")
    assert domain(0.5, arr2, 0.5, squeeze_out=True).shape == (3,) + arr2.shape
    assert domain.jacobian(0.5, arr2, 0.5, squeeze_out=True).shape == (3, 3) + arr2.shape
    assert domain.jacobian_inv(0.5, arr2, 0.5, squeeze_out=True).shape == (3, 3) + arr2.shape
    assert domain.jacobian_det(0.5, arr2, 0.5, squeeze_out=True).shape == () + arr2.shape
    assert domain.metric(0.5, arr2, 0.5, squeeze_out=True).shape == (3, 3) + arr2.shape
    assert domain.metric_inv(0.5, arr2, 0.5, squeeze_out=True).shape == (3, 3) + arr2.shape

    # eta3-array evaluation:
    logger.info(f"eta3 array evaluation, shape: {domain(0.5, 0.5, arr3).shape}")
    assert domain(0.5, 0.5, arr3, squeeze_out=True).shape == (3,) + arr3.shape
    assert domain.jacobian(0.5, 0.5, arr3, squeeze_out=True).shape == (3, 3) + arr3.shape
    assert domain.jacobian_inv(0.5, 0.5, arr3, squeeze_out=True).shape == (3, 3) + arr3.shape
    assert domain.jacobian_det(0.5, 0.5, arr3, squeeze_out=True).shape == () + arr3.shape
    assert domain.metric(0.5, 0.5, arr3, squeeze_out=True).shape == (3, 3) + arr3.shape
    assert domain.metric_inv(0.5, 0.5, arr3, squeeze_out=True).shape == (3, 3) + arr3.shape

    # eta1-eta2-array evaluation:
    logger.info(f"eta1-eta2 array evaluation, shape: {domain(arr1, arr2, 0.5, squeeze_out=True)}")
    assert domain(arr1, arr2, 0.5, squeeze_out=True).shape == (3,) + arr1.shape + arr2.shape
    assert domain.jacobian(arr1, arr2, 0.5, squeeze_out=True).shape == (3, 3) + arr1.shape + arr2.shape
    assert domain.jacobian_inv(arr1, arr2, 0.5, squeeze_out=True).shape == (3, 3) + arr1.shape + arr2.shape
    assert domain.jacobian_det(arr1, arr2, 0.5, squeeze_out=True).shape == () + arr1.shape + arr2.shape
    assert domain.metric(arr1, arr2, 0.5, squeeze_out=True).shape == (3, 3) + arr1.shape + arr2.shape
    assert domain.metric_inv(arr1, arr2, 0.5, squeeze_out=True).shape == (3, 3) + arr1.shape + arr2.shape

    # eta1-eta3-array evaluation:
    logger.info(f"eta1-eta3 array evaluation, shape: {domain(arr1, 0.5, arr3, squeeze_out=True)}")
    assert domain(arr1, 0.5, arr3, squeeze_out=True).shape == (3,) + arr1.shape + arr3.shape
    assert domain.jacobian(arr1, 0.5, arr3, squeeze_out=True).shape == (3, 3) + arr1.shape + arr3.shape
    assert domain.jacobian_inv(arr1, 0.5, arr3, squeeze_out=True).shape == (3, 3) + arr1.shape + arr3.shape
    assert domain.jacobian_det(arr1, 0.5, arr3, squeeze_out=True).shape == () + arr1.shape + arr3.shape
    assert domain.metric(arr1, 0.5, arr3, squeeze_out=True).shape == (3, 3) + arr1.shape + arr3.shape
    assert domain.metric_inv(arr1, 0.5, arr3, squeeze_out=True).shape == (3, 3) + arr1.shape + arr3.shape

    # eta2-eta3-array evaluation:
    logger.info(f"eta2-eta3 array evaluation, shape: {domain(0.5, arr2, arr3, squeeze_out=True)}")
    assert domain(0.5, arr2, arr3, squeeze_out=True).shape == (3,) + arr2.shape + arr3.shape
    assert domain.jacobian(0.5, arr2, arr3, squeeze_out=True).shape == (3, 3) + arr2.shape + arr3.shape
    assert domain.jacobian_inv(0.5, arr2, arr3, squeeze_out=True).shape == (3, 3) + arr2.shape + arr3.shape
    assert domain.jacobian_det(0.5, arr2, arr3, squeeze_out=True).shape == () + arr2.shape + arr3.shape
    assert domain.metric(0.5, arr2, arr3, squeeze_out=True).shape == (3, 3) + arr2.shape + arr3.shape
    assert domain.metric_inv(0.5, arr2, arr3, squeeze_out=True).shape == (3, 3) + arr2.shape + arr3.shape

    # eta1-eta2-eta3 array evaluation:
    logger.info(f"eta1-eta2-eta3-array evaluation, shape: {domain(arr1, arr2, arr3)}")
    assert domain(arr1, arr2, arr3).shape == (3,) + arr1.shape + arr2.shape + arr3.shape
    assert domain.jacobian(arr1, arr2, arr3).shape == (3, 3) + arr1.shape + arr2.shape + arr3.shape
    assert domain.jacobian_inv(arr1, arr2, arr3).shape == (3, 3) + arr1.shape + arr2.shape + arr3.shape
    assert domain.jacobian_det(arr1, arr2, arr3).shape == () + arr1.shape + arr2.shape + arr3.shape
    assert domain.metric(arr1, arr2, arr3).shape == (3, 3) + arr1.shape + arr2.shape + arr3.shape
    assert domain.metric_inv(arr1, arr2, arr3).shape == (3, 3) + arr1.shape + arr2.shape + arr3.shape

    # matrix evaluations at one point in third direction
    mat12_x, mat12_y = xp.meshgrid(arr1, arr2, indexing="ij")
    mat13_x, mat13_z = xp.meshgrid(arr1, arr3, indexing="ij")
    mat23_y, mat23_z = xp.meshgrid(arr2, arr3, indexing="ij")

    # eta1-eta2 matrix evaluation:
    logger.info(f"eta1-eta2 matrix evaluation, shape: {domain(mat12_x, mat12_y, 0.5, squeeze_out=True).shape}")
    assert domain(mat12_x, mat12_y, 0.5, squeeze_out=True).shape == (3,) + mat12_x.shape
    assert domain.jacobian(mat12_x, mat12_y, 0.5, squeeze_out=True).shape == (3, 3) + mat12_x.shape
    assert domain.jacobian_inv(mat12_x, mat12_y, 0.5, squeeze_out=True).shape == (3, 3) + mat12_x.shape
    assert domain.jacobian_det(mat12_x, mat12_y, 0.5, squeeze_out=True).shape == () + mat12_x.shape
    assert domain.metric(mat12_x, mat12_y, 0.5, squeeze_out=True).shape == (3, 3) + mat12_x.shape
    assert domain.metric_inv(mat12_x, mat12_y, 0.5, squeeze_out=True).shape == (3, 3) + mat12_x.shape

    # eta1-eta3 matrix evaluation:
    logger.info(f"eta1-eta3 matrix evaluation, shape: {domain(mat13_x, 0.5, mat13_z, squeeze_out=True).shape}")
    assert domain(mat13_x, 0.5, mat13_z, squeeze_out=True).shape == (3,) + mat13_x.shape
    assert domain.jacobian(mat13_x, 0.5, mat13_z, squeeze_out=True).shape == (3, 3) + mat13_x.shape
    assert domain.jacobian_inv(mat13_x, 0.5, mat13_z, squeeze_out=True).shape == (3, 3) + mat13_x.shape
    assert domain.jacobian_det(mat13_x, 0.5, mat13_z, squeeze_out=True).shape == () + mat13_x.shape
    assert domain.metric(mat13_x, 0.5, mat13_z, squeeze_out=True).shape == (3, 3) + mat13_x.shape
    assert domain.metric_inv(mat13_x, 0.5, mat13_z, squeeze_out=True).shape == (3, 3) + mat13_x.shape

    # eta2-eta3 matrix evaluation:
    logger.info(f"eta2-eta3 matrix evaluation, shape: {domain(0.5, mat23_y, mat23_z, squeeze_out=True).shape}")
    assert domain(0.5, mat23_y, mat23_z, squeeze_out=True).shape == (3,) + mat23_y.shape
    assert domain.jacobian(0.5, mat23_y, mat23_z, squeeze_out=True).shape == (3, 3) + mat23_y.shape
    assert domain.jacobian_inv(0.5, mat23_y, mat23_z, squeeze_out=True).shape == (3, 3) + mat23_y.shape
    assert domain.jacobian_det(0.5, mat23_y, mat23_z, squeeze_out=True).shape == () + mat23_y.shape
    assert domain.metric(0.5, mat23_y, mat23_z, squeeze_out=True).shape == (3, 3) + mat23_y.shape
    assert domain.metric_inv(0.5, mat23_y, mat23_z, squeeze_out=True).shape == (3, 3) + mat23_y.shape

    # matrix evaluations for sparse meshgrid
    mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing="ij", sparse=True)
    logger.info(f"sparse meshgrid matrix evaluation, shape: {domain(mat_x, mat_y, mat_z).shape}")
    assert domain(mat_x, mat_y, mat_z).shape == (3,) + (mat_x.shape[0], mat_y.shape[1], mat_z.shape[2])
    assert domain.jacobian(mat_x, mat_y, mat_z).shape == (3, 3) + (mat_x.shape[0], mat_y.shape[1], mat_z.shape[2])
    assert domain.jacobian_inv(mat_x, mat_y, mat_z).shape == (3, 3) + (mat_x.shape[0], mat_y.shape[1], mat_z.shape[2])
    assert domain.jacobian_det(mat_x, mat_y, mat_z).shape == () + (mat_x.shape[0], mat_y.shape[1], mat_z.shape[2])
    assert domain.metric(mat_x, mat_y, mat_z).shape == (3, 3) + (mat_x.shape[0], mat_y.shape[1], mat_z.shape[2])
    assert domain.metric_inv(mat_x, mat_y, mat_z).shape == (3, 3) + (mat_x.shape[0], mat_y.shape[1], mat_z.shape[2])

    # matrix evaluations
    mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing="ij")
    logger.info(f"matrix evaluation, shape: {domain(mat_x, mat_y, mat_z).shape}")
    assert domain(mat_x, mat_y, mat_z).shape == (3,) + mat_x.shape
    assert domain.jacobian(mat_x, mat_y, mat_z).shape == (3, 3) + mat_x.shape
    assert domain.jacobian_inv(mat_x, mat_y, mat_z).shape == (3, 3) + mat_x.shape
    assert domain.jacobian_det(mat_x, mat_y, mat_z).shape == () + mat_x.shape
    assert domain.metric(mat_x, mat_y, mat_z).shape == (3, 3) + mat_x.shape
    assert domain.metric_inv(mat_x, mat_y, mat_z).shape == (3, 3) + mat_x.shape


@pytest.mark.parametrize("s", [0.5, 1.0, 2.0])
def test_powered_ellipse_df_finite_difference(s):
    """Jacobian kernel of PoweredEllipticCylinder must match finite differences of the mapping (issue #424)."""

    import numpy as np

    from struphy.geometry.domains.powered_elliptic_cylinder import powered_elliptic_cylinder_kernels as kernels

    rx, ry, lz = 1.0, 2.0, 6.0
    h = 1e-6
    eta = np.array([0.3, 0.2, 0.7])

    df = np.zeros((3, 3))
    kernels.powered_ellipse_df(*eta, rx, ry, lz, s, df)

    df_fd = np.zeros((3, 3))
    for j in range(3):
        fp, fm = np.zeros(3), np.zeros(3)
        eta_p, eta_m = eta.copy(), eta.copy()
        eta_p[j] += h
        eta_m[j] -= h
        kernels.powered_ellipse(*eta_p, rx, ry, lz, s, fp)
        kernels.powered_ellipse(*eta_m, rx, ry, lz, s, fm)
        df_fd[:, j] = (fp - fm) / (2 * h)

    assert np.allclose(df, df_fd, rtol=1e-6, atol=1e-8)


def test_pullback():
    """Tests pullbacks to p-forms."""

    import cunumpy as xp

    from struphy import domains
    from struphy.geometry.base import Domain

    # arrays:
    arr1 = xp.linspace(0.0, 1.0, 4)
    arr2 = xp.linspace(0.0, 1.0, 5)
    arr3 = xp.linspace(0.0, 1.0, 6)
    logger.info("")
    logger.info('Testing "pull"...')
    logger.info(f"array shapes: {arr1.shape} {arr2.shape} {arr3.shape}")

    markers = xp.random.rand(6, 13)

    # physical function to pull back (used as components of forms too):
    def fun(x, y, z):
        return xp.exp(x) * xp.sin(y) * xp.cos(z)

    domain_class = getattr(domains, "Colella")
    domain = domain_class()
    logger.info("")
    logger.info("Domain object set.")

    assert isinstance(domain, Domain)
    logger.info(f"domain's kind_map   : {domain.kind_map}")
    logger.info(f"domain's params : {domain.params}")

    for p_str in domain.dict_transformations["pull"]:
        logger.info(f"component: {p_str}")

        if p_str == "0" or p_str == "3":
            fun_form = fun
        else:
            fun_form = [fun, fun, fun]

        # point-wise pullback:
        if p_str == "0" or p_str == "3":
            assert isinstance(domain.pull(fun_form, 0.5, 0.5, 0.5, kind=p_str, squeeze_out=True), float)
        else:
            assert domain.pull(fun_form, 0.5, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == (3,)

        # markers pullback:
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, markers, kind=p_str, squeeze_out=True).shape == (markers.shape[1],)
        else:
            assert domain.pull(fun_form, markers, kind=p_str, squeeze_out=True).shape == (3, markers.shape[1])

        # eta1-array pullback:
        # logger.info('eta1 array pullback, shape:', domain.pull(fun_form, arr1, .5, .5, p_str).shape)
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, arr1, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == arr1.shape
        else:
            assert domain.pull(fun_form, arr1, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == (3,) + arr1.shape

        # eta2-array pullback:
        # logger.info('eta2 array pullback, shape:', domain.pull(fun_form, .5, arr2, .5, p_str).shape)
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, 0.5, arr2, 0.5, kind=p_str, squeeze_out=True).shape == arr2.shape
        else:
            assert domain.pull(fun_form, 0.5, arr2, 0.5, kind=p_str, squeeze_out=True).shape == (3,) + arr2.shape

        # eta3-array pullback:
        # logger.info('eta3 array pullback, shape:', domain.pull(fun_form, .5, .5, arr3, p_str).shape)
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, 0.5, 0.5, arr3, kind=p_str, squeeze_out=True).shape == arr3.shape
        else:
            assert domain.pull(fun_form, 0.5, 0.5, arr3, kind=p_str, squeeze_out=True).shape == (3,) + arr3.shape

        # eta1-eta2-array pullback:
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, arr1, arr2, 0.5, kind=p_str, squeeze_out=True).shape == arr1.shape + arr2.shape
        else:
            assert (
                domain.pull(fun_form, arr1, arr2, 0.5, kind=p_str, squeeze_out=True).shape
                == (3,) + arr1.shape + arr2.shape
            )

        # eta1-eta3-array pullback:
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, arr1, 0.5, arr3, kind=p_str, squeeze_out=True).shape == arr1.shape + arr3.shape
        else:
            assert (
                domain.pull(fun_form, arr1, 0.5, arr3, kind=p_str, squeeze_out=True).shape
                == (3,) + arr1.shape + arr3.shape
            )

        # eta2-eta3-array pullback:
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, 0.5, arr2, arr3, kind=p_str, squeeze_out=True).shape == arr2.shape + arr3.shape
        else:
            assert (
                domain.pull(fun_form, 0.5, arr2, arr3, kind=p_str, squeeze_out=True).shape
                == (3,) + arr2.shape + arr3.shape
            )

        # eta1-eta2-eta3 array pullback:
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, arr1, arr2, arr3, kind=p_str).shape == arr1.shape + arr2.shape + arr3.shape
        else:
            assert (
                domain.pull(fun_form, arr1, arr2, arr3, kind=p_str).shape == (3,) + arr1.shape + arr2.shape + arr3.shape
            )

        # matrix pullbacks at one point in third direction
        mat12_x, mat12_y = xp.meshgrid(arr1, arr2, indexing="ij")
        mat13_x, mat13_z = xp.meshgrid(arr1, arr3, indexing="ij")
        mat23_y, mat23_z = xp.meshgrid(arr2, arr3, indexing="ij")

        # eta1-eta2 matrix pullback:
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, mat12_x, mat12_y, 0.5, kind=p_str, squeeze_out=True).shape == mat12_x.shape
        else:
            assert (
                domain.pull(fun_form, mat12_x, mat12_y, 0.5, kind=p_str, squeeze_out=True).shape == (3,) + mat12_x.shape
            )

        # eta1-eta3 matrix pullback:
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, mat13_x, 0.5, mat13_z, kind=p_str, squeeze_out=True).shape == mat13_x.shape
        else:
            assert (
                domain.pull(fun_form, mat13_x, 0.5, mat13_z, kind=p_str, squeeze_out=True).shape == (3,) + mat13_x.shape
            )

        # eta2-eta3 matrix pullback:
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, 0.5, mat23_y, mat23_z, kind=p_str, squeeze_out=True).shape == mat23_z.shape
        else:
            assert (
                domain.pull(fun_form, 0.5, mat23_y, mat23_z, kind=p_str, squeeze_out=True).shape == (3,) + mat23_z.shape
            )

        # matrix pullbacks for sparse meshgrid
        mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing="ij", sparse=True)
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (
                mat_x.shape[0],
                mat_y.shape[1],
                mat_z.shape[2],
            )
        else:
            assert domain.pull(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (
                3,
                mat_x.shape[0],
                mat_y.shape[1],
                mat_z.shape[2],
            )

        # matrix pullbacks
        mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing="ij")
        if p_str == "0" or p_str == "3":
            assert domain.pull(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == mat_x.shape
        else:
            assert domain.pull(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (3,) + mat_x.shape


def test_pushforward():
    """Tests pushforward of p-forms."""

    import cunumpy as xp

    from struphy import domains
    from struphy.geometry.base import Domain

    # arrays:
    arr1 = xp.linspace(0.0, 1.0, 4)
    arr2 = xp.linspace(0.0, 1.0, 5)
    arr3 = xp.linspace(0.0, 1.0, 6)
    logger.info("")
    logger.info('Testing "push"...')
    logger.info(f"array shapes: {arr1.shape} {arr2.shape} {arr3.shape}")

    markers = xp.random.rand(6, 13)

    # logical function to push (used as components of forms too):
    def fun(e1, e2, e3):
        return xp.exp(e1) * xp.sin(e2) * xp.cos(e3)

    domain_class = getattr(domains, "Colella")
    domain = domain_class()
    logger.info("")
    logger.info("Domain object set.")

    assert isinstance(domain, Domain)
    logger.info(f"domain's kind_map   : {domain.kind_map}")
    logger.info(f"domain's params : {domain.params}")

    for p_str in domain.dict_transformations["push"]:
        logger.info(f"component: {p_str}")

        if p_str == "0" or p_str == "3":
            fun_form = fun
        else:
            fun_form = [fun, fun, fun]

        # point-wise push:
        if p_str == "0" or p_str == "3":
            assert isinstance(domain.push(fun_form, 0.5, 0.5, 0.5, kind=p_str, squeeze_out=True), float)
        else:
            assert domain.push(fun_form, 0.5, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == (3,)

        # markers push:
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, markers, kind=p_str).shape == (markers.shape[1],)
        else:
            assert domain.push(fun_form, markers, kind=p_str).shape == (3, markers.shape[1])

        # eta1-array push:
        # logger.info('eta1 array push, shape:', domain.push(fun_form, arr1, .5, .5, p_str).shape)
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, arr1, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == arr1.shape
        else:
            assert domain.push(fun_form, arr1, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == (3,) + arr1.shape

        # eta2-array push:
        # logger.info('eta2 array push, shape:', domain.push(fun_form, .5, arr2, .5, p_str).shape)
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, 0.5, arr2, 0.5, kind=p_str, squeeze_out=True).shape == arr2.shape
        else:
            assert domain.push(fun_form, 0.5, arr2, 0.5, kind=p_str, squeeze_out=True).shape == (3,) + arr2.shape

        # eta3-array push:
        # logger.info('eta3 array push, shape:', domain.push(fun_form, .5, .5, arr3, p_str).shape)
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, 0.5, 0.5, arr3, kind=p_str, squeeze_out=True).shape == arr3.shape
        else:
            assert domain.push(fun_form, 0.5, 0.5, arr3, kind=p_str, squeeze_out=True).shape == (3,) + arr3.shape

        # eta1-eta2-array push:
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, arr1, arr2, 0.5, kind=p_str, squeeze_out=True).shape == arr1.shape + arr2.shape
        else:
            assert (
                domain.push(fun_form, arr1, arr2, 0.5, kind=p_str, squeeze_out=True).shape
                == (3,) + arr1.shape + arr2.shape
            )

        # eta1-eta3-array push:
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, arr1, 0.5, arr3, kind=p_str, squeeze_out=True).shape == arr1.shape + arr3.shape
        else:
            assert (
                domain.push(fun_form, arr1, 0.5, arr3, kind=p_str, squeeze_out=True).shape
                == (3,) + arr1.shape + arr3.shape
            )

        # eta2-eta3-array push:
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, 0.5, arr2, arr3, kind=p_str, squeeze_out=True).shape == arr2.shape + arr3.shape
        else:
            assert (
                domain.push(fun_form, 0.5, arr2, arr3, kind=p_str, squeeze_out=True).shape
                == (3,) + arr2.shape + arr3.shape
            )

        # eta1-eta2-eta3 array push:
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, arr1, arr2, arr3, kind=p_str).shape == arr1.shape + arr2.shape + arr3.shape
        else:
            assert (
                domain.push(fun_form, arr1, arr2, arr3, kind=p_str).shape == (3,) + arr1.shape + arr2.shape + arr3.shape
            )

        # matrix pushs at one point in third direction
        mat12_x, mat12_y = xp.meshgrid(arr1, arr2, indexing="ij")
        mat13_x, mat13_z = xp.meshgrid(arr1, arr3, indexing="ij")
        mat23_y, mat23_z = xp.meshgrid(arr2, arr3, indexing="ij")

        # eta1-eta2 matrix push:
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, mat12_x, mat12_y, 0.5, kind=p_str, squeeze_out=True).shape == mat12_x.shape
        else:
            assert (
                domain.push(fun_form, mat12_x, mat12_y, 0.5, kind=p_str, squeeze_out=True).shape == (3,) + mat12_x.shape
            )

        # eta1-eta3 matrix push:
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, mat13_x, 0.5, mat13_z, kind=p_str, squeeze_out=True).shape == mat13_x.shape
        else:
            assert (
                domain.push(fun_form, mat13_x, 0.5, mat13_z, kind=p_str, squeeze_out=True).shape == (3,) + mat13_x.shape
            )

        # eta2-eta3 matrix push:
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, 0.5, mat23_y, mat23_z, kind=p_str, squeeze_out=True).shape == mat23_z.shape
        else:
            assert (
                domain.push(fun_form, 0.5, mat23_y, mat23_z, kind=p_str, squeeze_out=True).shape == (3,) + mat23_z.shape
            )

        # matrix pushs for sparse meshgrid
        mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing="ij", sparse=True)
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (
                mat_x.shape[0],
                mat_y.shape[1],
                mat_z.shape[2],
            )
        else:
            assert domain.push(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (
                3,
                mat_x.shape[0],
                mat_y.shape[1],
                mat_z.shape[2],
            )

        # matrix pushs
        mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing="ij")
        if p_str == "0" or p_str == "3":
            assert domain.push(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == mat_x.shape
        else:
            assert domain.push(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (3,) + mat_x.shape


def test_transform():
    """Tests transformation of p-forms."""

    import cunumpy as xp

    from struphy import domains
    from struphy.geometry.base import Domain

    # arrays:
    arr1 = xp.linspace(0.0, 1.0, 4)
    arr2 = xp.linspace(0.0, 1.0, 5)
    arr3 = xp.linspace(0.0, 1.0, 6)
    logger.info("")
    logger.info('Testing "transform"...')
    logger.info(f"array shapes: {arr1.shape} {arr2.shape} {arr3.shape}")

    markers = xp.random.rand(6, 13)

    # logical function to push (used as components of forms too):
    def fun(e1, e2, e3):
        return xp.exp(e1) * xp.sin(e2) * xp.cos(e3)

    domain_class = getattr(domains, "Colella")
    domain = domain_class()
    logger.info("")
    logger.info("Domain object set.")

    assert isinstance(domain, Domain)
    logger.info(f"domain's kind_map   : {domain.kind_map}")
    logger.info(f"domain's params : {domain.params}")

    for p_str in domain.dict_transformations["tran"]:
        logger.info(f"component: {p_str}")

        if p_str == "0_to_3" or p_str == "3_to_0":
            fun_form = fun
        else:
            fun_form = [fun, fun, fun]

        # point-wise transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert isinstance(domain.transform(fun_form, 0.5, 0.5, 0.5, kind=p_str, squeeze_out=True), float)
        else:
            assert domain.transform(fun_form, 0.5, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == (3,)

        # markers transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert domain.transform(fun_form, markers, kind=p_str).shape == (markers.shape[1],)
        else:
            assert domain.transform(fun_form, markers, kind=p_str).shape == (3, markers.shape[1])

        # eta1-array transform:
        # logger.info('eta1 array transform, shape:', domain.transform(fun_form, arr1, .5, .5, p_str).shape)
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert domain.transform(fun_form, arr1, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == arr1.shape
        else:
            assert domain.transform(fun_form, arr1, 0.5, 0.5, kind=p_str, squeeze_out=True).shape == (3,) + arr1.shape

        # eta2-array transform:
        # logger.info('eta2 array transform, shape:', domain.transform(fun_form, .5, arr2, .5, p_str).shape)
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert domain.transform(fun_form, 0.5, arr2, 0.5, kind=p_str, squeeze_out=True).shape == arr2.shape
        else:
            assert domain.transform(fun_form, 0.5, arr2, 0.5, kind=p_str, squeeze_out=True).shape == (3,) + arr2.shape

        # eta3-array transform:
        # logger.info('eta3 array transform, shape:', domain.transform(fun_form, .5, .5, arr3, p_str).shape)
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert domain.transform(fun_form, 0.5, 0.5, arr3, kind=p_str, squeeze_out=True).shape == arr3.shape
        else:
            assert domain.transform(fun_form, 0.5, 0.5, arr3, kind=p_str, squeeze_out=True).shape == (3,) + arr3.shape

        # eta1-eta2-array transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert (
                domain.transform(fun_form, arr1, arr2, 0.5, kind=p_str, squeeze_out=True).shape
                == arr1.shape + arr2.shape
            )
        else:
            assert (
                domain.transform(fun_form, arr1, arr2, 0.5, kind=p_str, squeeze_out=True).shape
                == (3,) + arr1.shape + arr2.shape
            )

        # eta1-eta3-array transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert (
                domain.transform(fun_form, arr1, 0.5, arr3, kind=p_str, squeeze_out=True).shape
                == arr1.shape + arr3.shape
            )
        else:
            assert (
                domain.transform(fun_form, arr1, 0.5, arr3, kind=p_str, squeeze_out=True).shape
                == (3,) + arr1.shape + arr3.shape
            )

        # eta2-eta3-array transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert (
                domain.transform(fun_form, 0.5, arr2, arr3, kind=p_str, squeeze_out=True).shape
                == arr2.shape + arr3.shape
            )
        else:
            assert (
                domain.transform(fun_form, 0.5, arr2, arr3, kind=p_str, squeeze_out=True).shape
                == (3,) + arr2.shape + arr3.shape
            )

        # eta1-eta2-eta3 array transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert (
                domain.transform(fun_form, arr1, arr2, arr3, kind=p_str).shape == arr1.shape + arr2.shape + arr3.shape
            )
        else:
            assert (
                domain.transform(fun_form, arr1, arr2, arr3, kind=p_str).shape
                == (3,) + arr1.shape + arr2.shape + arr3.shape
            )

        # matrix transforms at one point in third direction
        mat12_x, mat12_y = xp.meshgrid(arr1, arr2, indexing="ij")
        mat13_x, mat13_z = xp.meshgrid(arr1, arr3, indexing="ij")
        mat23_y, mat23_z = xp.meshgrid(arr2, arr3, indexing="ij")

        # eta1-eta2 matrix transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert (
                domain.transform(fun_form, mat12_x, mat12_y, 0.5, kind=p_str, squeeze_out=True).shape == mat12_x.shape
            )
        else:
            assert (
                domain.transform(fun_form, mat12_x, mat12_y, 0.5, kind=p_str, squeeze_out=True).shape
                == (3,) + mat12_x.shape
            )

        # eta1-eta3 matrix transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert (
                domain.transform(fun_form, mat13_x, 0.5, mat13_z, kind=p_str, squeeze_out=True).shape == mat13_x.shape
            )
        else:
            assert (
                domain.transform(fun_form, mat13_x, 0.5, mat13_z, kind=p_str, squeeze_out=True).shape
                == (3,) + mat13_x.shape
            )

        # eta2-eta3 matrix transform:
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert (
                domain.transform(fun_form, 0.5, mat23_y, mat23_z, kind=p_str, squeeze_out=True).shape == mat23_z.shape
            )
        else:
            assert (
                domain.transform(fun_form, 0.5, mat23_y, mat23_z, kind=p_str, squeeze_out=True).shape
                == (3,) + mat23_z.shape
            )

        # matrix transforms for sparse meshgrid
        mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing="ij", sparse=True)
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert domain.transform(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (
                mat_x.shape[0],
                mat_y.shape[1],
                mat_z.shape[2],
            )
        else:
            assert domain.transform(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (
                3,
                mat_x.shape[0],
                mat_y.shape[1],
                mat_z.shape[2],
            )

        # matrix transforms
        mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing="ij")
        if p_str == "0_to_3" or p_str == "3_to_0":
            assert domain.transform(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == mat_x.shape
        else:
            assert domain.transform(fun_form, mat_x, mat_y, mat_z, kind=p_str).shape == (3,) + mat_x.shape


@pytest.mark.parametrize("poc", [1, 2, 4])
def test_hollow_cyl_df_finite_difference(poc):
    """Compares the HollowCylinder Jacobian kernel with central finite differences of the mapping kernel."""

    import numpy as np

    from struphy.geometry.domains.hollow_cylinder.hollow_cylinder_kernels import hollow_cyl, hollow_cyl_df

    a1, a2, lz = 0.2, 1.0, 4.0
    h = 1e-6
    rng = np.random.default_rng(0)

    for _ in range(10):
        eta = rng.random(3)

        df = np.zeros((3, 3))
        hollow_cyl_df(eta[0], eta[1], a1, a2, lz, float(poc), df)

        df_fd = np.zeros((3, 3))
        for j in range(3):
            f_p, f_m = np.zeros(3), np.zeros(3)
            eta_p, eta_m = eta.copy(), eta.copy()
            eta_p[j] += h
            eta_m[j] -= h
            hollow_cyl(*eta_p, a1, a2, lz, float(poc), f_p)
            hollow_cyl(*eta_m, a1, a2, lz, float(poc), f_m)
            df_fd[:, j] = (f_p - f_m) / (2 * h)

        assert np.allclose(df, df_fd, atol=1e-7)


# def test_transform():
#    """ Tests transformation of p-forms.
#    """
#
#    from struphy import domains
#    import cunumpy as xp
#
#    # arrays:
#    arr1 = xp.linspace(0., 1., 4)
#    arr2 = xp.linspace(0., 1., 5)
#    arr3 = xp.linspace(0., 1., 6)
#    logger.info("")
#    logger.info('Testing "transform"...')
#    logger.info('array shapes:', arr1.shape, arr2.shape, arr3.shape)
#
#    # logical function to tranform (used as components of forms too):
#    fun = lambda eta1, eta2, eta3: xp.exp(eta1)*xp.sin(eta2)*xp.cos(eta3)
#
#    domain_class = getattr(domains, 'Colella')
#    domain = domain_class()
#    logger.info("")
#    logger.info('Domain object set.')
#
#    logger.info('domain\'s kind_map   :', domain.kind_map)
#    logger.info('domain\'s params :', domain.params)
#
#    for p_str in domain.keys_transform:
#
#        logger.info('component:', p_str)
#
#        if p_str == '0_to_3' or p_str == '3_to_0':
#            fun_form = fun
#        else:
#            fun_form = [fun, fun, fun]
#
#        # point-wise transformation:
#        assert isinstance(domain.transform(fun_form, .5, .5, .5, p_str), float)
#        #logger.info('pointwise transformation, size:', domain.transform(fun_form, .5, .5, .5, p_str).size)
#
#        # flat transformation:
#        #assert domain.transform(fun_form, arr1, arr2[:-1], arr3[:-2], p_str, flat_eval=True).shape == arr1.shape
#        #assert domain.transform(fun_form, arr1, arr2[:-1], arr3[:-2], p_str, flat_eval=True).shape == arr1.shape
#        #assert domain.transform(fun_form, arr1, arr2[:-1], arr3[:-2], p_str, flat_eval=True).shape == arr1.shape
#
#        # eta1-array transformation:
#        #logger.info('eta1 array transformation, shape:', domain.transform(fun_form, arr1, .5, .5, p_str).shape)
#        assert domain.transform(fun_form, arr1, .5, .5, p_str).shape == arr1.shape
#        # eta2-array transformation:
#        #logger.info('eta2 array transformation, shape:', domain.transform(fun_form, .5, arr2, .5, p_str).shape)
#        assert domain.transform(fun_form, .5, arr2, .5, p_str).shape == arr2.shape
#        # eta3-array transformation:
#        #logger.info('eta3 array transformation, shape:', domain.transform(fun_form, .5, .5, arr3, p_str).shape)
#        assert domain.transform(fun_form, .5, .5, arr3, p_str).shape == arr3.shape
#
#        # eta1-eta2-array transformation:
#        a = domain.transform(fun_form, arr1, arr2, .5, p_str)
#        #logger.info('eta1-eta2 array transformation, shape:', a.shape)
#        assert a.shape[0] == arr1.size and a.shape[1] == arr2.size
#        # eta1-eta3-array transformation:
#        a = domain.transform(fun_form, arr1, .5, arr3, p_str)
#        #logger.info('eta1-eta3 array transformation, shape:', a.shape)
#        assert a.shape[0] == arr1.size and a.shape[1] == arr3.size
#        # eta2-eta3-array transformation:
#        a = domain.transform(fun_form, .5, arr2, arr3, p_str)
#        #logger.info('eta2-eta3 array transformation, shape:', a.shape)
#        assert a.shape[0] == arr2.size and a.shape[1] == arr3.size
#
#        # eta1-eta2-eta3 array transformation:
#        a = domain.transform(fun_form, arr1, arr2, arr3, p_str)
#        #logger.info('eta1-eta2-eta3-array transformation, shape:', a.shape)
#        assert a.shape[0] == arr1.size and a.shape[1] == arr2.size and a.shape[2] == arr3.size
#
#        # matrix transformation at one point in third direction
#        mat12_x, mat12_y = xp.meshgrid(arr1, arr2, indexing='ij')
#        mat13_x, mat13_z = xp.meshgrid(arr1, arr3, indexing='ij')
#        mat23_y, mat23_z = xp.meshgrid(arr2, arr3, indexing='ij')
#
#        # eta1-eta2 matrix transformation:
#        a = domain.transform(fun_form, mat12_x, mat12_y, .5, p_str)
#        #logger.info('eta1-eta2 matrix transformation, shape:', a.shape)
#        assert a.shape == mat12_x.shape
#        # eta1-eta3 matrix transformation:
#        a = domain.transform(fun_form, mat13_x, .5, mat13_z, p_str)
#        #logger.info('eta1-eta3 matrix transformation, shape:', a.shape)
#        assert a.shape == mat13_x.shape
#        # eta2-eta3 matrix transformation:
#        a = domain.transform(fun_form, .5, mat23_y, mat23_z, p_str)
#        #logger.info('eta2-eta3 matrix transformation, shape:', a.shape)
#        assert a.shape == mat23_y.shape
#
#        # matrix transformation for sparse meshgrid
#        mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing='ij', sparse=True)
#        a = domain.transform(fun_form, mat_x, mat_y, mat_z, p_str)
#        #logger.info('sparse meshgrid matrix transformation, shape:', a.shape)
#        assert a.shape[0] == mat_x.shape[0] and a.shape[1] == mat_y.shape[1] and a.shape[2] == mat_z.shape[2]
#
#        # matrix transformation
#        mat_x, mat_y, mat_z = xp.meshgrid(arr1, arr2, arr3, indexing='ij')
#        a = domain.transform(fun_form, mat_x, mat_y, mat_z, p_str)
#        #logger.info('matrix transformation, shape:', a.shape)
#        assert a.shape == mat_x.shape


requires_cupy = pytest.mark.skipif(not cunumpy.cupy_available(), reason="CuPy/GPU not available")


def test_args_domain_selects_backend():
    """The argument object is the pyccel class on the NumPy backend and keeps it when the backend changes."""
    from struphy import domains
    from struphy.kernel_arguments.pusher_args_kernels import DomainArguments

    with cunumpy.use_backend("numpy"):
        domain = domains.Cuboid()
        args = domain.args_domain
        assert type(args) is DomainArguments
    if cunumpy.cupy_available():
        with cunumpy.use_backend("cupy"):
            assert domain.args_domain is args


@requires_cupy
def test_args_domain_backend_is_fixed_at_creation():
    """Changing the active backend does not change a domain's argument object."""
    from struphy import domains
    from struphy.kernel_arguments.pusher_args_cuda import CudaDomainArguments

    with cunumpy.use_backend("cupy"):
        domain = domains.Cuboid()
        cuda_args = domain.args_domain
        assert type(cuda_args) is CudaDomainArguments
    with cunumpy.use_backend("numpy"):
        args = domain.args_domain
        assert args is cuda_args


# Mappings checked on the CuPy backend: analytic ones and every spline mapping (kind_map 0-2) except GVECunit and
# Spline(), whose default needs GVEC (not tested here, like the other GVEC tests).
CUDA_DOMAIN_MAPPINGS = ["Cuboid", "HollowTorus", "Colella", "IGAPolarCylinder", "IGAPolarTorus", "Tokamak", "DESCunit"]
VIEW_FIELDS = ("t1", "t2", "t3", "ind1", "ind2", "ind3", "cx", "cy", "cz")


def check_cuda_args_domain(mapping):
    """Create ``mapping`` on the CuPy backend and check its CUDA domain arguments against the pyccel ones.

    The CUDA arguments reference the domain's device arrays, and the struct holds their device addresses (and,
    for the array views ``t1``, ..., ``cz``, their shapes and strides). Runs with the real CuPy on a GPU and with
    cunumpy's fake CuPy (``CUNUMPY_FAKE_CUPY=1``) without one.
    """
    import numpy as np

    from struphy import domains
    from struphy.kernel_arguments.pusher_args_cuda import CudaDomainArguments

    with cunumpy.use_backend("numpy"):
        host = getattr(domains, mapping)().args_domain
    with cunumpy.use_backend("cupy"):
        domain = getattr(domains, mapping)()
        args = domain.args_domain
        assert type(args) is CudaDomainArguments
        assert domain.args_domain is args  # built once

        assert args.kind_map == domain.kind_map == host.kind_map
        # no copies of arrays that already have the right dtype and layout
        assert args.t1 is domain.T[0] and args.ind3 is domain.indN[2]

        # the struct holds the device addresses of these arrays
        (struct,) = args.__cuda_args__()
        assert struct["kind_map"] == domain.kind_map
        for name in ("params", "degree", *VIEW_FIELDS):
            dev = getattr(args, name)
            ref = np.asarray(getattr(host, name))
            if name in VIEW_FIELDS:
                view = struct[name]
                assert view["data"] == dev.data.ptr, name
                assert tuple(view["shape"]) == dev.shape == ref.shape, name
                assert tuple(view["strides"]) == tuple(s // dev.itemsize for s in dev.strides), name
            else:
                assert struct[name] == dev.data.ptr, name
            assert np.allclose(cunumpy.to_numpy(dev), ref, rtol=1e-13, atol=1e-13), name


@requires_cupy
@pytest.mark.parametrize("mapping", CUDA_DOMAIN_MAPPINGS)
def test_cuda_args_domain(mapping):
    """The CUDA domain arguments reference the domain's device arrays and match the pyccel arguments."""
    check_cuda_args_domain(mapping)


def _cupy_installed():
    try:
        return importlib.util.find_spec("cupy") is not None
    except ValueError:  # cunumpy's fake CuPy has no module spec
        return False


# environment variables through which an MPI launcher (Open MPI, MPICH/Hydra, Intel MPI, Slurm) hands a process
# its place in the job
MPI_LAUNCHER_PREFIXES = ("OMPI_", "PMIX_", "PMI_", "HYDRA_", "MPIR_", "I_MPI_", "SLURM_")


def serial_child_env(**extra):
    """Environment for a child Python process started from a test: serial, outside the MPI job.

    Under ``mpirun`` the child would otherwise inherit the launcher's variables, join the parent's MPI job when it
    imports struphy, and corrupt the parent's later collectives (a segfault in the next ``Alltoallv``).
    """
    env = {name: value for name, value in os.environ.items() if not name.startswith(MPI_LAUNCHER_PREFIXES)}
    env.update(CUNUMPY_MPI="0", MAYBEMPI="0", **extra)
    return env


def run_fake_cupy_child(code: str):
    """Run ``code`` in a serial child Python process on cunumpy's fake CuPy and fail the test if the child fails.

    The check is serial, so under ``mpirun`` only rank 0 starts the child; the other ranks skip. Before, every rank
    started the same child at the same time, and on CI the GVEC case crashed (SIGILL) in one of the two concurrent
    children with no output. The child runs with ``faulthandler`` (a crash prints the Python traceback) and one OpenMP
    thread, and a failure reports the signal or exit code and the end of both output streams (GVEC writes its Fortran
    messages to stdout).
    """
    from maybempi import MPI

    if MPI.COMM_WORLD.Get_rank() != 0:
        pytest.skip("serial check, runs on MPI rank 0")
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        env=serial_child_env(CUNUMPY_FAKE_CUPY="1", OMP_NUM_THREADS="1"),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        rc = result.returncode
        how = f"signal {signal.Signals(-rc).name}" if rc < 0 else f"exit code {rc}"
        pytest.fail(
            f"child process failed with {how}\n"
            f"--- stdout (end) ---\n{result.stdout[-2000:]}\n--- stderr (end) ---\n{result.stderr[-4000:]}",
        )


@pytest.mark.skipif(_cupy_installed(), reason="the fake CuPy cannot replace an installed CuPy")
@pytest.mark.parametrize("mapping", CUDA_DOMAIN_MAPPINGS)
def test_cuda_args_domain_fake_cupy(mapping):
    """Without a GPU: :func:`check_cuda_args_domain` with cunumpy's fake CuPy, which rejects host/device mixing.

    Runs in a subprocess because the fake CuPy must be installed before cunumpy is imported.
    """
    code = f"from struphy.geometry.tests.test_domain import check_cuda_args_domain; check_cuda_args_domain({mapping!r})"
    run_fake_cupy_child(code)


@requires_cupy
@pytest.mark.parametrize("mapping", ["Cuboid", "Colella", "IGAPolarCylinder"])
def test_domain_deepcopy_and_pickle_on_cupy(mapping):
    """Deepcopy and unpickling on the CuPy backend rebuild the CUDA arguments."""
    from struphy import domains

    with cunumpy.use_backend("cupy"):
        domain = getattr(domains, mapping)()
        cuda_args = domain.args_domain

        for other in (copy.deepcopy(domain), pickle.loads(pickle.dumps(domain, protocol=pickle.HIGHEST_PROTOCOL))):
            assert other.args_domain.kind_map == domain.args_domain.kind_map
            assert (other.args_domain.params == domain.args_domain.params).all()
            other_cuda = other.args_domain
            assert other_cuda is not cuda_args
            assert other_cuda.t1 is other.T[0]
            assert other_cuda.__cuda_args__()[0]["t1"]["data"] == other.T[0].data.ptr
            assert other_cuda.__cuda_args__()[0]["cx"]["data"] == other_cuda.cx.data.ptr
            assert (other_cuda.cx == cuda_args.cx).all()


@pytest.mark.mpi_skip
def test_domain_subpackages_visible_to_type_checkers():
    """Each domain sub-package resolves its class lazily through ``__getattr__`` (to avoid a circular import with the
    kernels), which IDEs (Pylance) and type checkers do not follow: it must also import the class under
    ``TYPE_CHECKING``, otherwise e.g. ``domains.Cuboid`` is unknown to them."""
    import ast

    from struphy.geometry import domains

    root = os.path.dirname(domains.__file__)
    for name in sorted(os.listdir(root)):
        init = os.path.join(root, name, "__init__.py")
        if not os.path.isfile(init):
            continue
        with open(init) as f:
            tree = ast.parse(f.read())
        exported = set()
        checked = set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in node.targets):
                exported |= set(ast.literal_eval(node.value))
            if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
                checked |= {alias.asname or alias.name for imp in node.body for alias in getattr(imp, "names", [])}
        assert exported <= checked, f"{name}/__init__.py: {exported - checked} not imported under TYPE_CHECKING"


@pytest.mark.mpi_skip
def test_transform_norm_kinds_are_deprecated():
    """The transformation kinds with the former name "norm" of the unit basis ("1_to_norm", "norm_to_v", ...) give
    those of "unit", with a DeprecationWarning."""
    import numpy as np

    from struphy.geometry import domains

    domain = domains.Colella(alpha=0.2)
    etas = (np.linspace(0.1, 0.9, 4), np.linspace(0.2, 0.8, 3), 0.5)

    def fun(e1, e2, e3):
        return [1.0 + e1, 2.0 - e2, 0.5 + e1 * e3]

    for old, new in (("1_to_norm", "1_to_unit"), ("norm_to_v", "unit_to_v")):
        with pytest.warns(DeprecationWarning, match='"norm" is deprecated, use "unit"'):
            values = domain.transform(fun, *etas, kind=old)
        np.testing.assert_allclose(values, domain.transform(fun, *etas, kind=new))


if __name__ == "__main__":
    # test_prepare_arg()
    test_evaluation_mappings("DESCunit")
    # test_pullback()
    # test_pushforward()
    # test_transform()
