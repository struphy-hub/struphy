"""The logical surfaces of the physical planes in struphy.post_processing.slices."""

import numpy as np
import pytest

from struphy import domains
from struphy.post_processing.slices import (
    Plane,
    color_limits,
    evaluate_plane,
    physical_planes,
    plot_line_profiles,
    plot_plane,
    rotate,
)

DOMAINS = [
    domains.Cuboid(r1=2.0, l2=-1.0, r2=1.0, r3=4.0),
    domains.Colella(Lx=2.0, Ly=3.0, alpha=0.1, Lz=4.0),
    domains.Orthogonal(Lx=2.0, Ly=3.0, alpha=0.1, Lz=4.0),
    domains.HollowCylinder(a1=0.1, a2=1.0, Lz=4.0),
    domains.IGAPolarCylinder(num_elements=(8, 9), degree=(3, 3), a=1.0, Lz=4.0),
    domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, tor_period=1),
    domains.IGAPolarTorus(num_elements=(8, 9), degree=(3, 3), a=1.0, R0=3.0, tor_period=1),
    domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, tor_period=6),
    domains.IGAPolarTorus(num_elements=(8, 9), degree=(3, 3), a=1.0, R0=3.0, tor_period=3),
]


def surface(domain, plane, i, n=7):
    """Cartesian coordinates of the i-th logical surface of ``plane``, rotated into place."""
    etas = {e: np.linspace(0.0, 1.0, n) for e in ("eta1", "eta2", "eta3")}
    etas[plane.cut] = np.array([plane.values[i]])
    x, y, z = (np.asarray(c) for c in domain(etas["eta1"], etas["eta2"], etas["eta3"]))
    if plane.rotations is not None:
        x, y = rotate(x, y, plane.rotations[i])
    return {"x": x, "y": y, "z": z}


@pytest.mark.mpi_skip
@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: f"{type(d).__name__}-{d.params.get('tor_period', 1)}")
@pytest.mark.parametrize("phi", [np.pi, 0.5])
def test_planes_lie_in_their_physical_plane(domain, phi):
    planes = physical_planes(domain, phi=phi, all_planes=True)
    # the spline mappings only approximate the poloidal angle 2 pi eta2
    tol = 1e-2 if type(domain).__name__.startswith("IGAPolar") else 1e-12
    for name, plane in planes.items():
        for i in range(len(plane.values)):
            xyz = surface(domain, plane, i)
            if name == "rz":
                # the half plane at the angle phi: (x, y) points in the direction (cos phi, sin phi)
                normal = -np.sin(phi) * xyz["x"] + np.cos(phi) * xyz["y"]
                along = np.cos(phi) * xyz["x"] + np.sin(phi) * xyz["y"]
                assert np.max(np.abs(normal)) < tol * np.max(np.abs(along))
                assert np.all(along >= -tol)
            else:
                # the coordinate that is not on an axis of the plot is constant
                (const,) = {"x", "y", "z"} - {plane.hlabel, plane.vlabel}
                spread = np.ptp(xyz[const])
                assert spread < tol * max(np.ptp(xyz[c]) for c in "xyz")


@pytest.mark.mpi_skip
def test_cuboid_has_no_poloidal_plane():
    assert set(physical_planes(DOMAINS[0])) == {"xy", "xz", "yz"}


@pytest.mark.mpi_skip
def test_tori_have_two_planes_by_default():
    torus = domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, tor_period=6)
    assert set(physical_planes(torus)) == {"xy", "rz"}
    assert set(physical_planes(torus, all_planes=True)) == {"xy", "xz", "yz", "rz"}
    # other domains keep all their planes
    assert set(physical_planes(DOMAINS[3])) == {"xy", "xz", "yz", "rz"}


@pytest.mark.mpi_skip
def test_other_domains_have_logical_mid_planes():
    # an elliptic cylinder: the logical mid-surfaces, the surface eta3 = 0.5 is the plane z = const
    domain = domains.PoweredEllipticCylinder()
    planes = physical_planes(domain)
    assert set(planes) == {"eta2", "eta3"}
    assert set(physical_planes(domain, all_planes=True)) == {"eta1", "eta2", "eta3"}
    assert (planes["eta3"].hlabel, planes["eta3"].vlabel) == ("x", "y")
    assert all(plane.values == (0.5,) and plane.cut == key for key, plane in planes.items())


@pytest.mark.mpi_skip
def test_other_tori_have_a_poloidal_plane():
    """The fallback for tori (e.g. Tokamak) is the poloidal plane eta3 = 0.5 in R and z, here checked on a torus with
    tor_period = 4 (where a Cartesian projection would squeeze it by cos 45 degrees)."""
    from struphy.post_processing.slices import logical_mid_planes

    domain = domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, tor_period=4)
    (plane,) = logical_mid_planes(domain).values()
    assert (plane.hlabel, plane.vlabel, plane.cut, plane.values) == ("R", "z", "eta3", (0.5,))
    xyz = surface(domain, plane, 0)
    # the surface is a half plane through the vertical axis: R spans the minor diameter
    radius = np.hypot(xyz["x"], xyz["y"])
    assert np.isclose(np.ptp(radius), 2.0)
    assert np.isclose(np.max(np.hypot(radius - 4.0, xyz["z"])), 1.0)


@pytest.mark.mpi_skip
@pytest.mark.parametrize(
    "domain",
    [domains.HollowCylinder(poc=2), domains.HollowTorus(tor_period=1, pol_period=2)],
    ids=["poc", "pol_period"],
)
def test_partial_poloidal_angles_raise(domain):
    with pytest.raises(ValueError):
        physical_planes(domain)


class FakeOutput:
    """Stands in for Output in evaluate_plane: a field that is a function of the Cartesian coordinates of
    ``domain``, given on the requested logical grid (in every representation; the requested one is recorded in
    ``representation``)."""

    def __init__(self, domain, fun, form="v"):
        self.domain, self.fun, self.form = domain, fun, form
        self.representation = None

    def field_form(self, name):
        return self.form

    def evaluate(self, name, t=None, representation=None, **etas):
        import xarray as xr

        self.representation = representation
        grids = [np.atleast_1d(np.asarray(etas[e], dtype=float)) for e in ("eta1", "eta2", "eta3")]
        x, y, z = (np.asarray(c) for c in self.domain(*grids))
        coords = {e: g for e, g in zip(("eta1", "eta2", "eta3"), grids)}
        dims = ("eta1", "eta2", "eta3")
        coords.update({c: (dims, v) for c, v in zip(("X", "Y", "Z"), (x, y, z))})
        values = self.fun(x, y, z)
        if isinstance(values, tuple):  # a vector field
            return xr.DataArray(np.stack(values), dims=("component",) + dims, coords=coords)
        return xr.DataArray(values, dims=dims, coords=coords)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("name", ["xy", "xz", "yz", "rz"])
def test_torus_sector_gives_the_full_torus_planes(name):
    """A field with the toroidal period of the sector (here 6 phi) gives the same planes on a sixth of the torus as
    on the full torus: the sector planes are rotated into place, and the plane z = 0 is repeated around the axis."""

    def fun(x, y, z):
        return np.cos(6 * np.arctan2(y, x)) * (1 + z) + np.hypot(x, y)

    def exact(e1, e2, e3, x, y, z):
        return fun(x, y, z)

    for n in (1, 6):
        domain = domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, tor_period=n)
        plane = physical_planes(domain, phi=2.0, all_planes=True)[name]
        num, exact_values, coords = evaluate_plane(FakeOutput(domain, fun), domain, "f", 0, exact, plane, 25)
        # the values follow the rotated coordinates, so they equal the field at those points
        assert np.allclose(num, exact_values)
        if name == "xy":
            # the copies cover the whole angle around the axis
            angles = np.arctan2(coords["y"], coords["x"])
            assert np.ptp(angles) > 1.9 * np.pi
            # and continue each other along eta3: no jumps between neighbouring points
            steps = np.hypot(np.diff(coords["x"], axis=2), np.diff(coords["y"], axis=2))
            assert np.max(steps) < 2 * np.pi * 5.0 / 25 * 1.5
        else:
            # the same physical plane as on the full torus
            full_domain = domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, tor_period=1)
            full = physical_planes(full_domain, phi=2.0, all_planes=True)[name]
            full_coords = evaluate_plane(FakeOutput(full_domain, fun), full_domain, "f", 0, exact, full, 25)[2]
            assert len(plane.values) == len(full.values)
            for c in (plane.hlabel, plane.vlabel):
                assert np.allclose(np.sort(coords[c].ravel()), np.sort(full_coords[c].ravel()))


@pytest.mark.mpi_skip
def test_plane_without_exact_solution_has_one_panel():
    plane = Plane("x", "y", "z at the center", "eta3", (0.5,))
    grid = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), [0.5], indexing="ij")
    coords = {"x": grid[0], "y": grid[1], "z": grid[2]}
    fig = plot_plane(grid[0] + grid[1], None, coords, plane, "f")
    assert len(fig.axes) == 2  # one panel and its colorbar
    fig = plot_plane(grid[0] + grid[1], grid[0], coords, plane, "f")
    assert len(fig.axes) == 4


@pytest.mark.mpi_skip
@pytest.mark.parametrize("name", ["xy", "xz", "yz", "rz"])
def test_cartesian_components_are_rotated_with_the_torus_sector(name):
    """Cartesian components of a field that turns with the torus (here (-y, x, z)) are rotated with the sector:
    they equal the field at the rotated points. They are requested from Output.evaluate as
    representation="physical", which the fake output returns directly."""

    def fun(x, y, z):
        return (-y, x, z)

    domain = domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, tor_period=6)
    plane = physical_planes(domain, phi=2.0, all_planes=True)[name]
    out = FakeOutput(domain, fun)
    num, exact_values, coords = evaluate_plane(out, domain, "f", 0, None, plane, 13, kind="physical", components=True)
    assert out.representation == "physical"
    assert exact_values is None
    assert num.shape[0] == 3
    assert np.allclose(num, np.stack(fun(coords["x"], coords["y"], coords["z"])))


@pytest.mark.mpi_skip
def test_logical_components_are_repeated_around_the_torus():
    def fun(x, y, z):
        return (x, 2 * y, 3 * z)

    domain = domains.HollowTorus(a1=0.1, a2=1.0, R0=4.0, tor_period=6)
    plane = physical_planes(domain)["xy"]
    out = FakeOutput(domain, fun)
    num, _, coords = evaluate_plane(out, domain, "f", 0, None, plane, 13, kind="2", components=True)
    assert out.representation == "2"
    # the logical components do not change with the copies of the sector
    assert num.shape == (3,) + coords["x"].shape
    n = num.shape[-1] // 6
    assert np.allclose(num[..., :n], num[..., n : 2 * n])


@pytest.mark.mpi_skip
def test_component_figures(monkeypatch):
    from struphy.post_processing import slices

    def fun(x, y, z):
        return (x, y, z)

    domain = domains.Cuboid(r1=2.0, l2=-1.0, r2=1.0, r3=4.0)
    out = FakeOutput(domain, fun)
    figs = slices.plot_physical_slices(out, domain, (4, 4, 4), [("u", "U", "f", 0, None, "2")], components=True)
    assert set(figs) == {f"u{k}_slices_{plane}" for k in (1, 2, 3) for plane in ("xy", "xz", "yz")}
    assert "component 1 (2-form)" in figs["u1_slices_xy"].axes[0].get_title()


class FakeTimeOutput:
    """A field on a Cuboid with saved time steps t = 0, 1, 2: phi = (1 + t) x, E = (1 + t) (x, 2, 3)."""

    def __init__(self, domain):
        self.domain = domain

    def field_form(self, name):
        return "v"

    def evaluate(self, name, t=None, representation=None, eta1=None, eta2=None, eta3=None):
        import xarray as xr

        e1 = np.asarray(eta1, dtype=float)
        x, y, z = (np.asarray(c).reshape(-1) for c in self.domain(e1, np.array([eta2]), np.array([eta3])))
        times = np.asarray(t, dtype=float)
        coords = {"t": times, "eta1": e1, "X": ("eta1", x)}
        if name == "phi":
            return xr.DataArray((1 + times)[:, None] * x[None], dims=("t", "eta1"), coords=coords)
        comps = np.stack([x, 2 + 0 * x, 3 + 0 * x])
        if representation == "physical":
            # as Output.evaluate: the push-forward of the "v" components to Cartesian ones
            grids = (e1, np.array([eta2]), np.array([eta3]))
            pushed = self.domain.push([c[:, None, None] for c in comps], *grids, kind="v")
            comps = np.stack([np.asarray(c).reshape(-1) for c in pushed])
        values = (1 + times)[:, None, None] * comps[None]
        return xr.DataArray(values, dims=("t", "component", "eta1"), coords=coords)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("kind", [None, "v", "physical"])
def test_line_profiles(kind):
    domain = domains.Cuboid(r1=2.0)
    out = FakeTimeOutput(domain)
    name = "phi" if kind is None else "e"
    fig = plot_line_profiles(out, domain, name, name, [0, 1, 2], kind=kind, n_pts=11)
    axes = fig.axes
    assert len(axes) == (1 if kind is None else 3)
    # one curve per time step, against x in [0, 2]
    lines = axes[0].lines
    assert len(lines) == 3
    assert np.allclose(lines[0].get_xdata(), np.linspace(0, 2, 11))
    # the first component at t = 2: 3 x (for the vector field "v" on a Cuboid, the push-forward is the identity
    # times the stretching 2: 3 * 2 x)
    expected = 3 * lines[2].get_xdata() * (2 if kind == "physical" else 1)
    assert np.allclose(lines[2].get_ydata(), expected)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("value", [0.0, 2.5])
def test_constant_field_has_one_color_scale(value):
    """A plane made of two surfaces (as the x-y plane of a torus) with a constant field (e.g. a perturbation that is
    zero at t = 0): all surfaces and the colorbar share one non-degenerate color scale, so the constant field has one
    color (the middle of the map), not a jump between the surfaces."""
    from matplotlib.collections import QuadMesh

    plane = Plane("x", "y", "z = 0", "eta2", (0.25, 0.75))
    grid = np.meshgrid(np.linspace(0, 1, 5), [0.25, 0.75], np.linspace(0, 1, 7), indexing="ij")
    coords = {"x": grid[0] + 2 * grid[1], "y": grid[2], "z": 0 * grid[0]}
    data = np.full(grid[0].shape, value)
    fig = plot_plane(data, None, coords, plane, "B")
    meshes = [c for c in fig.axes[0].collections if isinstance(c, QuadMesh)]
    assert len(meshes) == 2
    assert len({id(m.norm) for m in meshes}) == 1
    norm = meshes[0].norm
    assert norm.vmin < norm.vmax
    assert norm(value) == pytest.approx(0.5)
    # the colorbar has the same scale
    assert fig.axes[1].get_ylim() == pytest.approx((norm.vmin, norm.vmax))
    # with an exact solution equal to the data: the error panel (zero) also has one non-degenerate scale
    fig = plot_plane(data, data, coords, plane, "B")
    errors = [c for c in fig.axes[2].collections if isinstance(c, QuadMesh)]
    assert len({id(m.norm) for m in errors}) == 1
    assert errors[0].norm.vmin < errors[0].norm.vmax


@pytest.mark.mpi_skip
def test_color_limits():
    """The range of the data (NaN ignored); widened for constant data and without finite data."""
    assert color_limits(np.array([1.0, np.nan, 3.0])) == (1.0, 3.0)
    assert color_limits(np.array([0.0, 0.0])) == (-1.0, 1.0)
    assert color_limits(np.array([-2.0, -2.0])) == (-4.0, 0.0)
    assert color_limits(np.array([np.nan])) == (-1.0, 1.0)
    # infinite values are left out (they get the over/under color)
    assert color_limits(np.array([1.0, np.inf, 2.0, -np.inf])) == (1.0, 2.0)
