import inspect
import logging
from copy import deepcopy

import pytest

logger = logging.getLogger("struphy")


# @pytest.mark.parametrize('combine_comps', [('f0', 'f1'), ('f0', 'f3'), ('f1', 'f2'), ('fvec', 'f3'), ('f1', 'fvec', 'f0')])
@pytest.mark.parametrize("num_elements", [[16, 16, 16]])
@pytest.mark.parametrize("degree", [[2, 3, 4]])
@pytest.mark.parametrize("bcs", [(("free", "free"), None, None)])
@pytest.mark.parametrize(
    "mapping",
    [
        ["Cuboid", {"l1": 0.0, "r1": 4.0, "l2": 0.0, "r2": 5.0, "l3": 0.0, "r3": 6.0}],
        ["Colella", {"Lx": 4.0, "Ly": 5.0, "alpha": 0.07, "Lz": 6.0}],
        ["HollowCylinder", {"a1": 0.1}],
        ["HollowTorus", {"tor_period": 1}],
    ],
)
def test_init_modes(num_elements, degree, bcs, mapping, combine_comps=None, do_plot=False):
    """Test the initialization Field.initialize_coeffs with all "Modes" classes in perturbations.py."""

    import cunumpy as xp
    from matplotlib import pyplot as plt
    from maybempi import MPI

    from struphy import domains, perturbations
    from struphy.feec.psydac_derham import Derham
    from struphy.geometry.base import Domain
    from struphy.initial.base import Perturbation
    from struphy.io.options import DerhamOptions
    from struphy.models.variables import FEECVariable
    from struphy.topology.grids import TensorProductGrid

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    # Domain
    domain_class = getattr(domains, mapping[0])
    domain = domain_class(**mapping[1])
    assert isinstance(domain, Domain)

    # Derham
    grid = TensorProductGrid(num_elements=num_elements)
    derham_opts = DerhamOptions(degree=degree, bcs=bcs)
    derham = Derham(grid=grid, options=derham_opts, comm=comm)

    fields = {}
    for space, form in derham.space_to_form.items():
        fields[form] = derham.create_spline_function(form, space)

    form_scalar = ["0", "3", "physical_at_eta"]
    form_vector = ["1", "2", "v", "unit", "physical_at_eta"]

    # evaluation points
    e1 = xp.linspace(0.0, 1.0, 30)
    e2 = xp.linspace(0.0, 1.0, 40)
    e3 = xp.linspace(0.0, 1.0, 50)
    eee1, eee2, eee3 = xp.meshgrid(e1, e2, e3, indexing="ij")

    # mode paramters
    kwargs = {}
    kwargs["ms"] = [1, 0]
    kwargs["ns"] = [2, 0]
    kwargs["amps"] = [0.01, 0.0]

    ls = [0, 0]
    pfuns = ["sin", "sin"]

    pmap = domain.params
    if isinstance(domain, domains.Cuboid):
        Lx = pmap["r1"] - pmap["l1"]
        Ly = pmap["r2"] - pmap["l2"]
        Lz = pmap["r3"] - pmap["l3"]
        form_scalar += ["physical"]
        form_vector += ["physical"]
    elif isinstance(domain, domains.Colella):
        Lx = pmap["Lx"]
        Ly = pmap["Ly"]
        Lz = pmap["Lz"]
        form_scalar += ["physical"]
        form_vector += ["physical"]

    for key, val in inspect.getmembers(perturbations):
        if inspect.isclass(val) and val.__module__ == perturbations.__name__:
            logger.info(f"{key} {val}")

            if key not in ("ModesCos", "ModesSin", "TorusModesCos", "TorusModesSin"):
                continue

            # skip impossible combinations
            if "Torus" not in key and (
                isinstance(domain, domains.HollowTorus) or isinstance(domain, domains.HollowCylinder)
            ):
                continue

            # instance of perturbation
            if "Torus" in key:
                perturbation = val(**kwargs, pfuns=pfuns)
            else:
                perturbation = val(**kwargs, ls=ls)
                if isinstance(domain, domains.Cuboid) or isinstance(domain, domains.Colella):
                    perturbation_xyz = val(**kwargs, ls=ls, Lx=Lx, Ly=Ly, Lz=Lz)
            assert isinstance(perturbation, Perturbation)

            # single component is initialized
            for space, form in derham.space_to_form.items():
                if do_plot:
                    plt.figure(key + "_" + form + "-form_e1e2 " + mapping[0], figsize=(24, 16))
                    plt.figure(key + "_" + form + "-form_e1e3 " + mapping[0], figsize=(24, 16))

                if form in ("0", "3"):
                    for n, fun_form in enumerate(form_scalar):
                        if "Torus" in key and fun_form == "physical":
                            continue

                        if "Modes" in key and fun_form == "physical":
                            perturbation.Lx = Lx
                            perturbation.Ly = Ly
                            perturbation.Lz = Lz
                        else:
                            perturbation.Lx = 1.0
                            perturbation.Ly = 1.0
                            perturbation.Lz = 1.0
                        # use the setter
                        perturbation.given_in_basis = fun_form

                        var = FEECVariable(space=space)
                        var.add_perturbation(perturbation)
                        var.allocate(derham, domain)
                        field = var.spline

                        field_vals_xyz = domain.push(field, e1, e2, e3, kind=form)

                        x, y, z = domain(e1, e2, e3)
                        r = xp.sqrt(x**2 + y**2)

                        if fun_form == "physical":
                            fun_vals_xyz = perturbation_xyz(x, y, z)
                        elif fun_form == "physical_at_eta":
                            fun_vals_xyz = perturbation(eee1, eee2, eee3)
                        else:
                            fun_vals_xyz = domain.push(perturbation, eee1, eee2, eee3, kind=fun_form)

                        error = xp.max(xp.abs(field_vals_xyz - fun_vals_xyz)) / xp.max(xp.abs(fun_vals_xyz))
                        logger.info(f"{rank=}, {key=}, {form=}, {fun_form=}, {error=}")
                        assert error < 0.02

                        if do_plot:
                            plt.figure(key + "_" + form + "-form_e1e2 " + mapping[0])
                            plt.subplot(2, 4, n + 1)
                            if isinstance(domain, domains.HollowTorus):
                                plt.contourf(r[:, :, 0], z[:, :, 0], field_vals_xyz[:, :, 0])
                                plt.xlabel("R")
                                plt.ylabel("Z")
                            else:
                                plt.contourf(x[:, :, 0], y[:, :, 0], field_vals_xyz[:, :, 0])
                                plt.xlabel("x")
                                plt.ylabel("y")
                            plt.colorbar()
                            plt.title(f"init was {fun_form}, (m,n)=({kwargs['ms'][0]},{kwargs['ns'][0]})")
                            ax = plt.gca()
                            ax.set_aspect("equal", adjustable="box")

                            plt.subplot(2, 4, 4 + n + 1)
                            if isinstance(domain, domains.HollowTorus):
                                plt.contourf(r[:, :, 0], z[:, :, 0], fun_vals_xyz[:, :, 0])
                                plt.xlabel("R")
                                plt.ylabel("Z")
                            else:
                                plt.contourf(x[:, :, 0], y[:, :, 0], fun_vals_xyz[:, :, 0])
                                plt.xlabel("x")
                                plt.ylabel("y")
                            plt.colorbar()
                            plt.title("exact function")
                            ax = plt.gca()
                            ax.set_aspect("equal", adjustable="box")

                            plt.figure(key + "_" + form + "-form_e1e3 " + mapping[0])
                            plt.subplot(2, 4, n + 1)
                            if isinstance(domain, domains.HollowTorus):
                                plt.contourf(x[:, 0, :], y[:, 0, :], field_vals_xyz[:, 0, :])
                                plt.xlabel("x")
                                plt.ylabel("y")
                            else:
                                plt.contourf(x[:, 0, :], z[:, 0, :], field_vals_xyz[:, 0, :])
                                plt.xlabel("x")
                                plt.ylabel("z")
                            plt.colorbar()
                            plt.title(f"init was {fun_form}, (m,n)=({kwargs['ms'][0]},{kwargs['ns'][0]})")
                            ax = plt.gca()
                            ax.set_aspect("equal", adjustable="box")

                            plt.subplot(2, 4, 4 + n + 1)
                            if isinstance(domain, domains.HollowTorus):
                                plt.contourf(x[:, 0, :], y[:, 0, :], fun_vals_xyz[:, 0, :])
                                plt.xlabel("x")
                                plt.ylabel("y")
                            else:
                                plt.contourf(x[:, 0, :], z[:, 0, :], fun_vals_xyz[:, 0, :])
                                plt.xlabel("x")
                                plt.ylabel("z")
                            plt.colorbar()
                            plt.title("exact function")
                            ax = plt.gca()
                            ax.set_aspect("equal", adjustable="box")

                else:
                    for n, fun_form in enumerate(form_vector):
                        if "Torus" in key and fun_form == "physical":
                            continue

                        if "Modes" in key and fun_form == "physical":
                            perturbation.Lx = Lx
                            perturbation.Ly = Ly
                            perturbation.Lz = Lz
                        else:
                            perturbation.Lx = 1.0
                            perturbation.Ly = 1.0
                            perturbation.Lz = 1.0
                        perturbation_0 = perturbation
                        perturbation_1 = deepcopy(perturbation)
                        perturbation_2 = deepcopy(perturbation)

                        params = {
                            key: {
                                "given_in_basis": [fun_form] * 3,
                            },
                        }

                        if "Modes" in key:
                            params[key]["ms"] = [kwargs["ms"]] * 3
                            params[key]["ns"] = [kwargs["ns"]] * 3
                            params[key]["amps"] = [kwargs["amps"]] * 3
                        else:
                            raise ValueError(f'Perturbation {key} not implemented, only "Modes" are testes.')

                        if "Torus" not in key and isinstance(domain, domains.HollowTorus):
                            continue

                        # use the setters
                        perturbation_0.given_in_basis = fun_form
                        perturbation_0.comp = 0
                        perturbation_1.given_in_basis = fun_form
                        perturbation_1.comp = 1
                        perturbation_2.given_in_basis = fun_form
                        perturbation_2.comp = 2

                        var = FEECVariable(space=space)
                        var.add_perturbation(perturbation_0)
                        var.add_perturbation(perturbation_1)
                        var.add_perturbation(perturbation_2)
                        var.allocate(derham, domain)
                        field = var.spline

                        f1_xyz, f2_xyz, f3_xyz = domain.push(field, e1, e2, e3, kind=form)
                        f_xyz = [f1_xyz, f2_xyz, f3_xyz]

                        x, y, z = domain(e1, e2, e3)
                        r = xp.sqrt(x**2 + y**2)

                        # exact values
                        if fun_form == "physical":
                            fun1_xyz = perturbation_xyz(x, y, z)
                            fun2_xyz = perturbation_xyz(x, y, z)
                            fun3_xyz = perturbation_xyz(x, y, z)
                        elif fun_form == "physical_at_eta":
                            fun1_xyz = perturbation(eee1, eee2, eee3)
                            fun2_xyz = perturbation(eee1, eee2, eee3)
                            fun3_xyz = perturbation(eee1, eee2, eee3)
                        elif fun_form == "unit":
                            tmp1, tmp2, tmp3 = domain.transform(
                                [perturbation, perturbation, perturbation],
                                eee1,
                                eee2,
                                eee3,
                                kind=fun_form + "_to_v",
                            )
                            fun1_xyz, fun2_xyz, fun3_xyz = domain.push([tmp1, tmp2, tmp3], eee1, eee2, eee3, kind="v")
                        else:
                            fun1_xyz, fun2_xyz, fun3_xyz = domain.push(
                                [perturbation, perturbation, perturbation],
                                eee1,
                                eee2,
                                eee3,
                                kind=fun_form,
                            )

                        fun_xyz_vec = [fun1_xyz, fun2_xyz, fun3_xyz]

                        error = 0.0
                        for fi, funi in zip(f_xyz, fun_xyz_vec):
                            error += xp.max(xp.abs(fi - funi)) / xp.max(xp.abs(funi))
                        error /= 3.0
                        logger.info(f"{rank=}, {key=}, {form=}, {fun_form=}, {error=}")
                        assert error < 0.02

                        if do_plot:
                            rn = len(form_vector)
                            for c, (fi, f) in enumerate(zip(f_xyz, fun_xyz_vec)):
                                plt.figure(key + "_" + form + "-form_e1e2 " + mapping[0])
                                plt.subplot(3, rn, rn * c + n + 1)
                                if isinstance(domain, domains.HollowTorus):
                                    plt.contourf(r[:, :, 0], z[:, :, 0], fi[:, :, 0])
                                    plt.xlabel("R")
                                    plt.ylabel("Z")
                                else:
                                    plt.contourf(x[:, :, 0], y[:, :, 0], fi[:, :, 0])
                                    plt.xlabel("x")
                                    plt.ylabel("y")
                                plt.colorbar()
                                plt.title(
                                    f"component {c + 1}, init was {fun_form}, (m,n)=({kwargs['ms'][0]},{kwargs['ns'][0]})",
                                )
                                ax = plt.gca()
                                ax.set_aspect("equal", adjustable="box")

                                plt.figure(key + "_" + form + "-form_e1e3 " + mapping[0])
                                plt.subplot(3, rn, rn * c + n + 1)
                                if isinstance(domain, domains.HollowTorus):
                                    plt.contourf(x[:, 0, :], y[:, 0, :], fi[:, 0, :])
                                    plt.xlabel("x")
                                    plt.ylabel("y")
                                else:
                                    plt.contourf(x[:, 0, :], z[:, 0, :], fi[:, 0, :])
                                    plt.xlabel("x")
                                    plt.ylabel("z")
                                plt.colorbar()
                                plt.title(
                                    f"component {c + 1}, init was {fun_form}, (m,n)=({kwargs['ms'][0]},{kwargs['ns'][0]})",
                                )
                                ax = plt.gca()
                                ax.set_aspect("equal", adjustable="box")

    if do_plot and rank == 0:
        plt.show()


def test_itpa_density_c2_limit():
    """ITPA density with c[2] == 0 must equal the c[2] -> 0 limit of the general formula, n0 * c[3]."""

    import cunumpy as xp

    from struphy.initial.perturbations import ITPA_density as ITPA_pert
    from struphy.kinetic_background.moment_functions import ITPA_density as ITPA_moment

    n0 = 0.00720655
    c = (0.491230, 0.298228, 0.198739, 0.521298)
    eta1 = xp.linspace(0.0, 1.0, 11)
    eta1 = eta1[xp.abs(eta1 - c[0]) > 0.05]

    for cls in (ITPA_pert, ITPA_moment):
        val0 = cls(n0=n0, c=(c[0], c[1], 0.0, c[3]))(eta1)
        val_small = cls(n0=n0, c=(c[0], c[1], 1e-8, c[3]))(eta1)
        assert xp.allclose(val0, n0 * c[3])
        assert xp.allclose(val0, val_small)


def test_modes_pfuns_per_mode_params():
    """Each mode's profile function must use its own parameters (no late binding in the loop)."""

    import cunumpy as xp

    from struphy.initial.perturbations import ModesSin, TorusModesCos, TorusModesSin

    e = 0.25
    pars = ((0.3, 0.1), (0.7, 0.2))
    for cls in (TorusModesSin, TorusModesCos):
        pert = cls(ms=(0, 0), ns=(0, 0), amps=(1.0, 1.0), pfuns=("sin", "sin"), pfun_params=(1, 2))
        assert xp.allclose([f(e) for f in pert._pfuns], [xp.sin(xp.pi * e), xp.sin(2 * xp.pi * e)])

        pert = cls(ms=(0, 0), ns=(0, 0), amps=(1.0, 1.0), pfuns=("exp", "d_exp"), pfun_params=pars)
        (a0, s0), (a1, s1) = pars
        exp0 = xp.exp(-((e - a0) ** 2) / (2 * s0**2)) / xp.sqrt(2 * xp.pi * s0**2)
        d_exp1 = -(e - a1) / s1**2 * xp.exp(-((e - a1) ** 2) / (2 * s1**2)) / xp.sqrt(2 * xp.pi * s1**2)
        assert xp.allclose([f(e) for f in pert._pfuns], [exp0, d_exp1])

        pert = cls(ms=(0, 0), ns=(0, 0), amps=(1.0, 1.0), pfuns=("exp", "exp"), pfun_params=pars)
        assert not xp.isclose(pert._pfuns[0](e), pert._pfuns[1](e))

    z = 0.6
    pert = ModesSin(ls=(1, 1), amps=(1.0, 1.0), pfuns=("localize", "localize"), pfuns_params=(0.1, 0.5))
    expected = [xp.tanh((z - 0.5) / d) / xp.cosh((z - 0.5) / d) for d in (0.1, 0.5)]
    assert xp.allclose([f(z) for f in pert.pfuns], expected)


@pytest.mark.mpi_skip
def test_given_in_basis_norm_is_deprecated():
    """The former name "norm" of the unit tangent basis is accepted with a FutureWarning and stored as "unit"."""
    import warnings

    from struphy.initial.perturbations import CoaxialWaveguideElectric_r, ModesSin

    with pytest.warns(FutureWarning, match='"norm" is deprecated, use "unit"'):
        pert = ModesSin(ls=(1,), amps=(0.1,), given_in_basis="norm", comp=1)
    assert pert.given_in_basis == pert.params["given_in_basis"] == "unit"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ModesSin(ls=(1,), amps=(0.1,), given_in_basis="unit").given_in_basis == "unit"
        assert CoaxialWaveguideElectric_r().given_in_basis == "unit"


@pytest.mark.mpi_skip
def test_resolve_basis_default_and_checks():
    """given_in_basis=None resolves to "0" for scalar and "v" for vector targets, without changing the perturbation;
    bases that don't fit the target raise."""
    from struphy.initial.base import DEFAULT_GIVEN_IN_BASIS, Perturbation, resolve_given_in_basis
    from struphy.initial.perturbations import ModesSin

    assert DEFAULT_GIVEN_IN_BASIS == {"0": "0", "3": "0", "1": "v", "2": "v", "v": "v"}

    pert = ModesSin(ls=(1,), amps=(0.1,))
    assert pert.given_in_basis is None
    for out_form, expected in DEFAULT_GIVEN_IN_BASIS.items():
        assert pert.resolve_basis(out_form) == expected
    assert pert.given_in_basis is None
    assert pert.params["given_in_basis"] is None

    # explicit bases are returned unchanged when they fit the target
    for out_form in ("0", "3"):
        for basis in ("0", "3", "physical", "physical_at_eta"):
            assert resolve_given_in_basis(basis, out_form) == basis
    for out_form in ("1", "2", "v"):
        for basis in ("1", "2", "v", "unit", "physical", "physical_at_eta"):
            assert resolve_given_in_basis(basis, out_form) == basis

    # bases that don't fit the target
    for basis in ("1", "2", "v", "unit"):
        with pytest.raises(ValueError, match="does not fit the scalar target"):
            resolve_given_in_basis(basis, "3")
    for basis in ("0", "3"):
        with pytest.raises(ValueError, match="does not fit the vector target"):
            resolve_given_in_basis(basis, "1")
    with pytest.raises(ValueError, match="unknown target form"):
        resolve_given_in_basis(None, "physical")

    # the deprecated name of the unit basis
    with pytest.warns(FutureWarning, match='"norm" is deprecated'):
        assert resolve_given_in_basis("norm", "2") == "unit"

    # a subclass that never sets given_in_basis gets the default
    class Bare(Perturbation):
        def __call__(self, eta1, eta2, eta3):
            return eta1

    assert Bare().given_in_basis is None
    assert Bare().resolve_basis("1") == "v"


@pytest.mark.parametrize("space_id, explicit", [("L2", "0"), ("Hdiv", "v")])
def test_given_in_basis_none_is_default(space_id, explicit):
    """Initializing with given_in_basis=None gives the same coefficients as the explicit default ("0" on L2, "v" on
    Hdiv), on a curved mapping where the bases differ; the perturbation is left unchanged."""
    import cunumpy as xp
    from maybempi import MPI

    from struphy import domains
    from struphy.feec.psydac_derham import Derham
    from struphy.initial.perturbations import ModesCos
    from struphy.io.options import DerhamOptions
    from struphy.topology.grids import TensorProductGrid

    comm = MPI.COMM_WORLD
    domain = domains.Colella(Lx=4.0, Ly=5.0, alpha=0.07, Lz=6.0)
    derham = Derham(grid=TensorProductGrid(num_elements=[8, 8, 4]), options=DerhamOptions(degree=[2, 2, 1]), comm=comm)

    def coeffs(given_in_basis):
        pert = ModesCos(ls=(1,), ms=(1,), amps=(0.1,), given_in_basis=given_in_basis, comp=1)
        field = derham.create_spline_function("f", space_id, perturbations=pert, domain=domain)
        assert pert.given_in_basis == given_in_basis
        return field.vector.toarray()

    default = coeffs(None)
    assert xp.max(xp.abs(default)) > 1e-3
    assert xp.allclose(default, coeffs(explicit), rtol=1e-14, atol=1e-14)
    # the default differs from the other scalar/vector basis
    other = {"L2": "3", "Hdiv": "2"}[space_id]
    assert not xp.allclose(default, coeffs(other))


if __name__ == "__main__":
    # mapping = ['Colella', {'Lx': 4., 'Ly': 5., 'alpha': .07, 'Lz': 6.}]
    mapping = ["HollowCylinder", {"a1": 0.1}]
    # mapping = ['Cuboid', {'l1': 0., 'r1': 4., 'l2': 0., 'r2': 5., 'l3': 0., 'r3': 6.}]
    # test_init_modes([16, 16, 16], [2, 3, 4], (("free", "free"), None, None), mapping, combine_comps=None, do_plot=False)
    # mapping = ["HollowTorus", {"tor_period": 1}]
    test_init_modes([16, 14, 14], [2, 3, 4], (("free", "free"), None, None), mapping, combine_comps=None, do_plot=True)
