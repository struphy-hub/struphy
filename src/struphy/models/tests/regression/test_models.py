import logging
import os

import pytest

import struphy.models.utils as models_utils
from struphy.models.base import StruphyModel
from struphy.models.tests import utils_testing as ut
from struphy.models.tests.regression import utils_regression as ur

logger = logging.getLogger("struphy")


@pytest.mark.models
def test_all_models_expose_new_doc_api():
    doc_methods = (
        "doc_pde",
        "doc_normalization",
        "doc_scalar_quantities",
        "doc_discretization",
        "doc_long_description",
        "doc_examples",
        "doc_use_cases",
        "doc_cannot_be_used_for",
    )

    for model_cls in StruphyModel:
        for method_name in doc_methods:
            method = getattr(model_cls, method_name, None)
            assert method is not None, f"{model_cls.__name__} is missing {method_name}"

            if method_name == "doc_discretization":
                content = method()
            else:
                content = method.__doc__

            assert isinstance(content, str) and content.strip(), (
                f"{model_cls.__name__}.{method_name} did not provide documentation content"
            )


def _call_tests(models: list, update_baselines: bool, test_profiling: bool, out_folder: str):
    """Test all models with default arguments; report the regression mismatches of all models at the end."""
    mismatches = []
    for model in models:
        try:
            ut.call_test(
                model=model(), test_profiling=test_profiling, update_baselines=update_baselines, out_folder=out_folder
            )
        except ur.RegressionMismatch as e:
            mismatches.append(str(e))
        except Exception as e:
            # don't lose the mismatches of the models before
            if mismatches:
                raise ur.RegressionMismatch("\n\n".join(mismatches + [f"{model.__name__} raised {e!r}"])) from e
            raise
    if mismatches:
        raise ur.RegressionMismatch("\n\n".join(mismatches))


# specific tests


@pytest.mark.models
@pytest.mark.toy
def test_toy(mpi_out_folder: str, update_baselines: bool, test_profiling: bool = True):
    _call_tests(models_utils.get_models(model_type="Toy"), update_baselines, test_profiling, mpi_out_folder)


@pytest.mark.models
@pytest.mark.fluid
def test_fluid(mpi_out_folder: str, update_baselines: bool, test_profiling: bool = True):
    _call_tests(models_utils.get_models(model_type="Fluid"), update_baselines, test_profiling, mpi_out_folder)


@pytest.mark.models
@pytest.mark.kinetic
def test_kinetic(mpi_out_folder: str, update_baselines: bool, test_profiling: bool = True):
    _call_tests(models_utils.get_models(model_type="Kinetic"), update_baselines, test_profiling, mpi_out_folder)


@pytest.mark.models
@pytest.mark.hybrid
def test_hybrid(mpi_out_folder: str, update_baselines: bool, test_profiling: bool = True):
    _call_tests(models_utils.get_models(model_type="Hybrid"), update_baselines, test_profiling, mpi_out_folder)


@pytest.mark.models
@pytest.mark.fluid
def test_visco_resistive_mhd_with_p_default_options(tmp_path):
    """The pressure-based model sets the pressure ('full_p') variants of its propagators (also in the model of its
    default parameter file)."""
    from struphy.io.setup import import_parameters_py
    from struphy.models import ViscoResistiveMHDWithP

    path = os.path.join(tmp_path, "params_ViscoResistiveMHDWithP.py")
    ViscoResistiveMHDWithP().generate_default_parameter_file(path=path, prompt=False)
    propagators = import_parameters_py(path).model.propagators

    for name in ("variat_dens", "variat_pb", "variat_viscous", "variat_resist"):
        assert getattr(propagators, name).model == "full_p", name


@pytest.mark.models
@pytest.mark.fluid
def test_variational_perturbative_hdiv(tmp_path, update_baselines: bool, test_profiling: bool = True):
    """VariationalPerturbativeMHD with the velocity in H(div): the default parameter file keeps the flag and sets a
    degree >= 2 (needed by the momentum advection), and the generic model test passes."""
    from struphy.io.setup import import_parameters_py
    from struphy.models import VariationalPerturbativeMHD

    model = VariationalPerturbativeMHD(u_space="Hdiv")
    path = os.path.join(tmp_path, "params_VariationalPerturbativeMHD_hdiv.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params = import_parameters_py(path)
    assert params.model.params["u_space"] == "Hdiv"
    assert params.model.mhd.velocity.space == "Hdiv"
    assert params.derham_opts.degree[:2] == (2, 2)

    ut.call_test(
        model=model,
        test_profiling=test_profiling,
        case="VariationalPerturbativeMHD-u_space=Hdiv",
        update_baselines=update_baselines,
    )


@pytest.mark.models
@pytest.mark.fluid
@pytest.mark.parametrize("cls_name", ["VariationalLinearMHD", "VariationalPerturbativeMHD"])
def test_variational_mhd_family_variants(cls_name: str, tmp_path):
    """The variational MHD family: the model sets the variants of its propagators (also in the model of the default
    parameter file), the linear model has no momentum advection and no nonlinear step, the perturbative one has both
    (in the splitting order of its Strang group)."""
    from struphy.io.setup import import_parameters_py

    model = models_utils.get_model_by_name(model_name=cls_name)()
    path = os.path.join(tmp_path, f"params_{cls_name}.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    props = import_parameters_py(path).model.propagators
    perturbative = cls_name == "VariationalPerturbativeMHD"
    variants = {
        "variat_dens": "perturbative" if perturbative else "linear",
        "variat_lin_sound": "linear_p",
        "variat_viscous": "full_p" if perturbative else "linear_p",
        "variat_resist": "full_p" if perturbative else "linear_p",
    }
    for name, variant in variants.items():
        assert getattr(props, name).model == variant, name
        assert getattr(props, name).options.model is None, name
    assert hasattr(props, "variat_mom") == perturbative
    assert hasattr(props, "variat_nonlinear") == perturbative
    if perturbative:
        names = list(vars(props))
        i = names.index("variat_lin_alfven")
        assert names[i : i + 3] == ["variat_lin_alfven", "variat_lin_sound", "variat_nonlinear"]


@pytest.mark.models
@pytest.mark.fluid
def test_variational_linear_mhd_hdiv(
    tmp_path, mpi_out_folder: str, update_baselines: bool, test_profiling: bool = True
):
    """VariationalLinearMHD with the velocity in H(div): the flag survives the parameter file and the generic model
    test passes."""
    from struphy.io.setup import import_parameters_py
    from struphy.models import VariationalLinearMHD

    model = VariationalLinearMHD(u_space="Hdiv")
    path = os.path.join(tmp_path, "params_VariationalLinearMHD_hdiv.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params = import_parameters_py(path)
    assert params.model.params["u_space"] == "Hdiv"
    assert params.model.mhd.velocity.space == "Hdiv"

    ut.call_test(
        model=model,
        test_profiling=test_profiling,
        case="VariationalLinearMHD-u_space=Hdiv",
        update_baselines=update_baselines,
        out_folder=mpi_out_folder,
    )


@pytest.mark.models
@pytest.mark.fluid
@pytest.mark.parametrize("crank_nicolson", [False, True])
def test_variational_perturbative_linear(
    crank_nicolson: bool,
    tmp_path,
    mpi_out_folder: str,
    update_baselines: bool,
    test_profiling: bool = True,
):
    """The linear version (linear=True) of the perturbative q model, with the Picard propagators or with one linear
    solve per substep (crank_nicolson=True): the default parameter file keeps the flags, the model sets the linear
    variants of the propagators, and the generic model test passes."""
    from struphy.io.setup import import_parameters_py

    perturbative_model = "VariationalPerturbativeMHD_with_q"
    model_class = models_utils.get_model_by_name(model_name=perturbative_model)
    model = model_class(linear=True, crank_nicolson=crank_nicolson)

    path = os.path.join(tmp_path, f"params_{perturbative_model}.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params_model = import_parameters_py(path).model
    assert params_model.params["linear"]
    assert params_model.params["crank_nicolson"] == crank_nicolson
    assert not hasattr(params_model.propagators, "variat_mom")
    assert hasattr(params_model.propagators, "variat_lin_alfven") == crank_nicolson
    for name in ("variat_dens", "variat_sound", "variat_lin_sound", "variat_viscous", "variat_resist"):
        if hasattr(params_model.propagators, name):
            assert getattr(params_model.propagators, name).model == "linear_q", name

    # the q model with the unsplit step (split_sound=False): the flag is kept, and VariationalQBEvolve gets the
    # linear variant
    if not crank_nicolson:
        assert params_model.propagators.variat_alfven.model == "linear"
    unsplit = model_class(linear=True, split_sound=False)
    path_unsplit = os.path.join(tmp_path, f"params_{perturbative_model}_unsplit.py")
    unsplit.generate_default_parameter_file(path=path_unsplit, prompt=False)
    unsplit_model = import_parameters_py(path_unsplit).model
    assert not unsplit_model.params["split_sound"] and unsplit_model.params["linear"]
    assert unsplit_model.propagators.variat_qb.model == "linear_q"

    ut.call_test(
        model=model,
        test_profiling=test_profiling,
        case=f"{perturbative_model}-linear-crank_nicolson={crank_nicolson}",
        update_baselines=update_baselines,
        out_folder=mpi_out_folder,
    )


@pytest.mark.models
@pytest.mark.fluid
@pytest.mark.parametrize("model_cls_name", ["ShearAlfven", "LinearMHD", "LinearMHDWithQ"])
@pytest.mark.parametrize("projected", [False, True])
def test_b_space_hcurl(model_cls_name: str, projected: bool, tmp_path, mpi_out_folder: str, update_baselines: bool):
    """The H(curl) discretizations of the shear-Alfven models: the flags survive the generated parameter file."""
    from struphy.io.setup import import_parameters_py

    model = models_utils.get_model_by_name(model_cls_name)(b_space="Hcurl", projected=projected)
    path = os.path.join(tmp_path, f"params_{model_cls_name}.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params_model = import_parameters_py(path).model
    assert params_model.params["b_space"] == "Hcurl" and params_model.params["projected"] == projected
    assert params_model.em_fields.b_field.space == "Hcurl"
    ut.call_test(
        model=model,
        case=f"{model_cls_name}-b_space=Hcurl-projected={projected}",
        update_baselines=update_baselines,
        out_folder=mpi_out_folder,
    )


@pytest.mark.models
@pytest.mark.kinetic
def test_drift_kinetic_em_rk4(tmp_path, mpi_out_folder: str, update_baselines: bool):
    """DriftKineticElectromagneticTwoSpecies with time_stepping="rk4" (the default is "split"): the flag survives the
    generated parameter file, the propagator is the single RK4 one."""
    from struphy.io.setup import import_parameters_py

    model_cls_name = "DriftKineticElectromagneticTwoSpecies"
    model = models_utils.get_model_by_name(model_cls_name)(time_stepping="rk4")
    path = os.path.join(tmp_path, f"params_{model_cls_name}.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params_model = import_parameters_py(path).model
    assert params_model.params["time_stepping"] == "rk4"
    assert list(vars(params_model.propagators)) == ["pullback"]
    ut.call_test(
        model=model,
        case=f"{model_cls_name}-time_stepping=rk4",
        update_baselines=update_baselines,
        out_folder=mpi_out_folder,
    )


@pytest.mark.models
@pytest.mark.kinetic
@pytest.mark.parametrize(
    "model_cls_name", ["DriftKineticElectrostaticAdiabatic", "DriftKineticElectrostaticTwoSpecies"]
)
@pytest.mark.parametrize("time_stepping, names", [("split", None), ("rk4", ["rk4"])])
def test_drift_kinetic_es_time_stepping(
    model_cls_name: str, time_stepping: str, names, tmp_path, mpi_out_folder: str, update_baselines: bool
):
    """The electrostatic drift-kinetic models with time_stepping="split" and "rk4" (the default is "frozen"): the
    flag survives the generated parameter file, the propagators are those of the scheme."""
    from struphy.io.setup import import_parameters_py

    model = models_utils.get_model_by_name(model_cls_name)(time_stepping=time_stepping)
    path = os.path.join(tmp_path, f"params_{model_cls_name}.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params_model = import_parameters_py(path).model
    assert params_model.params["time_stepping"] == time_stepping
    if names is None:
        # split: the drift pushers and the implicit parallel step
        names = ["push_bxe", "push_bxe_e", "parallel"] if "TwoSpecies" in model_cls_name else ["push_bxe", "parallel"]
    assert list(vars(params_model.propagators)) == names
    ut.call_test(
        model=model,
        case=f"{model_cls_name}-time_stepping={time_stepping}",
        update_baselines=update_baselines,
        out_folder=mpi_out_folder,
    )


@pytest.mark.models
@pytest.mark.hybrid
@pytest.mark.parametrize("model_cls_name", ["LinearMHDVlasovCC", "LinearMHDVlasovPC", "LinearMHDDriftkineticCC"])
def test_b_space_hcurl_hybrid(model_cls_name: str, tmp_path, mpi_out_folder: str, update_baselines: bool):
    """The H(curl) discretizations of the hybrid models of the LinearEuler family (1-form couplings): the flags
    survive the generated parameter file and the propagators reading the magnetic field are the 1-form ones."""
    from struphy.io.setup import import_parameters_py

    model = models_utils.get_model_by_name(model_cls_name)(b_space="Hcurl")
    path = os.path.join(tmp_path, f"params_{model_cls_name}.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params_model = import_parameters_py(path).model
    assert params_model.params["b_space"] == "Hcurl" and not params_model.params["projected"]
    assert params_model.em_fields.b_field.space == "Hcurl"
    for name, prop in params_model.propagators.__dict__.items():
        if hasattr(prop, "variables") and hasattr(prop.variables, "b"):
            assert prop.variables.b.space == "Hcurl", name
    ut.call_test(
        model=model,
        case=f"{model_cls_name}-b_space=Hcurl",
        update_baselines=update_baselines,
        out_folder=mpi_out_folder,
    )


@pytest.mark.models
@pytest.mark.fluid
@pytest.mark.parametrize("b_space", ["Hdiv", "Hcurl"])
def test_linear_mhd_inherits_linear_euler(b_space: str, tmp_path):
    """LinearMHD inherits the propagators of LinearEuler (sound wave and background pressure steps), in the
    splitting order shear_alf, bg_current, bg_pressure, sound, also in the generated parameter file."""
    from struphy.io.setup import import_parameters_py

    model = models_utils.get_model_by_name("LinearMHD")(b_space=b_space)
    assert list(vars(model.propagators)) == ["shear_alf", "bg_current", "bg_pressure", "sound"]
    path = os.path.join(tmp_path, "params_LinearMHD.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params_model = import_parameters_py(path).model
    assert params_model.params["b_space"] == b_space
    assert list(vars(params_model.propagators)) == ["shear_alf", "bg_current", "bg_pressure", "sound"]


@pytest.mark.models
@pytest.mark.fluid
@pytest.mark.parametrize("b_space", ["Hdiv", "Hcurl"])
def test_linear_mhd_with_q_inherits_linear_euler_with_q(b_space: str, tmp_path):
    """LinearMHDWithQ inherits the propagators of LinearEulerWithQ (sound wave and background q steps), in the
    splitting order shear_alf, bg_current, bg_q, sound, also in the generated parameter file."""
    from struphy.io.setup import import_parameters_py

    model = models_utils.get_model_by_name("LinearMHDWithQ")(b_space=b_space)
    assert list(vars(model.propagators)) == ["shear_alf", "bg_current", "bg_q", "sound"]
    path = os.path.join(tmp_path, "params_LinearMHDWithQ.py")
    model.generate_default_parameter_file(path=path, prompt=False)
    params_model = import_parameters_py(path).model
    assert params_model.params["b_space"] == b_space
    assert list(vars(params_model.propagators)) == ["shear_alf", "bg_current", "bg_q", "sound"]


@pytest.mark.single
def test_single_model(
    model_name: str,
    mpi_out_folder: str,
    update_baselines: bool,
    test_profiling: bool = True,
):
    logger.info(f"{model_name = }")
    model = models_utils.get_model_by_name(model_name=model_name)
    ut.call_test(
        model=model(),
        test_profiling=test_profiling,
        update_baselines=update_baselines,
        out_folder=mpi_out_folder,
    )


if __name__ == "__main__":
    test_toy(os.getcwd(), update_baselines=False)
    test_fluid(os.getcwd(), update_baselines=False)
    test_single_model("Maxwell", os.getcwd(), update_baselines=False)
