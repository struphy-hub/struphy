"""Tests for the link between a Simulation and its output."""

import inspect
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from struphy import (
    BaseUnits,
    BinningPlot,
    DerhamOptions,
    EnvironmentOptions,
    FieldsBackground,
    Output,
    SavingParameters,
    Simulation,
    Time,
    domains,
    equils,
    grids,
    maxwellians,
    perturbations,
)
from struphy.initial.base import Perturbation
from struphy.linear_algebra.solver import SolverParameters
from struphy.models import ColdEulerSPH, ColdPlasmaVlasov, LinearMHD, Maxwell, Poisson, VlasovAmpereOneSpecies
from struphy.ode.utils import ButcherTableau
from struphy.particles.parameters import LoadingParameters, SortingParameters
from struphy.pic.accumulation.filter import FilterParameters
from struphy.post_processing.manifest import is_processed

# output metadata and serialization tests; tmp_path differs per rank, so they are serial-only
pytestmark = pytest.mark.mpi_skip


def user_density_profile(eta1, eta2, eta3):
    return 1.0 + eta1 * 0.0 + eta2 * 0.0 + eta3 * 0.0


PROFILE_INNER, PROFILE_OUTER = 0.25, 0.75


def user_radial_step(eta1):
    return np.where((PROFILE_INNER <= eta1) & (eta1 < PROFILE_OUTER), 1.0, 0.0)


def user_profile_with_globals(eta1, eta2, eta3, inner=PROFILE_INNER):
    return 2.0 * user_radial_step(eta1) + inner + eta2 * 0.0 + eta3 * 0.0


class UserCosinePerturbation(Perturbation):
    def __init__(self, amplitude=0.1):
        self.params = {"amplitude": amplitude}
        self.given_in_basis = "0"

    def __call__(self, eta1, eta2, eta3, flat_eval=False):
        return self.params["amplitude"] * np.cos(2.0 * np.pi * eta2)


class UserCallableProfile:
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, *etas):
        eta1 = etas[0][:, 0] if len(etas) == 1 else etas[0]
        return self.offset + 0.0 * eta1


def make_sim(tmp_path, **kwargs):
    env = EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1"))
    return Simulation(model=Maxwell(), env=env, **kwargs)


def test_constructing_a_simulation_writes_nothing(tmp_path):
    sim = make_sim(tmp_path)
    assert not os.path.exists(sim.env.path_out)
    assert sim.derham is None


@pytest.mark.parametrize("include_defaults", [False, True])
@pytest.mark.parametrize("none_opts", [("grid",), ("derham_opts",), ("grid", "derham_opts")])
def test_generate_script_without_derham(tmp_path, none_opts, include_defaults):
    sim = make_sim(tmp_path, **{name: None for name in none_opts})
    namespace = {}
    exec(sim.generate_script(include_defaults=include_defaults), namespace)
    for name in none_opts:
        assert getattr(namespace["sim"], name) is None


def test_output_is_the_run_of_the_current_output_folder(tmp_path):
    sim = make_sim(tmp_path)
    run = sim.output
    assert isinstance(run, Output)
    assert run.path_out == Path(sim.env.path_out).resolve()
    assert not hasattr(run, "sim")
    assert "_sim" not in vars(run)
    assert sim.output is run

    sim.env = EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_2"))
    assert sim.output is not run
    assert sim.output.path_out.name == "sim_2"


def test_from_output_restores_metadata_and_follows_a_moved_folder(tmp_path):
    model = VlasovAmpereOneSpecies(base_units=BaseUnits(x=2.0, B=3.0, n=4.0), mass_number=4.0)
    sim = Simulation(model=model, env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1")))
    os.makedirs(os.path.join(sim.env.path_out, "data"))
    sim._write_run_metadata()

    moved = tmp_path / "moved"
    os.rename(sim.env.path_out, moved)
    restored = Output(moved)

    assert restored.model.to_dict() == model.to_dict()
    assert restored.model.params["mass_number"] == 4.0
    assert float(restored.model.units.t) == float(model.units.t)
    assert restored.domain == sim.domain
    assert restored.path_out == moved.resolve()
    assert restored.grid == sim.grid
    assert restored.derham_opts == sim.derham_opts
    assert sorted(os.listdir(tmp_path)) == ["moved"]


def test_run_writes_only_metadata_and_copies_the_parameter_file(tmp_path):
    params = tmp_path / "params_maxwell.py"
    params.write_text("# a parameter file\n")
    sim = make_sim(tmp_path, params_path=str(params))
    os.makedirs(sim.env.path_out)
    sim._write_run_metadata()
    sim._copy_parameter_file()
    assert sorted(os.listdir(sim.env.path_out)) == ["parameters.py", "run_metadata.json"]
    metadata = json.loads((tmp_path / "sim_1" / "run_metadata.json").read_text())
    assert metadata["model"] == sim.model.to_dict(initial_condition_serializer=sim._serialize_initial_condition)
    assert metadata["mpi_ranks"] == sim.comm_size
    assert metadata["started_at_epoch_s"] == sim.start_time


def test_run_metadata_contains_variables_and_propagator_options(tmp_path):
    sim = make_sim(tmp_path)
    sim.model.em_fields.e_field.save_data = False
    sim.model.propagators.maxwell.options = sim.model.propagators.maxwell.Options(
        algo="explicit",
        solver_params=SolverParameters(tol=1e-6, maxiter=42),
        butcher=ButcherTableau("heun2"),
    )
    os.makedirs(sim.env.path_out)

    sim._write_run_metadata()

    metadata = json.loads((tmp_path / "sim_1" / "run_metadata.json").read_text())
    assert metadata["model"] == sim.model.to_dict(initial_condition_serializer=sim._serialize_initial_condition)
    assert "species" not in metadata
    assert "propagator_options" not in metadata
    assert {
        key: value
        for key, value in metadata["model"]["species"]["em_fields"]["variables"]["e_field"].items()
        if key != "initial_conditions"
    } == {
        "class": "FEECVariable",
        "space": "Hcurl",
        "save_data": False,
        "projection": "commuting",
    }
    assert metadata["model"]["species"]["em_fields"]["variables"]["b_field"]["space"] == "Hdiv"
    options = metadata["model"]["propagator_options"]["maxwell"]
    assert options["algo"] == "explicit"
    assert options["solver_params"]["tol"] == 1e-6
    assert options["solver_params"]["maxiter"] == 42
    assert options["butcher"] == {"algo": "heun2"}


def test_run_metadata_contains_serialized_initial_conditions(tmp_path):
    sim = make_sim(tmp_path)
    velocity = sim.model.em_fields.b_field
    velocity.add_background(FieldsBackground(values=(1.0, 2.0, 3.0)))
    velocity.add_perturbation(perturbations.TorusModesCos(amps=(0.2,)))

    # A nested perturbation inside a summed kinetic distribution exercises the
    # recursive serializer used for PIC initial conditions.
    kinetic_sim = Simulation(
        model=VlasovAmpereOneSpecies(), env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1"))
    )
    perturbation = perturbations.TorusModesCos(amps=(0.3,))
    background = maxwellians.Maxwellian3D(n=(1.0, None))
    kinetic_sim.model.kinetic_ions.var.add_background(background)
    kinetic_sim.model.kinetic_ions.var.add_initial_condition(
        maxwellians.Maxwellian3D(n=(1.0, perturbation)) + background
    )

    metadata = json.loads(sim.to_run_metadata())
    assert metadata["model"]["initial_conditions_schema_version"] == 1
    assert "initial_conditions_schema_version" not in metadata
    assert "initial_conditions" not in metadata
    b_field = metadata["model"]["species"]["em_fields"]["variables"]["b_field"]["initial_conditions"]
    assert b_field["backgrounds"] == {
        "type": "FieldsBackground",
        "params": {"type": "LogicalConst", "values": [1.0, 2.0, 3.0], "variable": None},
    }
    assert b_field["perturbations"]["type"] == "TorusModesCos"

    kinetic = json.loads(kinetic_sim.to_run_metadata())["model"]["species"]["kinetic_ions"]["variables"]["var"][
        "initial_conditions"
    ]
    assert kinetic["backgrounds"]["type"] == "Maxwellian3D"
    assert kinetic["initial_condition"]["type"] == "SumKineticBackground"
    assert kinetic["initial_condition"]["params"]["f1"]["params"]["n"][1]["type"] == "TorusModesCos"


def test_all_builtin_initial_conditions_round_trip():
    initial_conditions = [
        FieldsBackground(values=(1.0, 2.0, 3.0)),
        equils.HomogenSlab(),
        maxwellians.Maxwellian3D(n=(1.0, perturbations.Noise(seed=7))),
        maxwellians.Maxwellian3D() + maxwellians.Maxwellian3D(n=(0.2, None)),
        2.0 * maxwellians.GyroMaxwellian2D(),
    ]

    for module in (perturbations, maxwellians):
        for name, initial_condition_class in vars(module).items():
            if not inspect.isclass(initial_condition_class) or initial_condition_class.__module__ != module.__name__:
                continue
            if name == "CanonicalMaxwellian2D":
                initial_conditions.append(initial_condition_class(equil=equils.AdhocTorus()))
            else:
                initial_conditions.append(initial_condition_class())

    for initial_condition in initial_conditions:
        serialized = Simulation._serialize_initial_condition(initial_condition)
        restored = Simulation._deserialize_initial_condition(serialized)
        assert Simulation._serialize_initial_condition(restored) == serialized, type(initial_condition).__name__


def test_canonical_maxwellian_deprecated_shifted_round_trip():
    """Run metadata written before ``CanonicalMaxwellian2D(shift=...)`` stores ``shifted`` (bool): it still loads."""
    serialized = Simulation._serialize_initial_condition(
        maxwellians.CanonicalMaxwellian2D(equil=equils.AdhocTorus(), shift="B0")
    )
    assert serialized["params"]["shift"] == "B0"

    for shifted, shift in ((True, "B0"), (False, None)):
        old = json.loads(json.dumps(serialized))
        del old["params"]["shift"]
        old["params"]["shifted"] = shifted
        with pytest.warns(DeprecationWarning):
            restored = Simulation._deserialize_initial_condition(old)
        assert restored.shift == shift


def test_run_metadata_embeds_user_function_source(tmp_path):
    sim = Simulation(
        model=VlasovAmpereOneSpecies(), env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1"))
    )
    sim.model.kinetic_ions.var.add_background(maxwellians.Maxwellian3D(n=(user_density_profile, None)))

    density = json.loads(sim.to_run_metadata())["model"]["species"]["kinetic_ions"]["variables"]["var"][
        "initial_conditions"
    ]["backgrounds"]["params"]["n"][0]
    assert density["type"] == "python_function"
    assert density["name"] == "user_density_profile"
    assert "def user_density_profile" in density["source"]
    assert len(density["source_sha256"]) == 64


def test_user_function_referencing_module_globals_round_trips():
    serialized = Simulation._serialize_initial_condition(user_profile_with_globals)
    assert set(serialized["globals"]) == {"PROFILE_INNER", "user_radial_step"}
    assert set(serialized["globals"]["user_radial_step"]["globals"]) == {"PROFILE_INNER", "PROFILE_OUTER", "np"}

    restored = Simulation._deserialize_initial_condition(json.loads(json.dumps(serialized)))
    assert restored(0.5, 0.0, 0.0) == user_profile_with_globals(0.5, 0.0, 0.0)
    assert restored(0.9, 0.0, 0.0) == user_profile_with_globals(0.9, 0.0, 0.0)


def test_struphy_class_wrapping_user_function_round_trips():
    from struphy.initial.base import GenericPerturbation

    serialized = Simulation._serialize_initial_condition(GenericPerturbation(user_profile_with_globals))
    assert serialized["module"] == "struphy.initial.base"
    assert "source" not in serialized

    restored = Simulation._deserialize_initial_condition(json.loads(json.dumps(serialized)))
    assert isinstance(restored, GenericPerturbation)
    assert restored(0.5, 0.0, 0.0) == user_profile_with_globals(0.5, 0.0, 0.0)


def test_from_output_restores_embedded_initial_condition_source(tmp_path, monkeypatch):
    path_out = tmp_path / "sim_1"
    path_out.mkdir()
    sim = Simulation(
        model=VlasovAmpereOneSpecies(), env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1"))
    )
    sim.model.kinetic_ions.var.add_background(maxwellians.Maxwellian3D(n=(user_density_profile, None)))
    sim.to_run_metadata(str(path_out / "run_metadata.json"))

    restored = Simulation.from_output(path_out)
    density = restored.model.kinetic_ions.var.backgrounds.params["n"][0]
    assert density(0.2, 0.3, 0.4) == user_density_profile(0.2, 0.3, 0.4)

    restored_from_file = Simulation.from_file(path_out / "run_metadata.json")
    assert restored_from_file.model.kinetic_ions.var.backgrounds.params["n"][0](0.2, 0.3, 0.4) == 1.0

    def simulation_init_must_not_run(*args, **kwargs):
        raise AssertionError("Output must not instantiate Simulation")

    monkeypatch.setattr(Simulation, "__init__", simulation_init_must_not_run)
    output = Output(path_out)
    density_from_output = output.initial_conditions["kinetic_ions"]["var"]["backgrounds"].params["n"][0]
    assert density_from_output(0.2, 0.3, 0.4) == 1.0
    assert output.model.kinetic_ions.var.backgrounds.params["n"][0](0.2, 0.3, 0.4) == 1.0
    saved = output.metadata["model"]["species"]["kinetic_ions"]["variables"]["var"]["initial_conditions"]
    assert saved["backgrounds"]["params"]["n"][0]["name"] == "user_density_profile"


def test_from_output_restores_user_perturbation_subclasses_and_callable_objects(tmp_path):
    path_out = tmp_path / "sim_1"
    path_out.mkdir()
    sim = Simulation(
        model=VlasovAmpereOneSpecies(), env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1"))
    )
    perturbation = UserCosinePerturbation(amplitude=0.25)
    sim.model.em_fields.e_field.add_perturbation(perturbation)
    sim.model.kinetic_ions.var.add_background(maxwellians.Maxwellian3D(n=(UserCallableProfile(1.5), None)))
    sim.to_run_metadata(str(path_out / "run_metadata.json"))

    restored = Simulation.from_output(path_out)
    restored_perturbation = restored.model.em_fields.e_field.perturbations
    restored_profile = restored.model.kinetic_ions.var.backgrounds.params["n"][0]
    assert isinstance(restored_perturbation, Perturbation)
    assert type(restored_perturbation).__name__ == "UserCosinePerturbation"
    assert restored_perturbation(0.0, 0.0, 0.0) == 0.25
    assert restored_profile(np.array([[0.2, 0.3, 0.4]])) == 1.5


def test_versioned_initial_conditions_round_trip_allocates_and_runs_one_step(tmp_path):
    sim = Simulation(
        model=LinearMHD(),
        equil=equils.HomogenSlab(),
        env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1")),
    )
    sim.model.mhd.velocity.add_background(FieldsBackground(type="FluidEquilibrium", variable="uv"))
    sim.model.propagators.shear_alf.options = sim.model.propagators.shear_alf.Options()
    sim.model.propagators.sound.options = sim.model.propagators.sound.Options()
    os.makedirs(sim.env.path_out)
    sim.to_run_metadata(os.path.join(sim.env.path_out, "run_metadata.json"))

    restored = Simulation.from_output(sim.env.path_out)
    assert restored.model.mhd.velocity.backgrounds == sim.model.mhd.velocity.backgrounds
    assert restored._deserialize_initial_condition(sim.equil.to_dict()) == sim.equil
    restored.run(one_time_step=True)


def test_restart_restores_sph_markers(tmp_path, monkeypatch):
    sim = Simulation(
        model=ColdEulerSPH(),
        env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1")),
        time_opts=Time(dt=0.02, Tend=0.02),
        domain=domains.Cuboid(),
        equil=equils.HomogenSlab(),
        grid=grids.TensorProductGrid(num_elements=(4, 4, 1)),
    )
    sim.model.fluid.set_markers(loading_params=LoadingParameters(Np=100), sorting_params=SortingParameters())
    sim.model.propagators.push_eta.options = sim.model.propagators.push_eta.Options()
    sim.model.propagators.push_v.potential = sim.equil.p0
    sim.model.propagators.push_v.options = sim.model.propagators.push_v.Options()
    sim.model.fluid.var.add_background(equils.ConstantVelocity(ux=1.0, uy=0.5))
    sim.run()

    with h5py.File(sim.data.file_path, "r") as file:
        saved = file["restart/fluid"][-1]

    restored = {}
    initialize_from_restart = Simulation._initialize_from_restart

    def spy(self, data):
        initialize_from_restart(self, data)
        restored["markers"] = self.model.fluid.var.particles.markers.copy()

    monkeypatch.setattr(Simulation, "_initialize_from_restart", spy)
    sim.env.restart = True
    sim.time_opts.Tend += sim.time_opts.dt
    sim.run()

    valid = saved[0] != -1.0
    assert np.array_equal(restored["markers"][:6, valid], saved[:6, valid])


def test_sph_with_fluid_equilibrium_without_magnetic_field(tmp_path):
    # push_vxb of the SPH models does nothing for a fluid equilibrium without magnetic field (no b2)
    sim = Simulation(
        model=ColdEulerSPH(),
        env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1")),
        time_opts=Time(dt=0.02, Tend=0.02),
        domain=domains.Cuboid(),
        equil=equils.ConstantVelocity(ux=1.0),
        grid=grids.TensorProductGrid(num_elements=(4, 4, 1)),
    )
    sim.model.fluid.set_markers(loading_params=LoadingParameters(Np=100), sorting_params=SortingParameters())
    sim.model.fluid.var.add_background(equils.ConstantVelocity(ux=1.0, uy=0.5))
    sim.run()
    assert sim.model.propagators.push_vxb._no_field


def test_output_of_run_with_renamed_model_and_species(tmp_path):
    # an output written before PressureLessSPH was renamed ColdEulerSPH (and its species cold_fluid to fluid)
    sim = Simulation(
        model=ColdEulerSPH(),
        env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1")),
        time_opts=Time(dt=0.02, Tend=0.04),
        domain=domains.Cuboid(),
        grid=grids.TensorProductGrid(num_elements=(4, 4, 1)),
    )
    sim.model.fluid.set_markers(loading_params=LoadingParameters(Np=100), sorting_params=SortingParameters())
    sim.model.fluid.var.add_background(equils.ConstantVelocity(ux=1.0, uy=0.5))
    sim.run()

    path_metadata = os.path.join(sim.env.path_out, "run_metadata.json")
    with open(path_metadata) as stream:
        metadata = json.load(stream)
    metadata["model"]["model"] = "PressureLessSPH"
    metadata["model"]["species"]["cold_fluid"] = metadata["model"]["species"].pop("fluid")
    with open(path_metadata, "w") as stream:
        json.dump(metadata, stream)
    with h5py.File(sim.data.file_path, "a") as file:
        file.move("kinetic/fluid", "kinetic/cold_fluid")

    output = Output(sim.env.path_out)
    assert type(output.model) is ColdEulerSPH
    assert output.model.fluid.var.backgrounds.params["ux"] == 1.0
    output.pproc()


def test_run_metadata_names_variable_keys_in_propagator_options(tmp_path):
    sim = Simulation(model=Poisson(), env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1")))
    variable = sim.model.em_fields.source
    sim.model.propagators.poisson.options.filter_params = {variable: FilterParameters("fourier_in_tor", (1, 2))}

    metadata = json.loads(sim.to_run_metadata())
    assert metadata["model"] == sim.model.to_dict(initial_condition_serializer=sim._serialize_initial_condition)

    assert metadata["model"]["species"]["em_fields"]["variables"]["source"]["space"] == "H1"
    assert metadata["model"]["propagator_options"]["poisson"]["filter_params"] == {
        "em_fields.source": {
            "use_filter": "fourier_in_tor",
            "modes": [1, 2],
            "repeat": 1,
            "alpha": 0.5,
            "k_perp_min": None,
            "n_max": None,
        }
    }


def test_cold_plasma_vlasov_species_and_variables_own_their_metadata(tmp_path):
    model = ColdPlasmaVlasov(
        charge_number=-2,
        mass_number=0.25,
        alpha=3.0,
        epsilon=0.5,
        hot_mass_number=0.125,
        hot_epsilon=0.75,
    )
    model.hot_electrons.set_markers(loading_params=LoadingParameters(Np=1234))
    model.hot_electrons.var.save_data = False
    sim = Simulation(model=model, env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1")))

    species = json.loads(sim.to_run_metadata())["model"]["species"]

    assert species == model.to_dict(initial_condition_serializer=sim._serialize_initial_condition)["species"]
    assert species["electrons"]["class"] == "Electrons"
    assert species["electrons"]["charge_number"] == -2
    assert species["electrons"]["mass_number"] == 0.25
    assert species["electrons"]["alpha"] == 3.0
    assert species["electrons"]["epsilon"] == 0.5
    assert species["electrons"]["variables"]["current"]["initial_conditions"] == {
        "backgrounds": None,
        "perturbations": None,
    }
    assert species["hot_electrons"]["loading_params"]["Np"] == 1234
    assert species["hot_electrons"]["variables"]["var"]["initial_conditions"]["initial_condition"] is None
    assert species["hot_electrons"]["variables"]["var"]["save_data"] is False


def test_from_output_never_executes_the_parameter_file(tmp_path):
    sim = make_sim(tmp_path, time_opts=Time(dt=0.123))
    os.makedirs(os.path.join(sim.env.path_out, "data"))
    sim._write_run_metadata()
    with open(os.path.join(sim.env.path_out, "parameters.py"), "w") as stream:
        stream.write("raise RuntimeError('the parameter file was executed')\n")
    assert Simulation.from_output(sim.env.path_out).time_opts.dt == 0.123


def test_from_output_requires_run_metadata(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_metadata.json"):
        Simulation.from_output(tmp_path)


def test_processing_from_moved_output(tmp_path):
    sim = make_sim(tmp_path, grid=None, derham_opts=None, time_opts=Time(dt=0.123))
    os.makedirs(os.path.join(sim.env.path_out, "data"))
    sim.to_run_metadata(os.path.join(sim.env.path_out, "run_metadata.json"), mpi_ranks=3)
    with h5py.File(os.path.join(sim.env.path_out, "data", "data_proc0.hdf5"), "w") as data:
        data.create_dataset("time/value", data=[0.0, 0.123])
    moved = tmp_path / "moved"
    os.rename(sim.env.path_out, moved)
    products = moved / "post_processing"
    products.mkdir()
    sentinel = products / "existing.txt"
    sentinel.write_text("keep until processing")

    processor = Output(moved)

    assert processor.path_out == moved
    assert processor.model.to_dict() == sim.model.to_dict()
    assert processor.domain == sim.domain
    assert processor.mpi_ranks == 3
    assert sentinel.read_text() == "keep until processing"
    assert Output(moved).time_opts.dt == 0.123
    assert processor.pproc(create_vtk=False)
    assert is_processed(moved)


@pytest.mark.parametrize("n_markers", [0, 1e-6])
def test_kinetic_run_without_saved_markers_runs_and_processes(tmp_path, n_markers):
    model = VlasovAmpereOneSpecies()
    binplot = BinningPlot(slice="e1_v1", n_bins=(8, 8), ranges=((0.0, 1.0), (-5.0, 5.0)))
    model.kinetic_ions.set_markers(
        loading_params=LoadingParameters(ppc=5, seed=1234),
        saving_params=SavingParameters(n_markers=n_markers, binning_plots=(binplot,)),
    )
    model.propagators.push_eta.options = model.propagators.push_eta.Options()
    model.propagators.coupling_va.options = model.propagators.coupling_va.Options()
    model.initial_poisson.options = model.initial_poisson.Options(stab_mat="M0")
    model.kinetic_ions.var.add_background(maxwellians.Maxwellian3D(n=(1.0, None)))
    sim = Simulation(
        model=model,
        env=EnvironmentOptions(path_out=os.path.join(str(tmp_path), "sim_1")),
        time_opts=Time(dt=0.05, Tend=0.05),
        domain=domains.Cuboid(r1=12.56),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 1)),
        derham_opts=DerhamOptions(degree=(2, 1, 1)),
    )
    sim.run()

    with h5py.File(os.path.join(sim.env.path_out, "data", "data_proc0.hdf5"), "r") as data:
        assert "markers" not in data["kinetic/kinetic_ions"]

    out = Output(sim.env.path_out)
    assert out.pproc(create_vtk=False)
    assert "kinetic_ions" not in out.orbit_catalog
    assert np.asarray(out.evaluate("kinetic_ions/f")).shape == (2, 8, 8)
