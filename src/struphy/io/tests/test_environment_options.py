import dataclasses
import inspect

import pytest

from struphy.io.options import EnvironmentOptions

# pure Python options handling, no parallel code involved
pytestmark = pytest.mark.mpi_skip


def test_path_out_is_absolute_and_resolved_at_creation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = EnvironmentOptions()
    assert env.path_out == str(tmp_path / "sim_1")
    env = EnvironmentOptions(path_out="runs/case_a")
    monkeypatch.chdir(tmp_path.parent)
    assert env.path_out == str(tmp_path / "runs" / "case_a")
    assert EnvironmentOptions(path_out=tmp_path / "abs").path_out == str(tmp_path / "abs")


def test_deprecated_out_folders_and_sim_folder(tmp_path, monkeypatch):
    with pytest.warns(FutureWarning):
        env = EnvironmentOptions(out_folders=str(tmp_path), sim_folder="case_b")
    assert env.path_out == str(tmp_path / "case_b")
    monkeypatch.chdir(tmp_path)
    with pytest.warns(FutureWarning):
        assert EnvironmentOptions(sim_folder="case_c").path_out == str(tmp_path / "case_c")
    with pytest.warns(FutureWarning):
        assert EnvironmentOptions(out_folders=str(tmp_path / "x")).path_out == str(tmp_path / "x" / "sim_1")
    for path_out in ("a", "sim_1"):
        with pytest.raises(ValueError):
            EnvironmentOptions(path_out=path_out, sim_folder="b")


def test_serialization_and_replace(tmp_path):
    env = EnvironmentOptions(path_out=str(tmp_path / "run"), save_step=2)
    dct = env.to_dict()
    assert "out_folders" not in dct and "sim_folder" not in dct
    assert EnvironmentOptions.from_dict(dct) == env
    moved = dataclasses.replace(env, path_out=str(tmp_path / "moved"))
    assert moved.path_out == str(tmp_path / "moved") and moved.save_step == 2
    assert "path_out" in env.__repr_no_defaults__() and "out_folders" not in repr(env)
    # generate_script writes the repr into a params file, which must rebuild the same options
    namespace = {"EnvironmentOptions": EnvironmentOptions}
    assert eval(env.__repr_no_defaults__(), namespace) == env
    assert eval(repr(env), namespace) == env


def test_from_dict_reads_old_metadata(tmp_path, recwarn):
    old = {"out_folders": str(tmp_path), "sim_folder": "old_run", "restart": False, "save_step": 3}
    env = EnvironmentOptions.from_dict(old)
    assert env.path_out == str(tmp_path / "old_run") and env.save_step == 3
    assert not [w for w in recwarn if issubclass(w.category, (DeprecationWarning, FutureWarning))]


def test_simulation_default_env_is_not_built_at_import():
    from struphy.simulation.sim import Simulation

    # an EnvironmentOptions() default argument would resolve path_out in the directory of the import
    assert inspect.signature(Simulation.__init__).parameters["env"].default is None
