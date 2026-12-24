import io
import math
import time

import numpy as np
import pytest

from struphy.utils import progress
from struphy.utils.progress import ProgressLogger, format_duration, format_value, progress_mode


def _logger(n_steps=100, **kwargs):
    stream = io.StringIO()
    kwargs.setdefault("deadline", math.inf)
    log = ProgressLogger(n_steps, rank=0, stream=stream, **kwargs)
    return log, stream


@pytest.mark.mpi_skip
def test_format_helpers():
    assert format_duration(3930.4) == "01:05:30"
    assert format_duration(90000) == "1-01:00:00"
    assert format_duration(float("nan")) == "--:--:--"
    assert format_value(14) == "14"
    assert format_value(np.int64(3)) == "3"
    assert format_value(1.5) == "1.500e+00"
    assert format_value(np.float32(2.0)) == "2.000e+00"
    assert format_value(np.array([0.25])) == "2.500e-01"
    assert format_value(1 + 2j) == "1.000e+00+2.000e+00j"
    assert format_value(True) == "True"
    assert format_value("fgmres") == "fgmres"


@pytest.mark.mpi_skip
def test_progress_mode(monkeypatch):
    monkeypatch.setenv("STRUPHY_PROGRESS", "none")
    assert progress_mode() == "none"
    monkeypatch.setenv("STRUPHY_PROGRESS", "Lines")
    assert progress_mode() == "lines"
    monkeypatch.delenv("STRUPHY_PROGRESS")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(progress.sys, "stdout", io.StringIO())
    if "ipykernel" not in progress.sys.modules:
        assert progress_mode() == "lines"

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(progress.sys, "stdout", Terminal())
    assert progress_mode() == "bar"
    # in a SLURM batch job, lines even if stdout looks like a terminal; a bar in `srun --pty`
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    assert progress_mode() == "lines"
    monkeypatch.setenv("SLURM_PTY_PORT", "4242")
    assert progress_mode() == "bar"


@pytest.mark.mpi_skip
def test_slurm_deadline(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(int(time.time()) + 3600))
    assert abs(progress.slurm_deadline() - time.time() - 3600) < 5
    for bogus in ("0", "1e300", "unlimited"):
        monkeypatch.setenv("SLURM_JOB_END_TIME", bogus)
        assert progress.slurm_deadline() is None


@pytest.mark.mpi_skip
def test_lines_growth_drift_and_finish():
    """Lines at the first step, every 10 % of the steps and the last step; growth rate and drift are right."""
    gamma = 0.01
    log, stream = _logger(n_steps=100, every_sec=1e9, every_frac=0.1, growth=["amp"], drift=["en"])
    log.header(title="test run", grid=[8, 8, 1])
    written = []
    for step in range(1, 101):
        t = 0.5 * step
        written.append(log.step(step, t, amp=1e-5 * np.exp(gamma * t), en=1.0 + 1e-6 * step, its=7))
    assert log.finish(fitted=0.0101) == "DONE"

    out = stream.getvalue().splitlines()
    assert out[0] == "# test run"
    assert any(line.startswith("# grid") and "[8, 8, 1]" in line for line in out)
    steps = [line for line in out if line.startswith("step")]
    assert [i + 1 for i, w in enumerate(written) if w] == [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert len(steps) == 11
    assert steps[0].startswith("step   1/100   1% t=5.000e-01 | amp=")
    assert "its=7" in steps[-1]
    # growth rate between two lines and relative drift of the energy
    g = float(steps[-1].split("gamma(amp)=")[1].split()[0])
    assert abs(g - gamma) < 1e-6
    d = float(steps[-1].split("d(en)=")[1].split()[0])
    assert abs(d - 99e-6) < 1e-6
    assert "ETA" in steps[0] and "ETA" not in steps[-1]
    assert out[-1].startswith("DONE: 100/100 steps in ") and "fitted 1.010e-02" in out[-1]


@pytest.mark.mpi_skip
def test_time_based_lines_and_remembered_values():
    log, stream = _logger(n_steps=1000, every_sec=0.0, every_frac=0.0)
    log.step(1, 1.0, en=2.0)
    log.step(2, 2.0)  # en not passed: its last value is shown
    lines = stream.getvalue().splitlines()
    assert len(lines) == 2
    assert "en=2.000e+00" in lines[1]


@pytest.mark.mpi_skip
def test_nonfinite_warning_and_status():
    log, stream = _logger(n_steps=10, every_sec=1e9)
    log.step(1, amp=1.0)
    log.step(2, amp=float("nan"))
    log.step(3, amp=float("nan"))
    assert log.nonfinite
    assert log.finish() == "NAN"
    out = stream.getvalue()
    assert out.count("WARNING: step 2: amp = nan") == 1
    assert "WARNING: step 3" not in out
    assert out.splitlines()[-1].startswith("NAN: 3/10 steps")


@pytest.mark.mpi_skip
def test_deadline_warning():
    log, stream = _logger(n_steps=1000, every_sec=0.0, deadline=time.time() + 1.0)
    log.step(1)
    time.sleep(0.02)
    log.step(2)
    log.step(3)
    out = stream.getvalue()
    assert out.count("WARNING: estimated end of the run") == 1
    assert "after the time limit of the job" in out


@pytest.mark.mpi_skip
def test_restart_and_not_enabled():
    log, stream = _logger(n_steps=10, step_start=50, every_frac=0.5, every_sec=1e9)
    for step in range(51, 61):
        log.step(step)
    log.finish("STOPPED")
    lines = stream.getvalue().splitlines()
    assert lines[0].startswith("step 51/60  10%")
    assert lines[-1].startswith("STOPPED: 10/10 steps")

    # other ranks and disabled loggers write nothing but still track values
    for kwargs in ({"rank": 1}, {"rank": 0, "enabled": False}):
        stream = io.StringIO()
        log = ProgressLogger(5, stream=stream, **kwargs)
        log.header(title="x")
        assert not log.step(1, amp=float("inf"))
        assert log.finish() == "NAN"
        assert stream.getvalue() == ""


@pytest.mark.mpi_skip
def test_reference_and_arrays_updated_in_place():
    """Values are copied: an array updated in place by the caller keeps the right growth rate and drift."""
    log, stream = _logger(n_steps=4, every_sec=1e9, every_frac=0.25, growth=["amp"], drift=["en"])
    amp, en = np.array([1.0]), np.array([1.0])
    log.reference(t=0.0, amp=amp, en=en)
    for step in range(1, 5):
        amp *= 2.0
        en += 0.01
        log.step(step, float(step), amp=amp, en=en, name="x")
    steps = [line for line in stream.getvalue().splitlines() if line.startswith("step")]
    assert len(steps) == 4
    for line in steps:
        assert abs(float(line.split("gamma(amp)=")[1].split()[0]) - math.log(2.0)) < 1e-3
    assert "d(en)=+1.0e-02" in steps[0] and "d(en)=+4.0e-02" in steps[-1]


@pytest.mark.mpi_skip
def test_hidden_values_still_checked():
    log, stream = _logger(n_steps=3, every_sec=0.0, show_values=False, drift=["en"])
    log.step(1, en=1.0)
    log.step(2, en=float("nan"))
    assert log.finish() == "NAN"
    out = stream.getvalue()
    assert "en=" not in out and "WARNING: step 2: en = nan" in out


@pytest.mark.mpi_skip
def test_no_deadline_warning_from_first_line_and_finish_without_steps():
    log, stream = _logger(n_steps=10**6, every_sec=0.0, deadline=time.time() + 3600)
    time.sleep(0.01)  # a slow first step: 10 ms x 1e6 steps would exceed the deadline
    log.step(1)
    assert "WARNING" not in stream.getvalue()

    log, stream = _logger(n_steps=10)
    log.finish()
    assert stream.getvalue().splitlines() == [stream.getvalue().splitlines()[-1]]
    assert stream.getvalue().startswith("DONE: 0/10 steps")


@pytest.mark.mpi_skip
def test_growth_rate_uses_sample_times_and_finish_once():
    """A value not passed in every step keeps its sample time (exp(t) passed at t=1 and t=3 only: gamma = 1)."""
    log, stream = _logger(n_steps=3, every_sec=0.0, growth=["amp"])
    log.step(1, 1.0, amp=math.exp(1.0))
    log.step(2, 2.0)
    log.step(3, 3.0, amp=math.exp(3.0))
    steps = [line for line in stream.getvalue().splitlines() if line.startswith("step")]
    assert "gamma(amp)" not in steps[1]  # no new sample since the last line
    assert abs(float(steps[2].split("gamma(amp)=")[1].split()[0]) - 1.0) < 1e-3
    assert log.finish("NAN") == "NAN"
    assert log.finish() == "NAN"
    assert stream.getvalue().count("NAN:") == 1
