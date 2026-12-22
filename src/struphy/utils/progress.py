"""Progress output of time loops: bars for terminals, compact lines for log files.

``tqdm`` writes to ``sys.stderr`` by default, which pollutes the ``.err`` files of
batch jobs on clusters with normal progress output. Import ``tqdm`` from here instead
of from the ``tqdm`` package to send the bars to stdout.

In a batch job, stdout is a file (e.g. the ``.out`` file of SLURM) and a progress bar is of
little use there: :class:`ProgressLogger` writes a line every few minutes instead, with the
step, time, chosen values (amplitudes, scalars, solver iterations), their growth rates and
relative drifts, the wall time per step, the estimated remaining time and warnings (values that
are not finite, an end of the run after the time limit of the job).
"""

import functools
import json
import math
import numbers
import os
import socket
import sys
import time
from collections.abc import Iterable
from datetime import datetime

from tqdm import tqdm as _tqdm

tqdm = functools.partial(_tqdm, file=sys.stdout)


def progress_mode() -> str:
    """How time loops show their progress: ``"bar"``, ``"lines"`` or ``"none"``.

    The environment variable ``STRUPHY_PROGRESS`` sets the mode. Otherwise it is ``"bar"`` in a Jupyter
    notebook, ``"lines"`` in a SLURM batch job (also if the ranks see a terminal) or if stdout is a file or a
    pipe, and ``"bar"`` in a terminal (including ``srun --pty``). Note that ``mpirun`` (Open MPI) gives the ranks
    a terminal even if its own output goes to a file: set ``STRUPHY_PROGRESS=lines`` for ``mpirun ... > run.out``
    outside SLURM.
    """
    mode = os.environ.get("STRUPHY_PROGRESS", "").strip().lower()
    if mode in ("bar", "lines", "none"):
        return mode
    if "ipykernel" in sys.modules:
        return "bar"
    try:
        isatty = sys.stdout.isatty()
    except (AttributeError, ValueError):
        isatty = False
    if os.environ.get("SLURM_JOB_ID") and not os.environ.get("SLURM_PTY_PORT"):
        return "lines"
    return "bar" if isatty else "lines"


def format_duration(seconds: float) -> str:
    """``seconds`` as ``[d-]hh:mm:ss``, e.g. ``01:05:30``."""
    if not math.isfinite(seconds):
        return "--:--:--"
    seconds = int(round(max(0.0, seconds)))
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    out = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{days}-{out}" if days else out


def _scalar(value):
    """A number as a Python scalar (0-d and size-1 arrays and NumPy scalars via ``item()``)."""
    if hasattr(value, "item") and getattr(value, "size", 1) == 1:
        return value.item()
    return value


def format_value(value) -> str:
    """Compact text of a value of a progress line: integers as they are, real and complex numbers with 3 decimals."""
    value = _scalar(value)
    if isinstance(value, bool) or not isinstance(value, numbers.Number):
        return str(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return f"{float(value):.3e}"
    value = complex(value)
    return f"{value.real:.3e}{value.imag:+.3e}j"


def slurm_deadline() -> float | None:
    """End of the time limit of the SLURM job (Unix time), from ``SLURM_JOB_END_TIME``; None outside SLURM."""
    value = os.environ.get("SLURM_JOB_END_TIME")
    try:
        deadline = float(value)
    except (TypeError, ValueError):
        return None
    # ignore values that are no plausible time (e.g. 0 or "unlimited" encoded as a huge number)
    return deadline if time.time() - 1e7 < deadline < time.time() + 1e8 else None


def installed_code_info() -> str:
    """Version and commit of the running Struphy, e.g. ``struphy 3.6.3 (commit 1a2b3c4d5e, dirty)``.

    The commit is that of the git checkout of an editable install, or the one recorded by pip for an
    install from a git URL (``pip install git+...@<commit>``). Runs short ``git`` subprocesses.
    """
    import importlib.metadata

    from struphy.utils.utils import code_info

    info = code_info()
    commit, dirty = info.get("git_commit"), info.get("git_dirty")
    if commit is None:
        try:
            direct_url = importlib.metadata.distribution("struphy").read_text("direct_url.json")
            commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id") if direct_url else None
        except Exception:
            commit = None
    out = f"struphy {info.get('version')}"
    if commit:
        out += f" (commit {commit[:10]}{', dirty' if dirty else ''})"
    feec = info.get("feectools_version")
    if feec:
        out += f", feectools {feec}"
    return out


class ProgressLogger:
    """Compact progress lines of a time loop, for runs whose output goes to a file (batch jobs).

    Call :meth:`header` once before the loop, :meth:`step` after every time step and :meth:`finish` after
    the loop. Only one rank writes (rank 0 by default); the logger does no MPI communication, so the
    values passed to :meth:`step` must already be the global ones (e.g. scalars after a reduction), and
    :meth:`step` may be called on all ranks or on the writing rank only. A progress line looks like::

        step  1200/6000  20% t=2.400e+03 | amp=3.215e-05 gamma(amp)=+1.210e-03 en_tot=1.003e+00 d(en_tot)=+3.1e-06 | 0.82 s/step, elapsed 00:16:24, ETA 01:05:36, rss0 1.2 GB

    Lines start with ``#`` (header), ``step``, ``WARNING:`` or the final status (``DONE``, ``NAN``,
    ``STOPPED``), so ``grep -h "^DONE\\|^NAN\\|^WARNING" logs/*.out`` summarizes a job array.

    Parameters
    ----------
    n_steps : int
        Number of time steps of this run (without the steps before a restart).

    comm : optional
        Communicator; only its rank 0 writes, and the header shows its size.

    rank : int, optional
        Rank of this process (instead of ``comm``). If both are None, the rank is that of
        ``MPI.COMM_WORLD`` under an MPI launcher and 0 otherwise.

    every_sec : float
        Write a progress line at least this often (wall time in seconds) ...

    every_frac : float
        ... and at the multiples of ``every_frac * n_steps`` steps (counted from ``step_start``). The
        first and the last step are always written.

    growth : iterable of str
        Keys of :meth:`step` values whose growth rate ``d ln|value| / dt`` (between two progress lines)
        is shown, e.g. a mode amplitude. Needs the time ``t`` in :meth:`step`.

    drift : iterable of str
        Keys of :meth:`step` values whose relative change ``(value - value_0) / |value_0|`` to the first
        value (passed to :meth:`reference` or :meth:`step`) is shown, e.g. a conserved energy.

    deadline : float, optional
        End of the time limit of the job (Unix time); warn once if the estimated end of the run lies
        after it. Default: ``SLURM_JOB_END_TIME`` (set by SLURM); ``math.inf`` for none.

    step_start : int
        Index of the first step (e.g. after a restart); the step numbers passed to :meth:`step` count
        from here.

    stream : optional
        Where to write; ``sys.stdout`` by default. Every write is flushed.

    enabled : bool
        If False, write nothing (e.g. when the run shows a progress bar instead).

    show_values : bool
        If False, the values are checked (not finite, drift) but not shown in the progress lines.
    """

    def __init__(
        self,
        n_steps: int,
        *,
        comm=None,
        rank: int | None = None,
        every_sec: float = 300.0,
        every_frac: float = 0.02,
        growth: Iterable[str] = (),
        drift: Iterable[str] = (),
        deadline: float | None = None,
        step_start: int = 0,
        stream=None,
        enabled: bool = True,
        show_values: bool = True,
    ):
        self.n_steps = int(n_steps)
        self.every_sec = float(every_sec)
        self.every_steps = max(1, int(round(every_frac * self.n_steps))) if every_frac > 0 else None
        self.growth = tuple(growth)
        self.drift = tuple(drift)
        deadline = slurm_deadline() if deadline is None else float(deadline)
        self.deadline = deadline if deadline is not None and math.isfinite(deadline) else None
        self.step_start = int(step_start)
        self._stream = stream
        self._comm = comm
        self._rank = int(rank) if rank is not None else self._get_rank(comm)
        self.enabled = bool(enabled) and self._rank == 0
        self.show_values = bool(show_values)

        self.t_wall_start = time.time()
        self.status = None
        self.nonfinite = False
        self._values = {}
        self._first = {}
        self._warned = set()
        self._last = None  # (step, t, wall, values) of the last progress line
        self._step = self.step_start
        self._t = None
        self._t_window = self.t_wall_start  # start of the timing window of the first line
        self._sampled = {}  # time at which each value was passed
        self._finished = False

    @staticmethod
    def _get_rank(comm) -> int:
        if comm is not None:
            return comm.Get_rank()
        from maybempi import launched_under_mpi

        if not launched_under_mpi():
            return 0
        from maybempi import MPI

        return MPI.COMM_WORLD.Get_rank()

    # ------------------------------------------------------------------
    def write(self, line: str = ""):
        """Write a line (writing rank only) and flush."""
        if not self.enabled:
            return
        stream = self._stream if self._stream is not None else sys.stdout
        print(line, file=stream, flush=True)

    def warn(self, message: str, key: str | None = None):
        """Write ``WARNING: <message>``; with a ``key``, only the first time for that key."""
        if key is not None:
            if key in self._warned:
                return
            self._warned.add(key)
        self.write(f"WARNING: {message}")

    def header(self, title: str | None = None, **items):
        """Lines starting with ``#``: the code version, host, job, ranks, time limit, and ``items``.

        Call it on all ranks or on the writing rank (it only reads the environment, no communication).
        """
        if not self.enabled:
            return
        lines = []
        if title:
            lines.append(f"# {title}")
        lines.append(f"# {installed_code_info()}, python {sys.executable}")
        job = os.environ.get("SLURM_JOB_ID")
        if os.environ.get("SLURM_ARRAY_JOB_ID"):
            job = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}"
        size = self._comm.Get_size() if self._comm is not None else None
        line = f"# host {socket.gethostname()}"
        if job:
            line += f", job {job}"
        if size is not None:
            line += f", {size} ranks"
        line += f", started {datetime.fromtimestamp(self.t_wall_start):%Y-%m-%d %H:%M:%S}"
        lines.append(line)
        if self.deadline is not None:
            lines.append(
                f"# time limit ends {datetime.fromtimestamp(self.deadline):%Y-%m-%d %H:%M:%S}"
                f" (in {format_duration(self.deadline - time.time())})"
            )
        lines.append(f"# steps {self.n_steps}" + (f" (from step {self.step_start})" if self.step_start else ""))
        width = max((len(k) for k in items), default=0)
        for key, value in items.items():
            lines.append(f"# {key.ljust(width)} : {value}")
        self.write("\n".join(lines))
        # the timing of the first line starts here (the header runs git subprocesses)
        self._t_window = time.time()

    def reference(self, t: float | None = None, **values):
        """Record values before the first step (e.g. the initial energy), without writing a line.

        They are the reference of the relative changes (``drift``) and of the first growth rates.
        """
        self._record(self.step_start, values, t)
        if self._last is None:
            self._last = (self.step_start, self._t_window, t, dict(self._values), dict(self._sampled))

    # ------------------------------------------------------------------
    def step(self, step: int, t: float | None = None, force: bool = False, **values) -> bool:
        """Record the state after a time step and write a progress line if one is due.

        Parameters
        ----------
        step : int
            Number of the step just done, counted from ``step_start`` + 1 to ``step_start + n_steps``.

        t : float, optional
            Time after the step (needed for growth rates).

        force : bool
            Write a progress line even if none is due.

        **values
            Values to show (numbers, None to skip). They are remembered: a value not passed in this call
            shows its last value (e.g. scalars that are computed only every few steps).

        Returns
        -------
        bool
            Whether a progress line was written (always False on the ranks that don't write).
        """
        self._step = int(step)
        now = time.time()
        self._record(step, values, t)
        self._t = t

        if not self.enabled:
            return False
        done = self._step - self.step_start
        last_step, last_wall = (self.step_start, self._t_window) if self._last is None else self._last[:2]
        due = (
            force
            or last_step == self.step_start
            or done >= self.n_steps
            or (self.every_steps is not None and done % self.every_steps == 0)
            or now - last_wall >= self.every_sec
        )
        if not due:
            return False
        self.write(self._line(now))
        self._check_deadline(now)
        return True

    def _record(self, step, values: dict, t):
        """Store the values (as Python scalars, i.e. copies of size-1 arrays) with their time and check them."""
        for key, value in values.items():
            if value is None:
                continue
            value = _scalar(value)
            self._values[key] = value
            self._sampled[key] = t
            if not _is_finite(value):
                self.nonfinite = True
                self.warn(f"step {step}: {key} = {value}", key=f"nonfinite {key}")
            elif key in self.drift and key not in self._first:
                self._first[key] = value

    def _line(self, now: float) -> str:
        done = self._step - self.step_start
        width = len(str(self.step_start + self.n_steps))
        pct = 100.0 * done / self.n_steps if self.n_steps > 0 else 100.0
        line = f"step {str(self._step).rjust(width)}/{self.step_start + self.n_steps} {pct:3.0f}%"
        if self._t is not None:
            line += f" t={float(self._t):.3e}"

        parts = []
        for key, value in self._values.items():
            if self.show_values:
                parts.append(f"{key}={format_value(value)}")
            if key in self.growth:
                gamma = self._growth_rate(key, value)
                if gamma is not None:
                    parts.append(f"gamma({key})={gamma:+.3e}")
            if key in self.drift and key in self._first:
                v0, v = self._first[key], value
                if _is_number(v) and _is_number(v0) and _is_finite(v) and abs(v0) > 0:
                    parts.append(f"d({key})={(v - v0).real / abs(v0):+.1e}")
        if parts:
            line += " | " + " ".join(parts)

        # timing: wall time per step over the window since the last line (more recent than the mean)
        last_step, last_wall = (self.step_start, self._t_window) if self._last is None else self._last[:2]
        steps = self._step - last_step
        per_step = (now - last_wall) / steps if steps > 0 else float("nan")
        remaining = (self.step_start + self.n_steps - self._step) * per_step
        timing = f"{per_step:.3g} s/step, elapsed {format_duration(now - self.t_wall_start)}"
        if done < self.n_steps:
            timing += f", ETA {format_duration(remaining)}"
        rss = peak_rss_gb()
        if rss is not None:
            timing += f", rss0 {rss:.1f} GB"
        line += " | " + timing

        # no time-limit warning from the first line: its rate includes the overhead of the first step
        self._remaining = remaining if done < self.n_steps and last_step != self.step_start else 0.0
        self._last = (self._step, now, self._t, dict(self._values), dict(self._sampled))
        return line

    def _check_deadline(self, now: float):
        """Warn once if the estimated end of the run lies after the time limit of the job."""
        remaining = getattr(self, "_remaining", 0.0)
        if self.deadline is not None and math.isfinite(remaining) and now + remaining > self.deadline:
            self.warn(
                f"estimated end of the run in {format_duration(remaining)} is after the time limit of the job"
                f" (in {format_duration(self.deadline - now)})",
                key="deadline",
            )

    def _growth_rate(self, key, value) -> float | None:
        # between the sample times of the value at the last line and now (a value that is not passed in every
        # step keeps the time at which it was passed)
        if self._last is None:
            return None
        values_last, sampled_last = self._last[3], self._last[4]
        t_now, t_last = self._sampled.get(key), sampled_last.get(key)
        if t_now is None or t_last is None or key not in values_last or float(t_now) == float(t_last):
            return None
        a, b = values_last[key], value
        if not (_is_number(a) and _is_number(b)):
            return None
        a, b = abs(a), abs(b)
        if not (a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b)):
            return None
        return (math.log(b) - math.log(a)) / (float(t_now) - float(t_last))

    # ------------------------------------------------------------------
    def finish(self, status: str | None = None, **items) -> str:
        """Write the last progress line (if not written yet) and the final status line (only at the first call).

        Parameters
        ----------
        status : str, optional
            ``DONE``, ``STOPPED``, ... Default: ``NAN`` if a value was not finite, else ``DONE``.

        **items
            Results to show in the status line (e.g. a fitted frequency).

        Returns
        -------
        str
            The status.
        """
        if self._finished:
            return self.status
        self._finished = True
        if status is None:
            status = "NAN" if self.nonfinite else "DONE"
        self.status = status
        if not self.enabled:
            return status
        now = time.time()
        done = self._step - self.step_start
        if done > 0 and (self._last is None or self._last[0] != self._step):
            self.write(self._line(now))
        wall = now - self.t_wall_start
        line = f"{status}: {done}/{self.n_steps} steps in {format_duration(wall)}"
        if done > 0:
            line += f" ({wall / done:.3g} s/step)"
        rss = peak_rss_gb()
        if rss is not None:
            line += f", peak rss0 {rss:.1f} GB"
        for key, value in items.items():
            line += f", {key} {format_value(value) if not isinstance(value, str) else value}"
        self.write(line)
        return status


def _is_number(value) -> bool:
    return isinstance(value, numbers.Number) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    """Whether a number is finite (True for values that are not numbers)."""
    value = _scalar(value)
    if isinstance(value, bool) or not isinstance(value, numbers.Number):
        return True
    value = complex(value)
    return math.isfinite(value.real) and math.isfinite(value.imag)


def peak_rss_gb() -> float | None:
    """Peak resident memory of this process in GB, None where unknown."""
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        return None
    # kilobytes on Linux, bytes on macOS
    return kb / 1024**3 if sys.platform == "darwin" else kb / 1024**2
