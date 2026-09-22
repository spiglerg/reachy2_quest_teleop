"""Control-loop profiler: per-stage wall and CPU timings aggregated once per second.

Diagnostic only, no effect on control. The main loop calls :meth:`LoopProfiler.stage` after each stage
of an iteration and :meth:`LoopProfiler.end_iteration` at the end; :meth:`LoopProfiler.summary` returns
(and resets) the statistics of the last window as a JSON-able dict, which the teleop script logs and
appends to ``loop_profile.jsonl`` next to the dataset.

Why CPU time as well as wall time: a stage whose wall time is much larger than its thread CPU time is
*waiting* (a gRPC round trip, an IK future, the GIL held by another thread); one whose CPU time is close
to its wall time is doing Python/numpy work on the main thread.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

STAGES = ("pose", "observe", "action", "step", "frames", "record", "hud")


def _pct(values: List[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


class LoopProfiler:
    def __init__(self) -> None:
        self._wall: Dict[str, List[float]] = {s: [] for s in STAGES}
        self._cpu: Dict[str, List[float]] = {s: [] for s in STAGES}
        self._extra: Dict[str, List[float]] = {}
        self._iter_wall: List[float] = []
        self._t_stage = time.monotonic()
        self._c_stage = time.thread_time()
        self._t_iter = self._t_stage
        self._t_window = self._t_stage
        self._c_window = self._c_stage

    # ------------------------------------------------------------------ per iteration
    def begin_iteration(self) -> None:
        self._t_iter = self._t_stage = time.monotonic()
        self._c_stage = time.thread_time()

    def stage(self, name: str) -> None:
        """Record the time since the previous stage mark under ``name``."""
        t, c = time.monotonic(), time.thread_time()
        self._wall.setdefault(name, []).append(t - self._t_stage)
        self._cpu.setdefault(name, []).append(c - self._c_stage)
        self._t_stage, self._c_stage = t, c

    def add(self, name: str, seconds: float) -> None:
        """Record a sub-timing measured elsewhere (e.g. IK wait inside env.step)."""
        self._extra.setdefault(name, []).append(seconds)

    def end_iteration(self) -> None:
        self._iter_wall.append(time.monotonic() - self._t_iter)

    # ------------------------------------------------------------------ per window
    def summary(self) -> Dict[str, Any]:
        """Statistics of the window since the previous call (ms), then reset."""
        now, cpu = time.monotonic(), time.thread_time()
        dt = max(now - self._t_window, 1e-6)
        out: Dict[str, Any] = {
            "window_s": round(dt, 3),
            "iters": len(self._iter_wall),
            "hz": round(len(self._iter_wall) / dt, 1),
            "main_cpu_pct": round(100.0 * (cpu - self._c_window) / dt, 1),
            "iter_ms_p50": round(1000 * _pct(self._iter_wall, 50), 1),
            "iter_ms_max": round(1000 * max(self._iter_wall), 1) if self._iter_wall else 0.0,
        }
        for name, vals in self._wall.items():
            if not vals:
                continue
            out[f"{name}_ms_p50"] = round(1000 * _pct(vals, 50), 2)
            out[f"{name}_ms_max"] = round(1000 * max(vals), 2)
            out[f"{name}_cpu_ms_p50"] = round(1000 * _pct(self._cpu[name], 50), 2)
        for name, vals in self._extra.items():
            if vals:
                out[f"{name}_ms_p50"] = round(1000 * _pct(vals, 50), 2)
                out[f"{name}_ms_max"] = round(1000 * max(vals), 2)
        for d in (self._wall, self._cpu, self._extra):
            for vals in d.values():
                vals.clear()
        self._iter_wall.clear()
        self._t_window, self._c_window = now, cpu
        return out

    @staticmethod
    def format_line(s: Dict[str, Any]) -> str:
        """Compact one-line rendering for the terminal: ``stage p50/max`` in ms, CPU share in brackets."""
        parts = []
        for name in STAGES + ("ik_wait", "rpc"):
            if f"{name}_ms_p50" in s:
                cpu = s.get(f"{name}_cpu_ms_p50")
                cpu_txt = f"[{cpu:.0f}]" if cpu is not None else ""
                parts.append(f"{name} {s[f'{name}_ms_p50']:.0f}/{s[f'{name}_ms_max']:.0f}{cpu_txt}")
        return f"prof iter {s['iter_ms_p50']:.0f}/{s['iter_ms_max']:.0f} ms cpu {s['main_cpu_pct']:.0f}% | " + " ".join(parts)


class ProfileWriter:
    """Appends one JSON object per line; failures are logged once and ignored (never disturb the loop)."""

    def __init__(self, path: Optional[str]) -> None:
        self.path = path
        self._fh = None
        self.failed = False
        if path:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                self._fh = open(path, "a", encoding="utf-8")
            except OSError:
                self.failed = True

    def write(self, record: Dict[str, Any]) -> None:
        if self._fh is None:
            return
        try:
            self._fh.write(json.dumps(record) + "\n")
            self._fh.flush()
        except (OSError, TypeError, ValueError):
            self.failed = True
            self.close()

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None
