"""CPU pinning for the control loop on hybrid (performance + efficiency core) CPUs.

Under recording load the scheduler tends to move the mostly sleeping control thread onto an efficiency core
or onto the sibling of a busy core, and the same IK then takes several times more CPU time. Pinning the
control thread to the fastest cores and every worker thread to the others keeps the control loop's CPU time
constant under load. On a homogeneous CPU nothing is pinned.

Usage (see teleop_reachy2.py): call :func:`plan` once at start-up; :func:`pin_workers_now` before any
thread is created (threads inherit the affinity of the thread that creates them); :func:`pin_control_now`
just before the control loop starts. Threads created later from the control thread (the episode saver)
call :func:`pin_current_thread` themselves.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

log = logging.getLogger(__name__)

SYSFS_CPU = "/sys/devices/system/cpu"


@dataclass
class Pinning:
    control: Set[int]  # CPUs for the control thread (the fastest cores)
    workers: Set[int]  # CPUs for everything else

    def describe(self) -> str:
        return f"control thread on CPUs {sorted(self.control)}, worker threads on CPUs {sorted(self.workers)}"


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def classify_cpus(sysfs: str = SYSFS_CPU) -> Dict[int, int]:
    """{logical cpu: max frequency kHz} for the CPUs this process may run on (0 when the frequency is unknown)."""
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return {}
    out: Dict[int, int] = {}
    for cpu in sorted(allowed):
        freq = _read_int(os.path.join(sysfs, f"cpu{cpu}", "cpufreq", "cpuinfo_max_freq"))
        out[cpu] = freq if freq is not None else 0
    return out


def plan(sysfs: str = SYSFS_CPU) -> Optional[Pinning]:
    """Split the CPUs into control (highest max frequency) and workers (the rest); None when there is no split.

    Requires at least 2 fast CPUs (the control thread plus the SDK's state stream that must not starve it)
    and at least 2 slow ones, otherwise pinning would take more than it gives."""
    freqs = classify_cpus(sysfs)
    if len(freqs) < 4 or not any(freqs.values()):
        return None
    fastest = max(freqs.values())
    fast = {c for c, f in freqs.items() if f == fastest}
    slow = set(freqs) - fast
    if len(fast) < 2 or len(slow) < 2:
        return None
    return Pinning(control=fast, workers=slow)


def pin_current_thread(cpus: Set[int]) -> bool:
    """Restrict the calling thread (and the threads it creates afterwards) to ``cpus``."""
    try:
        os.sched_setaffinity(0, cpus)
        return True
    except (AttributeError, OSError) as e:
        log.warning("could not set the CPU affinity to %s: %r", sorted(cpus), e)
        return False


def pin_workers_now(p: Pinning) -> bool:
    """Call before creating any thread: every thread created from now on inherits the worker CPUs."""
    return pin_current_thread(p.workers)


def pin_control_now(p: Pinning) -> bool:
    """Call from the control thread once every worker thread exists."""
    return pin_current_thread(p.control)


def cpus_of_plan(p: Optional[Pinning]) -> List[int]:
    return sorted(p.workers) if p is not None else []
