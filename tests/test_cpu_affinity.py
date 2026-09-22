import os

from reachy2_teleop import cpu_affinity


def _fake_sysfs(tmp_path, freqs):
    for cpu, khz in freqs.items():
        d = tmp_path / f"cpu{cpu}" / "cpufreq"
        d.mkdir(parents=True)
        (d / "cpuinfo_max_freq").write_text(f"{khz}\n")
    return str(tmp_path)


def test_plan_splits_hybrid_cpus_by_max_frequency(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(12)))
    sysfs = _fake_sysfs(tmp_path, {c: (5000000 if c < 4 else 3700000) for c in range(12)})
    p = cpu_affinity.plan(sysfs)
    assert p is not None
    assert p.control == {0, 1, 2, 3} and p.workers == set(range(4, 12))
    assert "control thread" in p.describe()
    assert cpu_affinity.cpus_of_plan(p) == list(range(4, 12)) and cpu_affinity.cpus_of_plan(None) == []


def test_plan_is_none_on_homogeneous_or_tiny_cpus(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)))
    assert cpu_affinity.plan(_fake_sysfs(tmp_path / "homog", {c: 4000000 for c in range(8)})) is None
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2})
    assert cpu_affinity.plan(_fake_sysfs(tmp_path / "tiny", {0: 5000000, 1: 3000000, 2: 3000000})) is None
    # unknown frequencies (no cpufreq): nothing to decide on
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)))
    (tmp_path / "nofreq").mkdir()
    assert cpu_affinity.plan(str(tmp_path / "nofreq")) is None


def test_pin_current_thread_restores(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: calls.append((pid, set(cpus))))
    p = cpu_affinity.Pinning(control={0, 1}, workers={2, 3})
    assert cpu_affinity.pin_workers_now(p) and cpu_affinity.pin_control_now(p)
    assert calls == [(0, {2, 3}), (0, {0, 1})]

    def boom(pid, cpus):
        raise OSError("nope")

    monkeypatch.setattr(os, "sched_setaffinity", boom)
    assert cpu_affinity.pin_current_thread({0}) is False
