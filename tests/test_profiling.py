import json
import time

from reachy2_teleop.profiling import STAGES, LoopProfiler, ProfileWriter


def test_loop_profiler_summary_and_reset():
    prof = LoopProfiler()
    for _ in range(3):
        prof.begin_iteration()
        for name in STAGES:
            time.sleep(0.001)
            prof.stage(name)
        prof.add("ik_wait", 0.004)
        prof.end_iteration()
    s = prof.summary()
    assert s["iters"] == 3
    assert s["hz"] > 0
    for name in STAGES:
        assert s[f"{name}_ms_p50"] >= 0.5  # slept 1 ms per stage
        assert s[f"{name}_ms_max"] >= s[f"{name}_ms_p50"]
        assert f"{name}_cpu_ms_p50" in s
    assert s["ik_wait_ms_p50"] == 4.0
    assert s["iter_ms_p50"] >= 7 * 0.5
    line = LoopProfiler.format_line(s)
    assert line.startswith("prof iter") and "observe" in line and "ik_wait" in line
    # the window is reset
    s2 = prof.summary()
    assert s2["iters"] == 0 and "observe_ms_p50" not in s2
    json.dumps(s)  # JSON-able


def test_profile_writer_appends_json_lines(tmp_path):
    path = tmp_path / "sub" / "loop_profile.jsonl"
    w = ProfileWriter(str(path))
    w.write({"a": 1})
    w.write({"b": [1, 2]})
    w.close()
    lines = path.read_text().splitlines()
    assert [json.loads(l) for l in lines] == [{"a": 1}, {"b": [1, 2]}]
    ProfileWriter(None).write({"ignored": True})  # disabled writer is a no-op
