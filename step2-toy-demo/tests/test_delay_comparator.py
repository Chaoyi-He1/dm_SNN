"""示范比较器和减阈值电路(experiments/delay/comparator.py)的几个关键事实;要 ngspice。"""
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from experiments.delay import comparator as cmp
from experiments.spice.gf180 import PDK

spice = pytest.mark.skipif(shutil.which("ngspice") is None or not (PDK / "sm141064.ngspice").exists(), reason="需要 ngspice 与 GF180MCU 模型")
SAVED = Path(__file__).resolve().parents[1] / "results/delay/comparator.json"
saved = pytest.mark.skipif(not SAVED.exists(), reason="还没有 comparator.json")


def row_of(slot, case="T4"):
    res = json.loads(SAVED.read_text(encoding="utf-8"))
    r = next(r for r in res["neuron"] if (r["case"], r["corner"], r["temp"], r["slot_ns"]) == (case, "typical", 27, slot))
    return res, dict(half=slot / 2 * 1e-9, vb=r["vb_V"], off=[x * 1e-3 for x in r["ref_shift_mV"]])


@spice
def test_decision_is_right_and_slows_by_tau_per_e_fold():
    with ThreadPoolExecutor(3) as ex:
        big, small, neg = ex.map(cmp.decide, (1e-3, 1e-4, -1e-4))
    assert small["out"] < 1500 and abs(small["out"] - neg["out"]) < 5                      # ps;正负对称
    tau = (small["raw"] - big["raw"]) / math.log(10)
    assert 20 < tau < 80 and abs(tau / small["tau_wave"] - 1) < 0.1                         # 两种量法得到同一个再生时间常数
    assert max(big["other_V"], small["other_V"]) < -1.0                                     # 不该动的那一边没有误翻


@spice
def test_two_comparators_push_the_membrane_twice_as_far():
    with ThreadPoolExecutor(4) as ex:
        one, two = ex.submit(cmp.kick, 0.02, cmp.C_M), ex.submit(cmp.kick, 0.02, cmp.C_M, both=True)
        a, b = ex.submit(cmp.flip_point, c_mem=cmp.C_M, tol=5e-5), ex.submit(cmp.flip_point, c_mem=cmp.C_M, tol=5e-5, both=True)
    assert 1.8 < two.result()["peak_mV"] / one.result()["peak_mV"] < 2.2 and 1.7 < b.result() / a.result() < 2.3      # 三值的膜上有两个比较器


@spice
def test_charge_packet_does_not_depend_on_the_membrane_but_plain_sharing_does():
    with ThreadPoolExecutor(4) as ex:
        a, b, c, d = ex.map(lambda x: cmp.step_of(kind=x[0], u0=x[1], window=2e-9, vb=0.65), (("packet", 0.2), ("packet", 0.8), ("share", 0.2), ("share", 0.8)))
    assert 0.15 < a < 0.25 and abs(b / a - 1) < 0.01
    assert d / c > 1.15


@spice
def test_packet_mismatch_is_drawn_from_the_seed():
    with ThreadPoolExecutor(4) as ex:
        off, a, same, b = ex.map(lambda s: cmp.step_of(kind="packet", u0=0.4, window=2e-9, vb=0.65, seed=s), (None, 1, 1, 2))
    assert a == same and len({off, a, b}) == 3 and max(abs(a / off - 1), abs(b / off - 1)) < 0.02


@spice
@saved
def test_neuron_counts_right_at_the_reported_slot():
    _, k = row_of(2)
    with ThreadPoolExecutor(2) as ex:
        up, down = ex.map(lambda u: cmp.neuron(u * 0.2, 4, 0.2, **k), (2.5, -3.5))
    assert up["spikes"] == [1, 1, 0, 0] and down["spikes"] == [-1, -1, -1, 0]
    assert abs(up["u"][-1] - 0.1) < 0.004 and abs(down["u"][-1] + 0.1) < 0.006              # 剩半个 θ,误差几个毫伏以内
    assert up["gate_off_ps"] > 0 and down["gate_off_ps"] > 0                                # 电荷包的栅在下一次判决之前关上


@spice
@saved
def test_shortest_slot_with_an_ideal_clock_does_not_survive_50_ps():
    res, _ = row_of(2)
    best = {r["error"]: r["slot_ns"] for r in res["shortest_slot"] if (r["case"], r["corner"], r["limit_pct"], r["also_near_threshold"]) == ("T4", "typical", 2, True)}
    assert best["理想"] < best["窗 ±50 ps"]
    def left(slot, d):
        r = cmp.neuron(4.05 * 0.2, 5, 0.2, d_win=d, **row_of(slot)[1])
        return 100 * abs(r["u"][-1] - 0.01) / 0.2 if r["spikes"] == [1, 1, 1, 1, 0] else 100
    with ThreadPoolExecutor(4) as ex:
        a, b, c, d = ex.map(left, *zip((best["理想"], 0), (best["理想"], -cmp.D_WIN), (best["窗 ±50 ps"], -cmp.D_WIN), (best["窗 ±50 ps"], cmp.D_WIN)))
    assert a <= 2 and b > 5 and c <= 2 and d <= 2


def test_run_does_not_accept_an_aborted_simulation(monkeypatch):
    waves = ["time v(a)\n0 0\n1e-9 1\n", "time v(a)\n0 0\n2e-9 1\n"]                       # 第一次半路停在 1 ns
    monkeypatch.setattr(cmp, "run_ngspice", lambda text, **k: ("log", {"wave.txt": waves.pop(0)}))
    assert cmp.Net().run(2e-9, ["v(a)"])["time"][-1] == 2e-9 and not waves
    monkeypatch.setattr(cmp, "run_ngspice", lambda text, **k: ("timestep too small", {"wave.txt": "time v(a)\n0 0\n1e-9 1\n"}))
    with pytest.raises(RuntimeError, match="timestep too small"):
        cmp.Net().run(2e-9, ["v(a)"])


def test_allowed_error_is_the_smaller_side():
    assert cmp.allowed([(-50, -2.0), (0, 0.0), (50, 4.0)], 2) == pytest.approx(25, abs=0.1)
    assert cmp.allowed([(-50, -1.0), (0, 0.0), (50, 1.0)], 2) == 50 and cmp.allowed([(-50, 0), (0, 3.0), (50, 0)], 2) is None


def test_merge_keeps_other_rows(tmp_path):
    out, row = tmp_path / "c.json", lambda s, v: dict(case="T4", corner="typical", temp=27, slot_ns=s, v=v)
    cmp.merge(out, dict(packet_at_slot=[row(2, 1), row(3, 1)], finer_step_check=dict(a=1)), "x", 1.0)
    res = cmp.merge(out, dict(packet_at_slot=[row(2, 5)], finer_step_check=dict(b=2)), "y", 2.0)
    assert [(r["slot_ns"], r["v"]) for r in res["packet_at_slot"]] == [(3, 1), (2, 5)] and res["finer_step_check"] == dict(a=1, b=2) and res["seconds"] == dict(x=1.0, y=2.0)
    assert json.loads(out.read_text(encoding="utf-8")) == res
