"""位线末端的示范放大器(experiments/delay/amp.py),需要 ngspice 与 pdk/gf180mcu 的模型文件。"""
import shutil

import numpy as np
import pytest

from experiments.spice.gf180 import PDK

pytestmark = pytest.mark.skipif(shutil.which("ngspice") is None or not (PDK / "sm141064.ngspice").exists(), reason="需要 ngspice 与 GF180MCU 模型")


@pytest.mark.parametrize("name", ["slow", "fast"])
def test_amp_clamps_bit_line_and_copies_current_both_ways(name):
    from experiments.delay.amp import SIZES, static_row
    r = static_row(SIZES[name])
    assert max(r["clamp_ohm"].values()) < 10 and max(abs(v) for v in r["v_bit_mV"].values()) < 5      # 稳定以后位线停在 0 V 附近
    assert all(abs(r["copy_err_pct"]["+0.0V"][i]) < 0.1 for i in ("-1", "-0.5", "0.5", "1"))
    lo, hi = r["i_1pct_mA"]["mem_swing"]
    assert hi > 0.5                                                                                   # 膜电压动 ±0.3 V 也够准
    drift = max(abs(r["copy_offset_uA"][v] - r["copy_offset_uA"]["+0.0V"]) for v in ("+0.3V", "-0.3V")) * 1e-3
    assert 0.7 * drift / 0.01 < lo < 1.5 * drift / 0.01                                               # 失调只能减一次:它随膜电压变的那部分决定了最小的电流
    assert r["i_5pct_mA"]["mem_swing"][0] < lo and r["i_5pct_mA"]["mem_swing"][1] > hi
    assert r["supply_uA"]["1"]["vss"] > 1000 and r["supply_uA"]["1"]["vdd"] < 1.1 * r["supply_uA"]["0"]["vdd"]      # AB 类:静态电流远小于能吸收的电流


def test_amp_settles_without_ringing_and_more_bias_is_faster():
    from experiments.delay.amp import SIZES, loop, step
    lag = {}
    for name, p in SIZES.items():
        r = step(p, 2.5e-3, 1e-15, "rise")
        assert abs(r["copy_step_mA"] - 0.5) < 0.005 and r["overshoot_pct"] < 1 and r["tail_left_pct"] < 0.1
        rows = loop(p, loads=(0.5e-3, 2.5e-3))
        assert min(x["phase_margin"] for x in rows) > 60 and all(x["phase_margin"] < x["phase_margin_current_only"] + 0.5 for x in rows)      # 只注入电流的偏乐观
        lag[name] = r["lag_ns"]
        assert step(p, 2.5e-3, 1e-15, "small0")["lag_ns"] > lag[name]                                  # 电流小的时候慢:不是一个固定的 τ
        assert step(p, 2.5e-3, 1e-15, "fall")["t_1pct_ns"] > r["t_1pct_ns"]                            # 回到 0 的尾巴更长
    assert 0 < 4 * lag["fast"] < lag["slow"]


@pytest.mark.parametrize("name", ["slow", "fast"])
def test_amp_reset_switch_leaves_no_charge_and_energy_matches_static_supply(name):
    from experiments.delay.amp import RC, SIZES, V_READ, VDD, array_dc, array_run, static
    p, G, tw, top = SIZES[name], np.tile([[5e-5, 5e-6]], (16, 1)), 100e-9, 2
    sgn, idle, on, s = np.ones(16), np.zeros(16, int), np.full(16, top), static(p)
    q, _, _, e0 = array_run(G, idle, sgn, top, tw, RC, 1e-15, p, 100e-9)                               # 没有输入、膜电容很大:只有放大器的失调在流
    want = array_dc(G, np.zeros((1, 16)), RC, p)[0] * tw * np.array([[top], [top + 1]])
    assert np.abs(np.sign((q * want).sum()) * q - want).max() < 0.01 * np.abs(want).max()              # 清零开关上的压降 × 膜电容不能算进来
    e1 = array_run(G, on, sgn, top, tw, RC, 1e-15, p, 100e-12)[3]
    power = lambda I: float(np.mean([VDD * np.interp(i, s["i"], s["idd"] + s["iss"]) for i in I]))
    assert abs(e0 / (power([0, 0]) * tw) - 1) < 0.01 and abs(e1 / (power(G.sum(0) * V_READ) * tw) - 1) < 0.08
    assert e1 > 1.03 * e0                                                                             # 信号电流也从电源来,不能只算静态的
