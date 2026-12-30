"""晶体管级行驱动器(experiments/delay/row_driver.py):需要 ngspice 与 GF180MCU 模型,几秒。"""
import shutil

import numpy as np
import pytest

from experiments.delay import row_driver as rd

pytestmark = pytest.mark.skipif(shutil.which("ngspice") is None or not all(p.exists() for p in rd.LINKS), reason="需要 ngspice 与 GF180MCU 模型")
G = np.full((3, rd.CELLS), 22e-6)                                    # 每行一共 1.4 mS,和真实的行差不多


def test_width_error_is_per_pulse():
    """宽度误差每个脉冲一次:2 ns 和 8 ns(4 个连着的 2 ns 读窗)的脉冲差同样多;普通延迟、稳定值合理。"""
    e = rd.simulate([(2e-9, 1), (8e-9, 1), (2e-9, -1), (8e-9, -1)], G[:1])
    w = e["current"][:, 0]
    assert abs(w[0] - w[1]) < 1.0 and abs(w[2] - w[3]) < 1.0         # ps
    assert (np.abs(w) < 30).all() and (np.abs(e["near"] - e["far"]) < 0.5).all()
    assert np.allclose(e["near"], e["fall"] - e["rise"], atol=1e-6)
    assert (e["rise50"] > 50).all() and (e["fall50"] < 500).all()
    assert (np.abs(e["v_near"]) > 0.14).all() and (np.abs(e["v_near"]) < 0.2).all()


def test_mismatch_switch_really_works():
    """开关关掉时三行完全一样,打开后各行不同;换种子就换一批管子。"""
    p = [(2e-9, 1), (2e-9, -1)]
    off, on, other = (rd.simulate(p, G, mismatch=m, seed=s)["current"] for m, s in ((0, 1), (1, 1), (1, 2)))
    assert np.ptp(off, axis=1).max() < 1e-6
    assert np.ptp(on, axis=1).min() > 0.1 and np.abs(on - other).max() > 0.1
    assert np.abs(on - off).max() < 10


def test_parallel_fingers_equal_separate_devices():
    """par = 8 的一只等于 8 只单指并联;直接写 nf = 8 会选错 BSIM 的尺寸档,X 行上写 m = 8 等于没写。"""
    r = rd.finger_check()
    assert {q["kind"] for q in r} == {"nmos", "pmos"} and all(q["i_separate_A"] > 1e-6 for q in r)
    assert all(abs(q["par_rel"]) < 1e-6 and abs(q["m_rel"] + 7 / 8) < 1e-4 and q["nf_rel"] < -0.1 for q in r)


def test_supply_charge_and_static_asymmetry():
    """从 +1.65 V 取的电荷都还给 −1.65 V,驱动器放大 4 倍就是 4 倍;−0.2 V 的稳定电流大一点;电压线有内阻时稳定值变小。"""
    p = [(5e-9, 1), (5e-9, -1)]
    one, four, drop = rd.simulate(p, G[:1]), rd.simulate(p, G[:1], k=4), rd.simulate(p, G[:1], rail=1.0)
    assert (one["q_vdd"] > 2e-13).all() and np.allclose(one["q_vdd"], one["q_vss"], rtol=0.01)
    assert np.allclose(four["q_vdd"] / one["q_vdd"], 4, rtol=0.02)
    assert (one["i_peak"] > np.abs(one["i_set"])).all()
    assert 0.005 < -one["i_set"][1, 0] / one["i_set"][0, 0] - 1 < 0.03
    assert (np.abs(drop["v_near"]) < 0.96 * np.abs(one["v_near"])).all()


def test_corner_and_light_row_make_it_worse():
    """慢的工艺角、轻的行、10 fF 时宽度误差比居中的一行大得多:最坏情况不能只看居中的一行。"""
    p = [(5e-9, 1), (5e-9, -1)]
    mid, bad = rd.simulate(p, G[:1])["near"], rd.simulate(p, G[:1] * 0.4, corner="ss", c_mem=10e-15)["near"]
    assert np.abs(bad).max() > 2 * np.abs(mid).max() and np.abs(bad).max() < 60
    assert not np.allclose(rd.simulate(p, G[:1], corner="fs")["near"], rd.simulate(p, G[:1], corner="sf")["near"], atol=5)
