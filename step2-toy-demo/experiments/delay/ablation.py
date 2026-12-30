"""最短的读窗卡在哪一项、离不过有多远:在 tw_* / twf_* 的一档上把某几项误差改回 N1 的值(没有延迟),看还掉不掉;或者只把放大器的时间常数乘一个倍数(tau_x)。

用法见 small.py。结果 results/delay/ablation.json。
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.delay.small import cli      # noqa: E402

NONE, TAU, THR, READ, MEM, CMP = "", "late_tau", "thr_sigma", "read_noise,emb_read_noise", "write_err,read_err", "cmp_noise,emb_cmp_noise"
REC, BIN = "推荐的", "二值 T=8"
CASES = [dict(model=m, axis=a, t_read_ns=t, drop=d, tau_x=x) for m, a, t, d, x in (
    [(REC, "tw_slow", 50, d, 1) for d in (NONE, TAU)]
    + [(REC, "tw_mid", 3, d, 1) for d in (NONE, TAU, "pulse,pulse_row", "leak_shift,leak_shift_mem")]
    + [(REC, "twf_mid", 15, d, 1) for d in (NONE, TAU, THR, READ, MEM, CMP)]
    + [(BIN, "tw_slow", 100, d, 1) for d in (NONE, TAU)] + [(BIN, "tw_slow", 150, d, 1) for d in (NONE, "cmp_slot", "reset_short", "pulse,pulse_row", "leak_shift,leak_shift_mem")]
    + [(BIN, "twf_mid", 50, d, 1) for d in (NONE, TAU, THR, READ, MEM, CMP)]
    + [(REC, "tw_slow", 100, NONE, x) for x in (1.6, 2)] + [(REC, "tw_slow", 150, NONE, 2)]                                    # 最慢的工艺角(ss、125 °C)是 2 倍
    + [(m, a, t, NONE, x) for m, a, t in ((REC, "tw_slow", 70), (REC, "tw_mid", 5), (REC, "twf_mid", 20), (BIN, "tw_slow", 150), (BIN, "tw_mid", 10), (BIN, "twf_mid", 70))
       for x in (1.2, 1.5)]
    + [(REC, "twf_slow", 50, d, 1) for d in (NONE, TAU, THR, READ)] + [(REC, "twf_slow", 70, NONE, x) for x in (1.2, 1.5)]
    + [(BIN, "tw_slow", t, NONE, 2) for t in (200, 300)])]      # 二值的 twf_slow 150 和 tw_slow 150 是同一个设置


def make(case, m, pk, seed):
    from experiments import stress4 as st
    e = st.AXES[case["axis"]][1](case["t_read_ns"])
    e = replace(e, **{"late_tau": e.late_tau * case["tau_x"], **{k: getattr(st.N1, k) for k in case["drop"].split(",") if k}})
    return st.Int4CircuitLM(m, pk, e, seed)


if __name__ == "__main__":
    cli("ablation", CASES, make)
