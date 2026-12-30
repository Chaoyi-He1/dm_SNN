"""放大器的失调、电流副本的失调和比例误差:压力测试和 tw_* 都没有算这三项,这里单独加进去,看要小到多少。用法见 small.py。结果 results/delay/offsets.json。

每个 64 行的小块里每条位线一只放大器,正、负位线各自独立,每块芯片固定。加在所有突触矩阵、门的权重、输出头和嵌入表上;记忆表(检索和读出)和门的偏置没有加。
  offset_mV  输入端失调的标准差。位线被按在失调电压上,而不输入的行接 0 V、选通管整个读取期间开着,所以多出来的电流 = 失调 × 这条位线的总电导,每个读窗都有。
             换到 W 的单位:失调 × ΣG / (0.2 V × ΔG) × step,和一级读几个窗无关(输入是 c/top,阈值也按 top 个窗算)。没有脉冲的窗也按读了算,略偏严。
  offset_uA  电流副本自己的失调的标准差(折回位线,µA):每条位线多一个固定的电流,和总电导无关,所以没有输入的行断不断开都一样。
  emb_open   嵌入表没有输入的行断开(只剩选中的那一行);False = 选中的那个小块里其余 63 行接 0 V。别的小块都整块关着,放大器和副本也关。
  emb_all    True = 别的小块行都断开,但副本都还接着,所有小块的 offset_uA 都加进来(三值 51 块)。
  gain       副本比例误差的标准差(相对)。cal = True:每块每个输出校准一次增益(同 wired_codes),正、负位线之间的差去不掉。
axis、t_read_ns 是放大器和读窗(speeds.py),别的误差同那一档。大多数在 100 ns 上测:推荐的配省电的(tw_slow),二值 T = 8 配快的(tw_mid)。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.delay.small import cli      # noqa: E402

ROWS = 64
REC, BIN = "推荐的", "二值 T=8"
AXIS = {REC: "tw_slow", BIN: "tw_mid"}
BASE = dict(t_read_ns=100, offset_mV=0.0, offset_uA=0.0, emb_open=True, emb_all=False, gain=0.0, cal=False)
CASES = [dict(model=m, **{"axis": AXIS[m], **BASE, **c}) for m in AXIS for c in (
    [{}] + [dict(offset_mV=v, emb_open=o) for o in (False, True) for v in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)]
    + [dict(gain=v, cal=c) for c in (False, True) for v in (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15)]
    + [dict(offset_mV=v, gain=g) for v, g in ((0.2, 0.01), (0.3, 0.01), (0.5, 0.05), (0.5, 0.10), (1.0, 0.05), (1.0, 0.10))])]
CASES += [dict(model=m, **{"axis": AXIS[m], **BASE, **c}) for m, cs in (
    (REC, [dict(offset_uA=v) for v in (0.3, 0.5, 0.7, 1.0, 1.5)] + [dict(gain=0.13)]
     + [dict(offset_mV=v, offset_uA=v, gain=0.10) for v in (0.5, 0.7, 1.0)]                                                       # 三样一起
     + [dict(axis="tw_slow", t_read_ns=70, **c) for c in (dict(offset_mV=1.0), dict(offset_uA=1.0), dict(gain=0.10))]
     + [dict(axis="twf_mid", t_read_ns=20, **c) for c in ({}, dict(offset_mV=1.0), dict(offset_uA=0.7), dict(offset_uA=1.0), dict(gain=0.05), dict(gain=0.07), dict(gain=0.10))]),
    (BIN, [dict(offset_uA=v) for v in (0.05, 0.1, 0.2, 0.3)] + [dict(gain=0.003)]
     + [dict(offset_mV=v, offset_uA=u, gain=g) for v, u, g in ((0.1, 0.05, 0.003), (0.1, 0.1, 0.003), (0.2, 0.1, 0.003), (0.2, 0.1, 0.005))]
     + [dict(axis="tw_slow", t_read_ns=150, **c) for c in ({}, dict(offset_mV=0.1), dict(offset_mV=0.2), dict(offset_mV=0.3), dict(offset_mV=0.05, emb_open=False), dict(offset_mV=0.1, emb_open=False),
                                                          dict(offset_uA=0.1), dict(offset_uA=0.2), dict(gain=0.002), dict(gain=0.003), dict(gain=0.005))])) for c in cs]
CASES += [dict(model=m, **{"axis": AXIS[m], **BASE, **c}) for m, cs in (
    (REC, [dict(t_read_ns=70, offset_mV=v, offset_uA=v, gain=0.10) for v in (0.3, 0.5)] + [dict(offset_uA=v, emb_all=True) for v in (0.05, 0.1, 0.2, 0.5)]),
    (BIN, [dict(axis="tw_slow", t_read_ns=150, offset_mV=v, offset_uA=0.05, gain=g) for v, g in ((0.05, 0.002), (0.1, 0.002), (0.1, 0.003))] + [dict(offset_uA=v, emb_all=True) for v in (0.02, 0.05, 0.1)])) for c in cs]


def make(case, m, pk, seed):
    import torch
    from experiments import stress4 as st
    from snn_spec.circuit import G_OFF_RATIO, G_WINDOW
    from snn_spec.delay import V_READ
    from toy_demo.circuit_int4 import code_steps
    ck = st.Int4CircuitLM(m, pk, st.AXES[case["axis"]][1](case["t_read_ns"]), seed)
    steps, P = code_steps(m, pk), dict(m.named_parameters())
    gen = torch.Generator(device=ck.device).manual_seed(9_000_000 + seed)
    v, gn, cal = case["offset_mV"] * 1e-3, case["gain"], case["cal"]

    def split(n):                                           # 名义码 [输出, 行] → 正、负两只器件的电导(ΔG 为单位)
        g0 = full * G_OFF_RATIO
        return n.clamp(min=0) + g0, (-n).clamp(min=0) + g0

    def lines(g):                                           # 每条位线(输出, 小块)的总电导
        return torch.nn.functional.pad(g, (0, -g.shape[1] % ROWS)).reshape(g.shape[0], -1, ROWS).sum(2)

    def apply(n, w, step, one_row=False):
        """返回 (改过的有效权重 [输出, 行], 每个输出、每个小块固定的偏置;one_row 且断开时偏置直接按行给)。"""
        gp, gm = split(n)
        t = torch.arange(n.shape[1], device=n.device) // ROWS
        eps = lambda: torch.randn(n.shape[0], int(t[-1]) + 1, generator=gen, device=n.device)
        k = v / V_READ * step
        op, om = eps(), eps()
        bias = k * (op[:, t] * gp - om[:, t] * gm) if one_row and case["emb_open"] else k * (op * lines(gp) - om * lines(gm))
        ap, am = eps(), eps()
        if case["offset_uA"]:
            more = case["offset_uA"] * 1e-6 / (V_READ * G_WINDOW / full) * step * (eps() - eps())
            if one_row and case["emb_all"]:
                more = more.sum(1, keepdim=True).expand_as(more)
            bias = bias + (more[:, t] if one_row and case["emb_open"] else more)
        if gn:
            w = w + gn * step * (ap[:, t] * gp - am[:, t] * gm)
            if cal:
                add = lambda x: x.new_zeros(n.shape[0], int(t[-1]) + 1).index_add_(1, t, x)
                nom = n * step
                power = add(nom * nom)
                slope = torch.where(power > 0, add(nom * w) / power.clamp(min=1e-30), torch.ones_like(power))
                w = w / torch.where(slope > 0.05, slope, torch.ones_like(slope))[:, t]
        return w, bias

    def attach(xb, name):
        step, _ = steps[name]
        xb.W_eff, bias = apply(torch.round(P[name].detach() / step), xb.W_eff, step)
        read, b = type(xb).__call__, bias.sum(1)
        xb.__class__ = type("Biased", (type(xb),), dict(__call__=lambda self, x: read(self, x) + b))

    full = 7
    for i, sim in enumerate(ck.sims):
        for n, xb in sim.xb.items():
            attach(xb, f"blocks.{i}.{'attn' if n in ('Wq', 'Wk', 'Wv', 'Wo') else 'ffn'}.{n}.weight")
        for n, (w, _) in sim.gates.xb.items():
            attach(w, f"blocks.{i}.attn.gates.{n}.weight")
    attach(ck.head_xb, "head.weight")
    full = ck.T                                             # 嵌入表:一行一个词,计数码铺满电导窗
    table = torch.round(m.q_emb(m.emb.weight.detach()) * ck.T)
    w, bias = apply(table.T, ck.emb_xb.W_eff.T, 1.0, one_row=True)
    ck.emb_xb.W_eff = w.T
    bias = bias.T if case["emb_open"] else bias.T[torch.arange(table.shape[0], device=table.device) // ROWS]
    one_row = ck.emb_timing.one_row
    ck.emb_timing.one_row = lambda xb, tok: one_row(xb, tok) + bias[tok]
    return ck


if __name__ == "__main__":
    cli("offsets", CASES, make)
