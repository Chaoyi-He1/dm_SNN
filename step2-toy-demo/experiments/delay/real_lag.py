"""每条位线用自己的延迟,代替 tw_* 里所有位线共用的一个(最慢的)时间常数,看"100 ns 过不过"有多少是算法偏严造成的。用法见 small.py。结果 results/delay/real_lag.json。

延迟的来源:amp.json 里两只放大器在 5 种总电导、5 种大小的阶跃下的延迟(典型,忆阻器 1 fF),拟合成随位线总电导 G 和当时电流 y 变的时间常数
    τ = ti + (t0 − ti) / (1 + |y| / (f0·G·0.2 V)),
再对每条位线(64 行的小块、正负各一条)按真实的脉冲逐段积分。--check 和晶体管级的 14 个阵列仿真比:读完马上比较时没到的电荷差 −6% 到 +16%,大多偏多(偏严)。要在 GPU 上跑:输入是从模型抽的,CPU 上抽到的位线和仿真时的不一样(会报错)。
其余误差、比较的时间都同 tw_* 或 twf_*(speeds.py);记忆表和门的偏置仍用一个时间常数。lag_x:所有放大器的延迟乘这么多,包括这两样(最慢的工艺角 ss、125 °C 是 2)。
emb_ref:嵌入表比较器的参考按什么调。"replica" = 按这只放大器真实到得了的比例(要用一条参考行产生);"fixed" = 按 speeds.py 的时间常数算好写死。
"""
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import snn_spec.circuit as SC                # noqa: E402
import snn_spec.delay as SD                  # noqa: E402
import toy_demo.circuit_int4 as CI           # noqa: E402
from experiments.delay import speeds         # noqa: E402
from experiments.delay.small import STEP2, cli      # noqa: E402

REC, BIN = "推荐的", "二值 T=8"
AMP = {"tw_slow": "slow", "tw_mid": "fast", "twf_slow": "slow", "twf_mid": "fast"}          # amp.json 里的名字
CASES = [dict(model=m, axis=a, t_read_ns=t, lag_x=x, emb_ref=r) for m, a, t, x, r in (
    [(REC, "tw_slow", t, x, "replica") for t in (100, 70, 50) for x in (1, 2)] + [(REC, "tw_slow", t, 1, "replica") for t in (30, 20)]
    + [(REC, "tw_mid", t, 1, "replica") for t in (5, 3, 2, 1)]
    + [(BIN, "tw_slow", t, x, "replica") for t in (150, 100, 70) for x in (1, 2)] + [(BIN, "tw_slow", t, 1, "replica") for t in (50, 30)]
    + [(BIN, "tw_mid", t, 1, "replica") for t in (10, 7, 5, 3)]
    + [(REC, "tw_slow", 100, 1, "fixed"), (REC, "tw_slow", 70, 1, "fixed"), (REC, "tw_mid", 5, 1, "fixed"), (REC, "tw_mid", 3, 1, "fixed"),
       (BIN, "tw_slow", 150, 1, "fixed"), (BIN, "tw_slow", 100, 1, "fixed"), (BIN, "tw_mid", 10, 1, "fixed")]
    + [(REC, "twf_slow", t, 1, "replica") for t in (70, 50, 30)] + [(REC, "twf_slow", 70, 2, "replica"), (REC, "tw_slow", 100, 2, "fixed"), (BIN, "tw_slow", 200, 2, "replica"), (BIN, "tw_slow", 300, 2, "replica")])]


def fit(size):
    """{G(mS): (t0, ti, f0)}:从 0 走到 F(以 G·0.2 V 为 1)的一步,延迟是 τ 在 0..F 上的平均。"""
    amp, out = json.loads((STEP2 / "results/delay/amp.json").read_text(encoding="utf-8")), {}
    for G in sorted({r["G_mS"] for r in amp["step"][size]}):
        r = {x["kind"]: x["lag_ns"] for x in amp["step"][size] if x["G_mS"] == G and round(x["c_mem_fF"]) == 1}
        F = np.array([1e-3 / (G * SD.V_READ), 0.1, 0.25, 0.5, 1.0])
        L = np.array([r["small0"], r["rise10"], r["rise25"], r["rise50"], (r["rise"] + r["rise_neg"]) / 2])
        if max(L) < 1.2 * max(min(L), 1e-9) or min(L) <= 0:                 # 和电流无关
            out[G] = (max(float(L.mean()), 0.0),) * 2 + (1.0,)
            continue
        best = None
        for f0 in np.geomspace(0.005, 20, 400):
            g = f0 / F * np.log1p(F / f0)
            A = np.stack([g, 1 - g], 1) / L[:, None]                        # 最小化相对误差
            a, b = np.linalg.lstsq(A, np.ones(len(L)), rcond=None)[0]
            if b < 0:
                a, b = float(A[:, 0].sum() / (A[:, 0] ** 2).sum()), 0.0
            err = float(((A @ np.array([a, b]) - 1) ** 2).sum())
            if a > 0 and (best is None or err < best[0]):
                best = err, float(a), float(b), float(f0)
        out[G] = best[1:]
    return out


class Lag:
    def __init__(self, size, scale=1.0):
        t = fit(size)
        self.g, self.p, self.scale = np.log(np.array(sorted(t))), np.array([t[k] for k in sorted(t)]), scale

    def params(self, G):
        """位线总电导(mS)→ t0、ti(ns)和拐点电流(mA);在 5 种电导之间按对数插值。"""
        x = np.log(np.clip(G.double().cpu().numpy(), 0.064, 6.4))
        t0, ti, f0 = (torch.as_tensor(np.interp(x, self.g, self.p[:, k]), dtype=G.dtype, device=G.device) for k in range(3))
        return t0 * self.scale, ti * self.scale, f0 * G * SD.V_READ


STEPS = [(0.1, 0.3, 0.6), (0.03, 0.07, 0.15, 0.25, 0.5)]                    # 一个读窗分几段积分:前面的窗,最后两个窗(细分以后变 0.5–10%,晚到得多的格变得少)


def advance(y, miss, i, h, t0, ti, k):
    """电流 y 朝 i 走 h ns(时间常数取中点的);miss = 还没到的电荷。"""
    tau = lambda c: ti + (t0 - ti) / (1 + c.abs() / k) + speeds.OWN_NS
    t = tau(i + (y - i) * torch.exp(-0.5 * h / tau(y)))
    e = torch.exp(-h / t)
    return i + (y - i) * e, miss + (i - y) * t * (1 - e)


def run_lines(cur, G, tw, lag, slots=()):
    """cur [小块, 读窗, 批, 位线] mA,G [小块, 1, 位线] mS → (第一次比较时没到的电荷, 之后每个子时隙到的, 最后还剩的),mA·ns。"""
    (t0, ti, k), y = lag.params(G), torch.zeros_like(cur[:, 0])
    miss, T = torch.zeros_like(y), cur.shape[1]
    for t in range(T):
        for s in STEPS[t >= T - 2]:
            y, miss = advance(y, miss, cur[:, t], s * tw, t0, ti, k)
    first, got, zero = miss, [], torch.zeros_like(y)
    for h in slots:
        y, new = advance(y, miss, zero, h, t0, ti, k)
        got.append(miss - new)
        miss = new
    return first, got, miss


class Arrivals:
    """晚到的电荷:每两次比较之间到的,和比完以后才到的。"""

    def __init__(self, inc, rest):
        self.inc, self.rest = inc, rest

    def reshape(self, shape):
        return Arrivals([a.reshape(shape) for a in self.inc], self.rest.reshape(shape))


class Neuron(SC.MismatchLIFModel):
    def _slots(self, U, late=None):
        if not isinstance(late, Arrivals):
            return super()._slots(U, late)
        if self.gen is None:
            self.gen = torch.Generator(device=U.device).manual_seed(self.noise_seed)
        S, T = torch.zeros_like(U), self.levels
        for j in range(T):
            if j:
                U = U + late.inc[j - 1]
            z = U + self.noise * self.thr * torch.randn(U.shape, generator=self.gen, device=U.device) if self.noise else U
            up = (z - self.th[0] / T >= 0).to(U.dtype)
            dn = (-z - self.th[1] / T >= 0).to(U.dtype) if self.ternary else torch.zeros_like(up)
            U = U - (1.0 - self.short) * (self.th[0] * up - self.th[1] * dn) / T
            S = S + (up - dn)
        return S / T, dict(U=U + late.rest)


class LineTiming(SD.Timing):
    """接口同 Timing,位线的延迟换成 run_lines 算的。"""

    def setup(self, tw, slot, lag, levels, g, unit_mA, step, by_input=False):
        gp, gn = (x.T for x in g) if by_input else g                        # [输出, 行]
        self.tw, self.slot, self.lag, self.n_slot, self.unit, self.scale, self.n = tw, slot, lag, levels, unit_mA, step, gp.shape[0]
        self.pad = -gp.shape[1] % SD.ROWS
        self.lines = torch.nn.functional.pad(torch.cat((gp, gn)), (0, self.pad)).reshape(2 * self.n, -1, SD.ROWS).permute(1, 2, 0).contiguous()      # [小块, 64, 位线]
        self.G = self.lines.sum(1, keepdim=True) * unit_mA / SD.V_READ      # mS
        return self

    def read(self, xb, x):
        c, s = self.split(x)
        full = x if not (self.width or self.w_row is not None) else (s * self.widths(c) / self.top).to(x.dtype)
        y = xb.noisy(full @ xb.W_eff.T)
        flat = lambda v: torch.nn.functional.pad(v.reshape(-1, v.shape[-1]).to(x.dtype), (0, self.pad))
        c, s = flat(c), flat(s)
        t = torch.arange(self.top, device=x.device, dtype=x.dtype)
        on = ((c > t[:, None, None]) * s).reshape(self.top * c.shape[0], -1, SD.ROWS).transpose(0, 1)
        cur = torch.bmm(on, self.lines * self.unit).view(self.lines.shape[0], self.top, c.shape[0], -1)
        first, inc, rest = run_lines(cur, self.G, self.tw, self.lag, [self.slot] * (self.n_slot - 1) if self.keep else ())
        k = self.scale / (self.top * self.tw * self.unit)
        out = lambda a: ((a.sum(0)[:, :self.n] - a.sum(0)[:, self.n:]) * k).view(*x.shape[:-1], self.n)
        xb.deferred = Arrivals([out(a) for a in inc], out(rest)) if self.keep else None
        return y - out(first)

    def one_row(self, xb, tok):
        w = xb.W_eff[tok]
        r = self.w_row[tok] if self.w_row is not None else w.new_zeros(tok.shape)
        return xb.noisy(w * (1.0 + self.width + r).clamp(min=0.0)[..., None]) - self.missing(tok)

    def missing(self, tok):
        """嵌入表:选中一行,同一小块其余 63 行接 0 V。"""
        cur = self.lines.reshape(-1, 2 * self.n)[tok] * self.unit
        m = run_lines(cur[None, None], self.G[:, 0][tok // SD.ROWS][None], self.tw, self.lag)[0][0] * self.scale / (self.tw * self.unit)
        return m[:, :self.n] - m[:, self.n:]


class KeepPair(SC.CrossbarModel):
    def __init__(self, W, **kw):
        super().__init__(W, **dict(kw, keep_pair="step" in kw))


def make(case, m, pk, seed):
    from experiments import stress4 as st
    tw, lag = case["t_read_ns"], Lag(AMP[case["axis"]], case["lag_x"])
    e = st.AXES[case["axis"]][1](tw)
    e = replace(e, late_tau=e.late_tau * case["lag_x"])                      # 记忆表和门的偏置用它
    old = SC.CrossbarModel, SC.MismatchLIFModel
    SC.CrossbarModel = CI.CrossbarModel = KeepPair                          # 建电路时留下两只器件各自的电导,神经元换成会收 Arrivals 的
    CI.MismatchLIFModel = Neuron
    try:
        ck = CI.Int4CircuitLM(m, pk, e, seed)
    finally:
        SC.CrossbarModel = CI.CrossbarModel = old[0]
        CI.MismatchLIFModel = old[1]
    steps, slot = CI.code_steps(m, pk), e.cmp_slot * tw

    def real(xb, name, levels, t, window=tw, by_input=False):
        unit = SD.V_READ * SC.G_WINDOW / xb.n_full * 1e3                    # 一级 ΔG 的电流,mA
        new = LineTiming(top=t.top, tau=t.tau, keep=t.keep, width=t.width, w_row=t.w_row)
        return new.setup(window, slot, lag, levels, xb.pair_g, unit, 1.0 if by_input else steps[name][0], by_input)

    after = dict(Wq="q", Wk="k", Wv="v", Wo="out", W1="g", W3="u", W2="y2")
    for i, sim in enumerate(ck.sims):
        for n, xb in sim.xb.items():
            xb.timing = real(xb, f"blocks.{i}.{'attn' if n in ('Wq', 'Wk', 'Wv', 'Wo') else 'ffn'}.{n}.weight", sim.neu[after[n]].levels, xb.timing)
        for n, (w, _) in sim.gates.xb.items():
            w.timing = real(w, f"blocks.{i}.attn.gates.{n}.weight", 1, w.timing)
    ck.head_xb.timing = real(ck.head_xb, "head.weight", 1, ck.head_xb.timing)
    fixed = ck.emb_timing.tau / case["lag_x"]                               # 写死的参考按典型的时间常数算
    ck.emb_timing = real(ck.emb_xb, "emb.weight", 1, ck.emb_timing, tw * e.emb_long, True)
    if case["emb_ref"] == "replica":                                        # _embed 按 tail(1, tau) 调参考:换成等于真实比例的 tau
        w = ck.emb_xb.W_eff
        late = float((torch.cat([ck.emb_timing.missing(k) for k in torch.arange(ck.vocab, device=ck.device).split(512)]) * w).sum() / (w * w).sum())
        lo, hi = 1e-6, 1e3
        for _ in range(80):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if SD.tail(1, mid)[1].item() < late else (lo, mid)
        ck.emb_timing.tau = lo
    else:
        ck.emb_timing.tau = fixed
    return ck


def check():
    """和 amp.json 里晶体管级的阵列比:第一次比较时没到的电荷占信号的多少。"""
    from experiments.delay.array_tran import RUNS, cells
    amp = json.loads((STEP2 / "results/delay/amp.json").read_text(encoding="utf-8"))
    data = {k: cells(r) for k, r in RUNS.items()}
    for row in amp["array"]:
        if row["stop"]:
            continue
        G, cnt, sgn, top = data[row["line"]][row["matrix"]]
        G = torch.tensor(G * 1e3).double()
        if not np.allclose(G.sum(0), row["G_mS"], rtol=1e-3):
            raise RuntimeError(f"{row['line']} {row['matrix']}:抽到的位线和 amp.json 里仿真的不是同一批")
        cur = (torch.stack([torch.tensor((cnt > k) * sgn) for k in range(top)]).double() @ G * SD.V_READ)[None, :, None]
        first = run_lines(cur, G.sum(0)[None, None], row["t_read_ns"], Lag(row["size"]))[0]
        pair = lambda a: a.reshape(-1)[::2] - a.reshape(-1)[1::2]
        mine = (pair(first).pow(2).mean() / (pair(cur.sum(1)) * row["t_read_ns"]).pow(2).mean()).sqrt().item()
        print(row["size"], row["matrix"], f"{row['t_read_ns']:g} ns {row['c_mem_fF']:g} fF:这里 {mine:.4f},晶体管级 {row['timing']:.4f},差 {100 * (mine / row['timing'] - 1):+.1f}%")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        cli("real_lag", CASES, make)
