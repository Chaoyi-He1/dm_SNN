"""带寄生电容的小块阵列 + 行为级放大器的 ngspice 瞬态,和 snn_spec.delay 的公式比(设计 2026-12-29-delay-design.md 的 A1)。

    source /data/chaoyihe/dm_snn/eda/activate
    .venv/bin/python experiments/delay/array_tran.py --out results/delay/array_tran.json [--jobs 48]

阵列:64 行 × 8 条位线(4 个权重),码和读窗序列取自真实模型在真实句子上的一个位置;行线、位线的电阻和电容取自版图(2f_min),
选通管是 GF180 nmos_3p3(t = 0 打开,20 ns 后积分器才放开清零,之后栅一直开着),忆阻器 = 电阻并联电容。行驱动是理想电压源加 200 Ω 和 0.2 ns 的边沿。
位线末端两种接法:
  mirror  电流传输器:钳位电阻 R_in,电流经一阶低通(τ)、上限 I_max(tanh),进膜电容;
  integ   跨导放大器做的积分器:跨导 gm(最大电流 I_max)、输出负载 C_L、反馈电容 C_int,没有直接给 τ。比较器看到的是输出电压,它落后的时间 = 环路的时间常数 (C_x + C_s) / (G_x + 1/R_in) + C_int / gm(电流直接穿过反馈电容),
          其中 C_x、G_x 是这条位线的总电容和总电导,C_s = C_L·C_int / (C_L + C_int),R_in = (1 + C_L / C_int) / gm 是等效的钳位电阻;每条位线各算各的。
量比较时刻(最后一个读窗结束后 0 和 1 个读窗)的电荷。参照是同一个阵列的直流解(每个读窗一次,包含线电阻、选通管、钳位电阻)× 读窗的宽度,
所以比的只有动态部分。err = 比较时少到的电荷;model = 公式给的(时间常数里加上阵列自身的延迟:行驱动器和行线、位线和钳位电阻的 RC,只在一格上定出来,别的格子用来检验);都取正负两条位线之差(神经元看到的),按输出取均方根,以"参照的均方根"为 1。
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

CWD, STEP2 = Path.cwd(), Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.diag.wire_check import sample                       # noqa: E402  (导入时会切到 step2-toy-demo 目录)
from experiments.spice.crossbar import SEL_L, SEL_W, V_READ, V_SEL, r_on_sel      # noqa: E402
from experiments.spice.gf180 import HEADER, LINKS                    # noqa: E402
from experiments.spice.runner import parse_wrdata, run_ngspice       # noqa: E402
from snn_spec.circuit import G_OFF_RATIO, G_WINDOW                   # noqa: E402
from snn_spec.delay import tail                                      # noqa: E402

RUNS = {"TC4W_abs4r5x4": "results/stress/train/TC4W_s0_abs4r5_x4_b64", "BR8_8k_abs2": "results/noise4/BR8_s0_abs2_8k"}
MATS = ("blocks.0.W1", "blocks.1.Wk", "blocks.1.W2", "head")
ROWS, COLS, EDGE, R_DRV, T_CLR = 64, 4, 0.2e-9, 200.0, 20e-9
GEO = "as=0.26p ps=1.52u ad=0.26p pd=1.52u"


def cells(run, pos=5):
    """{矩阵名: (电导 [行, 位线](S),脉冲数 [行],符号 [行],读窗数)}:第一个小块里电流最大的 4 个输出,第 pos 个抽样位置。"""
    T, mats, _, _ = sample(run, 48, more=True)
    out = {}
    for name in MATS:
        x, codes = mats[name]
        top = T * T if name.endswith("W2") else T
        c = torch.round(x[:, :ROWS].abs() * top)
        p = int((c == top).sum(1).argsort(descending=True)[pos])         # 最后一个读窗里还有输入的行多的位置:晚到的电荷多
        k = codes[:, :ROWS]
        load = ((c[p] * x[p, :ROWS].sign()) @ k.T).abs()
        pick = load.argsort(descending=True)[:COLS]
        k = k[pick].cpu().numpy()
        g = np.stack([np.maximum(k, 0), np.maximum(-k, 0)], -1).transpose(1, 0, 2).reshape(ROWS, -1) + 7 * G_OFF_RATIO
        out[name] = (g * G_WINDOW / 7, c[p].cpu().numpy().astype(int), x[p, :ROWS].sign().cpu().numpy(), top)
    return out


def array(G, rc, c_mem):
    """阵列的网表:行 i 的驱动点 d{i}(后面串 R_DRV),位线 j 的末端 x{j}。"""
    M, N = G.shape
    (rr, rb), (cr, cb) = rc
    ron, L = r_on_sel(), [f"Vsel sel 0 {V_SEL}"]
    for i in range(M):
        L.append(f"Rd{i} d{i} r{i}_0 {R_DRV}")
        for j in range(N):
            L.append(f"Rr{i}_{j} r{i}_{j} r{i}_{j + 1} {rr:.6g}\nCr{i}_{j} r{i}_{j + 1} 0 {cr:.6g}")
            L.append(f"Rm{i}_{j} r{i}_{j + 1} m{i}_{j} {1.0 / G[i, j] - ron:.9g}")
            if c_mem:
                L.append(f"Cm{i}_{j} r{i}_{j + 1} m{i}_{j} {c_mem:.4g}")
            L.append(f"M{i}_{j} m{i}_{j} sel b{i}_{j} 0 nmos_3p3 W={SEL_W:.3g} L={SEL_L:.3g} {GEO}")
            L.append(f"Rb{i}_{j} b{i}_{j} {f'b{i + 1}_{j}' if i < M - 1 else f'x{j}'} {rb:.6g}\nCb{i}_{j} b{i}_{j} 0 {cb:.6g}")
        L.append(f"Crx{i} r{i}_{N} 0 {(64 - N) * (cr + c_mem):.6g}")      # 其余 56 个单元的行线电容和忆阻器电容集中放在末端
    return L


def front(N, kind, p):
    """位线末端的放大器;q{j} 的电压 × 1 pF = 已经进膜电容的电荷。"""
    L = [".model SWR sw vt=0.5 vh=0.1 ron=1 roff=1e12", f"Vrst rst 0 PWL(0 1 {T_CLR - 0.1e-9:.4g} 1 {T_CLR:.4g} 0)"]      # 先清零,选通管打开时带进来的电荷不算
    for j in range(N):
        lim = p["i_max"]
        if kind == "mirror":                                              # 1 kΩ、C = τ / 1 kΩ 的低通:输出电压 = 电流 × 1 kΩ
            L.append(f"Ri{j} x{j} y{j} {p['r_in']}\nVi{j} y{j} 0 0")
            L.append(f"Bf{j} 0 f{j} I = {f'{lim}*tanh(i(Vi{j})/{lim})' if lim else f'i(Vi{j})'}\nRf{j} f{j} 0 1k\nCf{j} f{j} 0 {p['tau'] / 1e3:.6g} ic=0")
            L.append(f"Bq{j} 0 q{j} I = v(f{j})/1k*{p['q_scale']}\nCq{j} q{j} 0 1p ic=0\nSq{j} q{j} 0 rst 0 SWR")
        else:
            I = f"{lim}*tanh({p['gm']}*v(x{j})/{lim})" if lim else f"{p['gm']}*v(x{j})"
            L.append(f"Bo{j} o{j} 0 I = {I}\nCl{j} o{j} 0 {p['c_l']:.6g} ic=0\nCi{j} x{j} o{j} {p['c_int']:.6g} ic=0\nSq{j} x{j} o{j} rst 0 SWR")
            L.append(f"Bq{j} q{j} 0 V = -v(o{j})*{p['c_int'] / 1e-12 * p['q_scale']:.9g}")
    return L


def dc_currents(G, wins, rc, r_in):
    """每个读窗的直流位线电流 [读窗, 位线]。"""
    M, N = G.shape
    L = array(G, rc, 0) + [f"Vd{i} d{i} 0 0" for i in range(M)] + [f"Rx{j} x{j} y{j} {r_in}\nVx{j} y{j} 0 0" for j in range(N)] + [".control", "set numdgt=12"]
    for w in wins:
        L += [f"alter vd{i} = {V_READ * w[i]:.6g}" for i in range(M)] + ["op"] + [f"print i(vx{j})" for j in range(N)]
    log, _ = run_ngspice(HEADER + "\n".join(["* dc", ".options reltol=1e-6 abstol=1e-13 vntol=1e-9"] + L + [".endc", ".end"]) + "\n", links=LINKS)
    v = [float(l.split("=")[1]) for l in log.splitlines() if l.startswith("i(vx")]
    if len(v) != len(wins) * N:
        raise RuntimeError(log[-2000:])
    return np.array(v).reshape(len(wins), N)


def transient(G, cnt, sgn, top, tw, rc, c_mem, kind, p, stops=(0.0, 1.0), fine=20):
    """比较时刻的电荷 [停多久, 位线](C)。"""
    M, N = G.shape
    end, L = top * tw + max(stops) * tw, array(G, rc, c_mem)
    for i in range(M):                                                    # 边沿的中点在读窗的边界上,∫V dt 正好是 c 个读窗
        L.append(f"Vd{i} d{i} 0 " + (f"PULSE(0 {V_READ * sgn[i]:.6g} {T_CLR + EDGE:.4g} {EDGE:.4g} {EDGE:.4g} {cnt[i] * tw - EDGE:.6g} 1)" if cnt[i] else "0"))
    L += front(N, kind, p)
    t0, step = T_CLR + 1.5 * EDGE, min(tw / 40, 2e-9)
    L += [f".options method=gear reltol=1e-5 abstol=1e-12 vntol=1e-7 chgtol=1e-17", ".control", "set wr_singlescale\nset wr_vecnames\nset numdgt=12",
          f"tran {step:.6g} {t0 + end + 2 * step:.8g} 0 {tw / fine:.6g} uic", "wrdata wave.txt " + " ".join(f"v(q{j})" for j in range(N)), ".endc", ".end"]
    log, files = run_ngspice(HEADER + "\n".join(["* tran"] + L) + "\n", files=("wave.txt",), links=LINKS, timeout=3600)
    if "wave.txt" not in files:
        raise RuntimeError(log[-2000:])
    w = parse_wrdata(files["wave.txt"])
    t = np.array(w["time"])
    return np.array([[np.interp(t0 + (top + s) * tw, t, np.array(w[f"v(q{j})"])) for j in range(N)] for s in stops]) * 1e-12 / p["q_scale"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fine", type=int, default=20, help="一个读窗里最少走多少步(ngspice 自己还会按误差加密)")
    args = ap.parse_args()
    lay = json.loads((STEP2 / "results/layout/summary.json").read_text(encoding="utf-8"))["cells"]["2f_min"]["rc"]["nominal"]
    rc = ((lay["r_ohm"]["row"], lay["r_ohm"]["bit"]), (lay["c_fF"]["row"] * 1e-15, lay["c_fF"]["bit"] * 1e-15))
    data = {(line, m): v for line, run in RUNS.items() for m, v in cells(run).items()}
    r_on_sel()
    todo = []
    for (line, m) in data:
        for tw in ((10e-9,) if args.quick else (100e-9, 10e-9, 2e-9)):
            for r in ((0.3,) if args.quick else (0.02, 0.05, 0.1, 0.3, 1.0)):
                todo.append((line, m, tw, "mirror", dict(tau=r * tw, r_in=100.0, i_max=0.0, c_mem=1e-15)))
            if m in ("blocks.0.W1", "head"):
                for cm in (0.0, 10e-15):
                    todo.append((line, m, tw, "mirror", dict(tau=0.1 * tw, r_in=100.0, i_max=0.0, c_mem=cm)))
                for lim in (0.05e-3, 0.1e-3, 0.2e-3):
                    todo.append((line, m, tw, "mirror", dict(tau=0.1 * tw, r_in=100.0, i_max=lim, c_mem=1e-15)))
            for gm, cl in ((5e-3, 1e-12), (5e-3, 5e-12), (1e-3, 1e-12)):
                todo.append((line, m, tw, "integ", dict(gm=gm, c_l=cl, c_int=tw * 1e-4, i_max=0.0, c_mem=1e-15)))
    c_bit = ROWS * (rc[1][1] + 2.2e-15)

    def one(t, own=None):
        """own:阵列自身的延迟(s,按 c_mem 查),加在公式的时间常数上;None = 先不加,返回能让公式和 SPICE 最接近的那个数。"""
        line, m, tw, kind, p = t
        G, cnt, sgn, top = data[line, m]
        p = dict(p, q_scale=1e-12 / (0.2e-3 * tw * top))                  # 让 q 的电压在 1 V 上下
        wins = np.stack([(cnt > k) * sgn for k in range(top)])
        r_in = p["r_in"] if kind == "mirror" else (1.0 + p["c_l"] / p["c_int"]) / p["gm"]
        cx = c_bit + ROWS * p["c_mem"]
        tau = np.full(G.shape[1], p["tau"]) if kind == "mirror" else (cx + p["c_l"] * p["c_int"] / (p["c_l"] + p["c_int"])) / (G.sum(0) + 1.0 / r_in) + p["c_int"] / p["gm"]
        I = dc_currents(G, wins, rc, r_in)
        lim = p["i_max"]
        cut = (lambda a: lim * np.tanh(a / lim)) if lim else (lambda a: a)
        ref = I.sum(0) * tw                                                # 没有延迟、没有电流上限时该到的电荷
        q = transient(G, cnt, sgn, top, tw, rc, p["c_mem"], kind, p, fine=args.fine)
        rms, rows = (lambda a: float(np.sqrt((a ** 2).mean()))), []
        pair = lambda a: a[..., ::2] - a[..., 1::2]                        # 神经元看到的是正负两条位线之差
        ref = pair(ref)
        def formula(extra, s):
            a = np.stack([np.diff(tail(top, float(x + extra) / tw, s).numpy()) for x in tau], 1)
            return pair((cut(I) * (1.0 - a)).sum(0) * tw)

        if own is None:
            grid = np.arange(0.0, 0.5e-9, 1e-12)
            return float(grid[np.argmin([((formula(x, 0.0) - pair(q)[0]) ** 2).sum() for x in grid])])
        for s, got in zip((0.0, 1.0), pair(q)):
            pred, bare = formula(own[p["c_mem"]], s), formula(0.0, s)
            rows.append(dict(line=line, matrix=m, top=top, t_read_ns=tw * 1e9, kind=kind, stop=s, lag_ns=float(tau.mean() * 1e9), tau_over_window=float(tau.mean() / tw), clamp_ohm=r_in, i_peak_mA=float(np.abs(I).max() * 1e3),
                             **{k: v for k, v in p.items() if k != "q_scale"}, err=rms(got - ref) / rms(ref), model=rms(pred - ref) / rms(ref), diff=rms(got - pred) / rms(ref),
                             diff_without_own_delay=rms(got - bare) / rms(ref)))
        return rows

    with ThreadPoolExecutor(args.jobs) as ex:
        fit = {cm: ("TC4W_abs4r5x4", "blocks.0.W1", 10e-9, "mirror", dict(tau=1e-9, r_in=100.0, i_max=0.0, c_mem=cm)) for cm in (0.0, 1e-15, 10e-15)}
        own = dict(zip(fit, ex.map(one, fit.values())))                    # 只在这一格上定,别的格子都是检验
        rows = [r for rs in ex.map(lambda t: one(t, own), todo) for r in rs]
    for r in rows:
        r["diff_over_err"] = r["diff"] / max(r["err"], 1e-12)
    out = CWD / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(edge_ns=EDGE * 1e9, driver_ohm=R_DRV, rc=rc, own_delay_ns={f"{k * 1e15:g}fF": v * 1e9 for k, v in own.items()}, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    print("阵列自身的延迟 (ns):", {f"{k * 1e15:g} fF": round(v * 1e9, 3) for k, v in own.items()})
    for kind in ("mirror", "integ"):
        for s in (0.0, 1.0):
            sel = [r for r in rows if r["kind"] == kind and r["stop"] == s]
            print(kind, "停", s, "个读窗:", len(sel), "格;公式和 SPICE 之差最大", round(max(r["diff"] for r in sel), 5), ";差/误差的中位数", round(float(np.median([r["diff_over_err"] for r in sel])), 3))


if __name__ == "__main__":
    main()
