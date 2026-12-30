"""晶体管级的示范行驱动器:每个脉冲实际的宽度差多少、各行差多少(设计 2026-12-29-delay-design.md 的 A4)。

    source /data/chaoyihe/dm_snn/eda/activate
    .venv/bin/python experiments/delay/row_driver.py --out results/delay/row_driver.json [--jobs 24]

电路:GF180 3.3 V 管子(nmos_3p3 / pmos_3p3,L = 0.28 µm),外围电源 ±1.65 V(以读的 0 V 为中点,一共 3.3 V);驱动器的 NMOS 要放在隔离的 p 阱里(衬底 −1.65 V)。
一行三个传输门,分别接 +0.2 V、0 V、−0.2 V 三条理想的电压线;1 倍大小时每个传输门 NMOS 12 µm + PMOS 24 µm,导通电阻约 200 Ω(array_tran.py 里假设的就是 200 Ω;实际值见 json 的 switch_ohm)。
数字脉冲(±1.65 V,边沿 0.1 ns,理想源)in+、in−:取反后经一级(NMOS 栅)或两级(PMOS 栅)反相器推 ±0.2 V 的传输门;in+、in− 的或非经一级(PMOS 栅)或两级(NMOS 栅)反相器推 0 V 的传输门。
skew:推栅的反相器"开"的一边比"关"的一边强几倍。1 = 一样强,上升时两个传输门重叠、下降时中间空一段,宽度误差随这一行的总电导变得很快;主用 8 = 两边都先开后关。两种都量。
负载:版图 2f_min 提取的行线电阻、电容 × 64 个单元,每个单元 = 忆阻器(电阻并联 1 或 10 fF)+ 一直开着的选通管,接 0 V 的位线。电导取自真实模型的一行(+ − 两列交替)。
失配:PDK 只给阈值失配(mis_vth;子电路里算了 mis_k 但没有用上)。要用 X 实例(子电路)才有;写成 M 会直接用同名的 .model,sw_stat_mismatch 不起作用。所以选通管写成 M(和 array_tran.py 一样,没有失配),驱动器写成 X(多指的做法见 finger_models)。

量法:宽度误差 = ∫V dt / 稳定值 − 数字脉冲的宽度(数字边沿 50% 处量),近端电压、远端电压、进位线的总电流各算一个。稳定值取同一次仿真里同方向最长的脉冲快结束时的值。
      = 下降的等效延迟 − 上升的等效延迟(等效延迟 = 归一化波形和理想方波之间的面积)。"普通延迟" = 数字边沿 50% 到近端电压过稳定值一半(有毛刺时取最后一次)。时间单位都是 ps。
最坏情况(json 的 corner、worst):ss/tt/ff/fs/sf × −40/27/125 °C × 1 和 10 fF × 四种负载(居中的一行,两个模型所有用满的小块里最轻、最重的一行,没用满的小块里最轻的一行:空着的单元算最低电导),2 ns 和 5 ns 的脉冲。
这里取近端电压的宽度误差,不取电流的:很轻的行上忆阻器电容的充放电电流远大于电阻的电流,对它积分有 1–2 ps 的数值误差(时间步加密 3 倍变 4–7%),电压没有这个问题(变化小于 0.05 ps);别的行两者差得小(json 的 worst.near_minus_current_ps、check_3x_finer)。
不是时间误差、但一起记下的:传输门在 +0.2 V 和 −0.2 V 时电阻不同,两个方向的稳定电流差百分之几(static_asymmetry),不随读窗变长而变小;宽度误差各自除以自己的稳定值,里面看不到它,归驱动器电阻那一轴。
每个脉冲从 ±1.65 V 电源取的电荷、三条电压线的电流峰值(先开后关时两个传输门短时间同时通)、电压线有内阻时宽度误差变多少,见 json 的 supply。电源和电压线除了这一项以外都是理想的。
没有算进去:数字脉冲本身的抖动和各行之间的时钟偏差、±1.65 V 电源的内阻、位线上的电压变化(位线是理想的 0 V)、版图寄生(驱动器内部的连线)。
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CWD, STEP2 = Path.cwd(), Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

import toy_demo                                                      # noqa: E402,F401  (把 step1 放进 sys.path)
from experiments.spice.crossbar import SEL_L, SEL_W, V_READ, V_SEL, r_on_sel      # noqa: E402
from experiments.spice.gf180 import LINKS                            # noqa: E402
from experiments.spice.runner import parse_meas, run_ngspice         # noqa: E402

RUNS = {"TC4W_abs4r5x4": "results/stress/train/TC4W_s0_abs4r5_x4_b64", "BR8_8k_abs2": "results/noise4/BR8_s0_abs2_8k"}
MATS = ("blocks.0.W1", "blocks.1.Wk", "blocks.1.W2", "head")
VDD, EDGE, T0, GAP, CELLS, TMAX = 1.65, 0.1e-9, 1e-9, 3e-9, 64, 25e-12
SEL_GEO = "as=0.26p ps=1.52u ad=0.26p pd=1.52u"                      # 和 array_tran.py 一样
SKEW, SIZES, WINDOWS = 8.0, (1, 4), (1000, 100, 50, 20, 10, 5, 2)
KEYS = ("near", "far", "current", "rise", "fall", "rise50", "fall50")
POWER = ("q_vdd", "q_vss", "q_in", "i_peak", "i_peak0")
CORNERS, TEMPS = ("ss", "typical", "ff", "fs", "sf"), (-40, 27, 125)
WORST = (("ss", 125, 1e-15, "heavy"), ("fs", 125, 10e-15, "light"), ("ss", 27, 10e-15, "partial"), ("ss", 125, 10e-15, "partial"))      # 加密时间步要核对的几格(宽度误差、普通延迟最大的)
RETRY = []


def wires():
    """2f_min 每个单元的行线 (电阻 Ω, 电容 F)。"""
    c = json.loads((STEP2 / "results/layout/summary.json").read_text(encoding="utf-8"))["cells"]["2f_min"]["rc"]["nominal"]
    return c["r_ohm"]["row"], c["c_fF"]["row"] * 1e-15


def widths(skew=SKEW):
    """1 倍大小时各管子的宽度 (NMOS, PMOS)(µm)。n_gate:推 NMOS 栅的反相器(PMOS 管开、NMOS 管关);p_gate:推 PMOS 栅的(反过来)。"""
    return dict(tg=(12.0, 24.0), first=(1.5, 3.75), mid=(1.0, 2.5), nor=(1.5, 7.5), n_gate=(4.0 / skew, 5.0), p_gate=(2.0, 10.0 / skew))


def finger_models():
    """两个多指管子的子电路 {n,p}mos_3p3_par:PDK 的子电路原文,只在里面那只管子上加 m='par'(par 只指,w 是一指的宽度)。
    不能直接用 PDK 的 nf 和 m:ngspice 按总宽度而不是每指宽度选 BSIM 的尺寸档(8 指 × 0.25 µm 的电流差多少随偏置变,见 finger_check 和 json 的 finger_check);X 行上写的 m 会被子电路自己的 m 参数接走,不起作用。"""
    text, out = LINKS[1].read_text(encoding="utf-8", errors="ignore"), []
    for t in "np":
        a = text.index(f".subckt {t}mos_3p3 d g s b")
        body, end = text[a:text.index(".ends", a)], "nf=nf sd=sd"
        if body.count(end) != 1 or "par_weff='par*(w-par_w)'" not in body:
            raise RuntimeError("PDK 的子电路和预期的不一样")
        out.append(body.replace(f"{t}mos_3p3 d", f"{t}mos_3p3_par d", 1).replace(end, end + " m='par'") + ".ends")
    return "\n".join(out)


def finger_check():
    """8 指 × 0.25 µm 的三种写法,电流除以 8 只单独的管子再减 1:nf = 8、w = 2 µm(PDK 的多指参数);X 行上写 m = 8;这里用的 par = 8。"""
    bias, L = [(t, vg, vd) for t in "np" for vg, vd in ((1.65, 0.05), (1.65, 1.65), (3.3, 0.05), (3.3, 3.3))], []
    ways = dict(sep="", nf="nmos_3p3 w=2u l=0.28u nf=8", m="nmos_3p3 w=0.25u l=0.28u m=8", par="nmos_3p3_par w=0.25u l=0.28u par=8")
    for i, (t, vg, vd) in enumerate(bias):
        sg = 1 if t == "n" else -1
        L.append(f"Vg{i} g{i} 0 {sg * vg}")
        for n, dev in ways.items():
            L += [f"V{n}{i} {n}{i} 0 {sg * vd}"] + [f"X{n}{i}_{q} {n}{i} g{i} 0 0 {(dev or 'nmos_3p3 w=0.25u l=0.28u').replace('nmos', t + 'mos')}" for q in range(1 if dev else 8)]
    net = ["* fingers", ".include design.ngspice\n.param sw_stat_global=0 sw_stat_mismatch=0\n.lib sm141064.ngspice typical", finger_models()] + L + [".control\nop"] + [f"let c_{n}{i} = abs(i(v{n}{i}))\nprint c_{n}{i}" for i in range(len(bias)) for n in ways] + [".endc\n.end"]
    v = parse_meas(run_ngspice("\n".join(net) + "\n", links=LINKS)[0])
    return [dict(kind=t + "mos", v_gs=vg, v_ds=vd, i_separate_A=v[f"c_sep{i}"], **{f"{n}_rel": v[f"c_{n}{i}"] / v[f"c_sep{i}"] - 1 for n in ("nf", "m", "par")}) for i, (t, vg, vd) in enumerate(bias)]


def mos(name, d, g, s, kind, w, k=1):
    """一只管子(有失配)。1 倍大小时总宽 w,偶数指、每指不超过 4 µm;放大 k 倍 = 同样的指再并 k 份。漏(和源)的扩散区两指共用一条 0.52 µm 宽的,d 要接信号那一边。"""
    n = 2 * math.ceil(w / 8.0)
    f = w / n
    return f"X{name} {d} {g} {s} {'vss' if kind == 'n' else 'vdd'} {kind}mos_3p3_par w={f:.6g}u l=0.28u par={n * k} as={0.26 * f:.6g}p ad={0.26 * f:.6g}p ps={f + 0.52:.6g}u pd={f + 0.52:.6g}u"


def driver(i, k=1, skew=SKEW):
    """第 i 行的驱动器,全部管子放大 k 倍(整数);输入 inp、inn,输出 o{i}。"""
    w = widths(skew)
    inv = lambda name, a, y, size: [mos(name + "n", y, a, "vss", "n", w[size][0], k), mos(name + "p", y, a, "vdd", "p", w[size][1], k)]
    gate = lambda name, rail, gn, gp: [mos(name + "n", f"o{i}", gn, rail, "n", w["tg"][0], k), mos(name + "p", f"o{i}", gp, rail, "p", w["tg"][1], k)]
    L = []
    for c in "pn":
        t = f"{c}{i}"
        L += inv(f"a{t}", f"in{c}", f"a{t}", "first") + inv(f"b{t}", f"a{t}", f"b{t}", "n_gate") + inv(f"c{t}", f"a{t}", f"c{t}", "mid") + inv(f"d{t}", f"c{t}", f"d{t}", "p_gate")
        L += gate(f"t{t}", f"r{c}", f"b{t}", f"d{t}")
    n, p = w["nor"]
    L += [mos(f"n1{i}", f"z{i}", "inp", "vss", "n", n, k), mos(f"n2{i}", f"z{i}", "inn", "vss", "n", n, k), mos(f"p1{i}", f"s{i}", "inp", "vdd", "p", p, k), mos(f"p2{i}", f"z{i}", "inn", f"s{i}", "p", p, k)]
    L += inv(f"e{i}", f"z{i}", f"e{i}", "p_gate") + inv(f"f{i}", f"z{i}", f"f{i}", "mid") + inv(f"g{i}", f"f{i}", f"g{i}", "n_gate")
    return L + gate(f"t0{i}", "rz", f"g{i}", f"e{i}")


def load(tag, out, G, c_mem, bl):
    """一条行线:64 段线电阻、线电容,每个单元忆阻器 + 选通管接到位线 bl。远端节点 r{tag}_64。"""
    (rr, cr), ron, L = wires(), r_on_sel(), []
    for j, g in enumerate(G):
        L += [f"Rr{tag}_{j} {f'r{tag}_{j}' if j else out} r{tag}_{j + 1} {rr:.6g}", f"Cr{tag}_{j} r{tag}_{j + 1} 0 {cr:.6g}", f"Rm{tag}_{j} r{tag}_{j + 1} m{tag}_{j} {1.0 / g - ron:.9g}",
              f"M{tag}_{j} m{tag}_{j} sel {bl} 0 nmos_3p3 W={SEL_W:.3g} L={SEL_L:.3g} {SEL_GEO}"]
        if c_mem:
            L.append(f"Cm{tag}_{j} r{tag}_{j + 1} m{tag}_{j} {c_mem:.4g}")
    return L


def pwl(pulses, edge):
    """数字脉冲:50% 处正好在 (开始, 结束)。"""
    pts = [f"0 {-VDD}"]
    for a, b in pulses:
        pts += [f"{a - edge / 2:.9g} {-VDD}", f"{a + edge / 2:.9g} {VDD}", f"{b - edge / 2:.9g} {VDD}", f"{b + edge / 2:.9g} {-VDD}"]
    return "PWL(" + "\n+ ".join(pts) + ")"


def area(t, y, a, b):
    m = (t > a) & (t < b)
    return np.trapezoid(np.r_[np.interp(a, t, y), y[m], np.interp(b, t, y)], np.r_[a, t[m], b])


def last_cross(t, y, a, b):
    """[a, b] 里 y(从 0 到 1 或从 1 到 0)最后一次过 0.5 的时刻。"""
    m = (t >= a) & (t <= b)
    t, y = t[m], y[m] - 0.5
    k = np.nonzero(y[:-1] * y[1:] <= 0)[0][-1]
    return t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k])


def simulate(pulses, G, k=1, skew=SKEW, c_mem=1e-15, corner="typical", temp=27, mismatch=0, seed=1, tmax=TMAX, edge=EDGE, lump=False, reltol=1e-5, rail=0.0):
    """pulses:[(宽度 s, 方向 ±1)],依次发,中间隔 GAP。G [行, 64](S):每行一个独立的驱动器。lump = 负载换成一个电阻(1 / 总电导)加一个电容(行线 + 忆阻器),
    并且和驱动器一起放大 k 倍:只用来核对标准差和面积的关系。rail:三条电压线各自的内阻(Ω),按 64 行同时开关算,摊到每一行是 64 倍。万一 ngspice 报"步长太小"中途停下,把步长缩小一成重跑(同一个种子,管子不变),次数记在 RETRY,写进 json 的 solver_reruns。
    返回 {名字: [脉冲, 行]}:near/far/current 三种宽度误差,rise/fall 等效延迟,rise50/fall50 普通延迟(都是 ps),v_near、v_far(V)、i_set(A);
    每行平均的 q_vdd、q_vss(从 +1.65 V 取、还给 −1.65 V 的电荷)、q_in(上升时数字输入给的电荷)(C),i_peak、i_peak0(选中的那条电压线、0 V 线的电流峰值,A)}。"""
    G, t, at, step = np.atleast_2d(G), T0, [], tmax
    for w, s in pulses:
        at.append((t, t + w, s))
        t += w + GAP
    L = ["* row driver", f".options seed={seed}", f".include design.ngspice\n.param sw_stat_global=0 sw_stat_mismatch={mismatch}\n.lib sm141064.ngspice {corner}", finger_models(),
         f"Vdd vdd 0 {VDD}\nVss vss 0 {-VDD}\nVsel sel 0 {V_SEL}"]
    L += [f"Vr{c} r{c}{'s' if rail else ''} 0 {v}" + (f"\nRr{c} r{c}s r{c} {rail * CELLS / len(G):.6g}" if rail else "") for c, v in (("p", V_READ), ("n", -V_READ), ("z", 0))]
    L += [f"V{n} {n} 0 {pwl([(a, b) for a, b, s in at if s == sign], edge)}" for n, sign in (("inp", 1), ("inn", -1))]
    for i, g in enumerate(G):
        L += driver(i, k, skew) + [f"Vb{i} bl{i} 0 0"]
        L += [f"Rl{i} o{i} bl{i} {1.0 / (k * g.sum()):.9g}\nCl{i} o{i} 0 {k * CELLS * (wires()[1] + c_mem):.6g}"] if lump else load(i, f"o{i}", g, c_mem, f"bl{i}")
    names = [x for i in range(len(G)) for x in (f"v(o{i})", f"v(o{i})" if lump else f"v(r{i}_{CELLS})", f"i(vb{i})")] + [f"i({n})" for n in ("vdd", "vss", "vrp", "vrn", "vrz", "vinp", "vinn")]
    L += [f".options method=gear reltol={reltol} abstol=1e-12 vntol=1e-7 chgtol=1e-17 temp={temp}", ".control", "set num_threads=1\nset wr_singlescale\nset wr_vecnames\nset numdgt=12",
          "tran STEP {:.9g} 0 STEP".format(t), "wrdata wave.txt " + " ".join(names), ".endc", ".end"]
    for _ in range(4):
        log, files = run_ngspice("\n".join(L).replace("STEP", f"{step:.6g}") + "\n", files=("wave.txt",), links=LINKS, timeout=1800)
        wave = np.loadtxt(files["wave.txt"].splitlines()[1:]) if "wave.txt" in files else np.zeros((1, 1))
        if wave[-1, 0] >= t * (1 - 1e-6):
            break
        RETRY.append(dict(seed=seed, k=k, corner=corner, stopped_at_ns=float(wave[-1, 0] * 1e9)))     # 中途停下也会写文件,不能当成结果
        step *= 0.9
    else:
        raise RuntimeError(log[-2000:])
    x, out = wave[:, 0], {n: np.zeros((len(at), len(G))) for n in KEYS + POWER + ("v_near", "v_far", "i_set")}
    longest = {s: max((p for p in at if p[2] == s), key=lambda p: p[1] - p[0]) for s in {p[2] for p in at}}
    for i in range(len(G)):
        for p, (a, b, s) in enumerate(at):
            mid, stop = (a + b) / 2, b + GAP - edge
            for c, (n, vs) in enumerate((("near", "v_near"), ("far", "v_far"), ("current", "i_set"))):
                y = wave[:, 1 + 3 * i + c]
                out[vs][p, i] = v = np.interp(longest[s][1] - edge / 2 - 1e-12, x, y)
                rise, fall = (mid - a) - area(x, y / v, a - edge, mid), area(x, y / v, mid, stop) - (b - mid)
                out[n][p, i] = (fall - rise) * 1e12
                if n == "near":
                    out["rise"][p, i], out["fall"][p, i] = rise * 1e12, fall * 1e12
                    out["rise50"][p, i], out["fall50"][p, i] = (last_cross(x, y / v, a - edge, mid) - a) * 1e12, (last_cross(x, y / v, mid, stop) - b) * 1e12
    src = dict(zip(("vdd", "vss", "vrp", "vrn", "vrz", "vinp", "vinn"), -wave[:, 1 + 3 * len(G):].T / len(G)))      # 每行平均,流出电源为正
    for p, (a, b, s) in enumerate(at):
        lo, hi = a - edge, b + GAP - edge
        m = (x >= lo) & (x <= hi)
        out["q_vdd"][p], out["q_vss"][p], out["q_in"][p] = area(x, src["vdd"], lo, hi), -area(x, src["vss"], lo, hi), area(x, src["vinp" if s > 0 else "vinn"], lo, (a + b) / 2)
        out["i_peak"][p], out["i_peak0"][p] = np.abs(src["vrp" if s > 0 else "vrn"][m]).max(), np.abs(src["vrz"][m]).max()
    return out


def switch_ohm(k=1):
    """传输门的导通电阻(Ω),两端各在 +0.2、0、−0.2 V 附近,压差 10 mV。"""
    n, p = widths()["tg"]
    out = {}
    for v in (V_READ, 0.0, -V_READ):
        net = ["* ron", ".include design.ngspice\n.param sw_stat_global=0 sw_stat_mismatch=0\n.lib sm141064.ngspice typical", finger_models(), f"Vdd vdd 0 {VDD}\nVss vss 0 {-VDD}\nVa a 0 {v + 0.005}\nVb b 0 {v - 0.005}",
               mos("1", "a", "vdd", "b", "n", n, k), mos("2", "a", "vss", "b", "p", p, k), ".control\nop\nlet r_on = 0.01/abs(i(va))\nprint r_on\n.endc\n.end"]
        out[f"{v:+.1f}V"] = parse_meas(run_ngspice("\n".join(net) + "\n", links=LINKS)[0])["r_on"]
    return out


def real_rows():
    """({(线, 矩阵): 第一个小块的电导 [64 行, 64 列](S)}, {light / heavy / partial: (电导最小、最大的一行, 出处)}),列 = 前 32 个输出的 +、− 两只器件交替。
    light、heavy 在两个模型所有用满的小块里找;partial 在没用满的小块里找最小的(门的矩阵只有 4 个输出、输出头最后一块;空着的单元算最低电导)。"""
    from experiments.diag.wire_check import sample                   # 要加载模型,只有正式跑才用(导入时会切到 step2-toy-demo 目录)
    from snn_spec.circuit import G_OFF_RATIO, G_WINDOW
    first, ends, half = {}, {}, CELLS // 2
    for line, run in RUNS.items():
        for m, v in sample(run, 48, more=True)[1].items():
            code = v[1].cpu().numpy()                                # [输出, 行]
            for q in range(0, code.shape[0], half):
                for r in range(0, code.shape[1], CELLS):
                    c = code[q:q + half, r:r + CELLS]
                    full = c.shape == (half, CELLS)
                    c = np.pad(c, ((0, half - c.shape[0]), (0, 0)))
                    g = (np.stack([np.maximum(c, 0), np.maximum(-c, 0)], 1).reshape(CELLS, -1).T + 7 * G_OFF_RATIO) * G_WINDOW / 7
                    if m in MATS and q == r == 0:
                        first[line, m] = g
                    tot, where = g.sum(1), f"{line} {m} 输出 {q}– 行 {r}–"
                    for n, i, sign in ((("light", tot.argmin(), 1), ("heavy", tot.argmax(), -1)) if full else (("partial", tot.argmin(), 1),)):
                        if n not in ends or sign * tot[i] < sign * ends[n][0].sum():
                            ends[n] = (g[i], where)
    return {(line, m): first[line, m] for line in RUNS for m in MATS}, ends


def stats(e):
    """[脉冲方向 2, 样本] 的几个量 → 平均、标准差。pulse 'both' = 两个方向的平均。"""
    ms = lambda v: dict(mean=float(v.mean()), sd=float(v.std(ddof=1)))
    out = {n: {"plus": ms(e[n][0]), "minus": ms(e[n][1])} for n in KEYS}
    out["corr_plus_minus"] = float(np.corrcoef(e["current"])[0, 1]) if e["current"].std(1).min() > 1e-6 else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--samples", type=int, default=200)
    args = ap.parse_args()
    began, ns, pm, short = time.time(), 1e-9, [(5e-9, 1), (5e-9, -1)], [(2e-9, 1), (2e-9, -1)]
    rows, ends = real_rows()
    tile = rows["TC4W_abs4r5x4", "blocks.0.W1"]
    order = tile.sum(1).argsort()
    g0 = tile[order[CELLS // 2]]                                     # 主用的负载:总电导居中的一行
    loads4 = dict(mid=g0, light=ends["light"][0], heavy=ends["heavy"][0], partial=ends["partial"][0])
    r_on_sel()
    ex = ThreadPoolExecutor(args.jobs)
    go = lambda *a, **kw: ex.submit(simulate, *a, **kw)
    batch = lambda Gs, n, seed0, **kw: [go(pm, Gs[s:s + n], seed=seed0 + s, **kw) for s in range(0, len(Gs), n)]
    join = lambda fs: {n: np.concatenate([f.result()[n] for f in fs], 1) for n in fs[0].result()}
    many = np.repeat(g0[None], args.samples, 0)

    # 先全部排上,再逐项收
    train = {tw: [(c * tw * ns, s) for s in (1, -1) for c in (1, 2, 3, 4)] for tw in (2, 5, 10, 100)}
    f_long = go(train[100], g0, tmax=4 * TMAX / 3)                   # 最慢的一个先开始
    f_pulse = {(cm, tw): go(p, g0, c_mem=cm, tmax=TMAX if tw < 100 else 4 * TMAX) for cm in (1e-15, 10e-15) for tw, p in train.items()}
    f_mc = {(name, k): batch(np.repeat(many, 1 + lump, 0), 4, 1000 * q, k=k, mismatch=1, skew=skew, lump=lump) for q, (name, k, skew, lump) in enumerate(
        (("main", 1, SKEW, False), ("main", 4, SKEW, False), ("plain", 1, 1.0, False), ("lump", 1, SKEW, True), ("lump", 4, SKEW, True)), 1)}
    f_off = {k: batch(many[:16], 4, 1, k=k, mismatch=0) for k in SIZES}
    f_corner = {(skew, c, T, cm, n): go(pm + short, g, corner=c, temp=T, skew=skew, c_mem=cm) for skew in (SKEW, 1.0) for c in CORNERS for T in TEMPS for cm in (1e-15, 10e-15) for n, g in loads4.items()
                if skew == SKEW or (n, cm) == ("mid", 1e-15)}        # 一样强的那种(不用的)只跑居中的一行
    f_real = {(key, mm): batch(G, 4, 10000 + 100 * q, mismatch=mm) for q, (key, G) in enumerate(rows.items()) for mm in ((0, 1) if key[0] == "TC4W_abs4r5x4" and key[1] in ("blocks.0.W1", "head") else (1,))}
    f_real10 = {key: batch(rows[key], 4, 20000 + 100 * q, mismatch=1, c_mem=10e-15) for q, key in enumerate((("TC4W_abs4r5x4", "blocks.0.W1"), ("BR8_8k_abs2", "head")))}
    f_power = {(k, cm, rail): go(pm, g0, k=k, c_mem=cm, rail=rail) for k, cm, rail in ((1, 1e-15, 0.0), (1, 10e-15, 0.0), (4, 1e-15, 0.0), (1, 1e-15, 0.2), (1, 1e-15, 1.0))}
    f_load = {(skew, g): go(pm, np.full(CELLS, g * 1e-3 / CELLS), skew=skew) for skew in (SKEW, 1.0) for g in (0.6, 1.0, 1.4, 2.0, 3.0)}
    fine = dict(tmax=TMAX / 3)
    f_fine = dict(pulse=(go(train[2] + train[10], g0), go(train[2] + train[10], g0, **fine)), pulse_10fF=(f_pulse[10e-15, 5], go(train[5], g0, c_mem=10e-15, **fine)),
                  pulse_100ns=(f_pulse[1e-15, 100], f_long), corner_ss125=(f_corner[SKEW, "ss", 125, 1e-15, "mid"], go(pm + short, g0, corner="ss", temp=125, **fine)),
                  **{f"corner_{c}{T}_{cm * 1e15:.0f}fF_{n}": (f_corner[SKEW, c, T, cm, n], go(pm + short, loads4[n], corner=c, temp=T, c_mem=cm, **fine)) for c, T, cm, n in WORST}, supply=(f_power[1, 1e-15, 0.0], go(pm, g0, **fine)),
                  mc_batch=(f_mc["main", 1][0], go(pm, many[:4], seed=1000, mismatch=1, **fine)), reltol=(go(pm, g0), go(pm, g0, reltol=3e-6)))
    f_edge = {e: go(pm, g0, edge=e * ns) for e in (0.05, 0.1, 0.2)}

    one = lambda e, p: {n: round(float(e[n][p, 0]), 4) for n in KEYS} | dict(v_near=float(e["v_near"][p, 0]), v_far=float(e["v_far"][p, 0]), i_set_mA=float(e["i_set"][p, 0] * 1e3))
    pulses = [dict(c_mem_fF=cm * 1e15, t_read_ns=tw, sign=s, c=round(w / tw / ns), width_ns=w * 1e9, **one(f.result(), p)) for (cm, tw), f in f_pulse.items() for p, (w, s) in enumerate(train[tw])]
    span = {}                                                        # 同一方向的 16 种宽度(2–400 ns)之间差多少
    for cm in (1.0, 10.0):
        for s in (1, -1):
            v = [r["current"] for r in pulses if round(r["c_mem_fF"]) == cm and r["sign"] == s]
            span[f"{cm:.0f}fF_{'plus' if s > 0 else 'minus'}"] = dict(min=min(v), max=max(v), span=round(max(v) - min(v), 4))
    mc = {}
    for (name, k), fs in f_mc.items():
        e = join(fs)
        mc[f"{name}_{k}x"] = dict(size=k, samples=e["near"].shape[1], **stats(e), width_ps=dict(plus=e["current"][0].round(3).tolist(), minus=e["current"][1].round(3).tolist()))
    off = {f"{k}x": dict(samples=16, spread_ps=float(np.ptp(join(fs)["current"], axis=1).max()), spread_delay_ps=float(max(np.ptp(join(fs)[n], axis=1).max() for n in ("rise50", "fall50")))) for k, fs in f_off.items()}
    ratio = {n: {s: mc["lump_4x"][n][s]["sd"] / mc["lump_1x"][n][s]["sd"] for s in ("plus", "minus")} for n in ("current", "rise", "fall", "rise50", "fall50")}
    corner = []
    for (skew, c, T, cm, n), f in f_corner.items():
        e = f.result()                                               # 脉冲:5 ns +、−,2 ns +、−
        corner.append(dict(skew=skew, corner=c, temp_C=T, c_mem_fF=cm * 1e15, row=n, g_row_mS=round(float(loads4[n].sum() * 1e3), 4), **{s: one(e, p) | dict(near_2ns=round(float(e["near"][p + 2, 0]), 4)) for p, s in enumerate(("plus", "minus"))},
                           static_asymmetry=float(-e["i_set"][1, 0] / e["i_set"][0, 0] - 1)))
    of, sel = lambda q: {n: q[n] for n in ("corner", "temp_C", "c_mem_fF", "row", "g_row_mS")}, [q for q in corner if q["skew"] == SKEW]
    wid = [(q[s][n], dict(of(q), pulse=s, width_ns=w)) for q in sel for s in ("plus", "minus") for n, w in (("near", 5), ("near_2ns", 2))]
    dly = [(q[s][n], dict(of(q), pulse=s, edge=n)) for q in sel for s in ("plus", "minus") for n in ("rise50", "fall50")]
    ends_of = lambda v, keep=lambda q: True: {name: dict(value=x, **q) for name, f in (("min", min), ("max", max)) for x, q in [f((y for y in v if keep(y[1])), key=lambda y: y[0])]}
    groups = {f"{cm}fF_{n}": (lambda q, cm=cm, n=n: round(q["c_mem_fF"]) == cm and q["row"] == n) for cm in (1, 10) for n in loads4} | {"typical_27C_" + str(cm) + "fF": (lambda q, cm=cm: q["corner"] == "typical" and q["temp_C"] == 27 and round(q["c_mem_fF"]) == cm) for cm in (1, 10)}
    worst = dict(rows={n: dict(g_row_mS=float(g.sum() * 1e3), from_="同 load" if n == "mid" else ends[n][1]) for n, g in loads4.items()}, width_ps=ends_of(wid), width_ps_full_tiles=ends_of(wid, lambda q: q["row"] != "partial"), delay_ps=ends_of(dly),
                 width_ps_by_group={n: [ends_of(wid, k)[x]["value"] for x in ("min", "max")] for n, k in groups.items()}, delay_ps_by_group={n: [ends_of(dly, k)[x]["value"] for x in ("min", "max")] for n, k in groups.items()},
                 change_2ns_minus_5ns_ps=max(abs(q[s]["near_2ns"] - q[s]["near"]) for q in sel for s in ("plus", "minus")),
                 near_minus_current_ps={n: max(abs(q[s]["near"] - q[s]["current"]) for q in sel if q["row"] == n for s in ("plus", "minus")) for n in loads4})
    asym = [(q["static_asymmetry"], of(q)) for q in sel]
    static = dict(what="−0.2 V 脉冲的稳定电流 / +0.2 V 的 − 1;不随读窗变,归驱动器电阻那一轴", typical_mid=next(x for x, q in asym if (q["corner"], q["temp_C"], q["c_mem_fF"], q["row"]) == ("typical", 27, 1.0, "mid")), mid_row=ends_of(asym, lambda q: q["row"] == "mid"), all_rows=ends_of(asym))
    supply = []
    for (k, cm, rail), f in f_power.items():
        for p, s in enumerate(("plus", "minus")):
            e = {n: float(v[p, 0]) for n, v in f.result().items()}
            supply.append(dict(size=k, c_mem_fF=cm * 1e15, rail_ohm_shared_by_64=rail, pulse=s, q_vdd_fC=e["q_vdd"] * 1e15, q_vss_fC=e["q_vss"] * 1e15, q_in_fC=e["q_in"] * 1e15, energy_pJ=(e["q_vdd"] + e["q_vss"]) * VDD * 1e12, energy_in_pJ=e["q_in"] * 2 * VDD * 1e12,
                               i_set_mA=e["i_set"] * 1e3, i_peak_rail_mA=e["i_peak"] * 1e3, i_peak_zero_rail_mA=e["i_peak0"] * 1e3, i_peak_rail_64_rows_mA=e["i_peak"] * 64e3, v_near=e["v_near"], width_ps=e["current"],
                               read_energy_pJ={f"{tw}ns": abs(e["i_set"]) * V_READ * tw * 1e3 for tw in WINDOWS}))
    real = []
    for (key, mm, cm), fs in [((*q, 1), fs) for q, fs in f_real.items()] + [((key, 1, 10), fs) for key, fs in f_real10.items()]:
        e, G = join(fs), rows[key].sum(1) * 1e3
        real.append(dict(line=key[0], matrix=key[1], mismatch=mm, c_mem_fF=cm, g_row_mS=[float(G.min()), float(np.median(G)), float(G.max())], **{s: dict(mean=float(e["current"][p].mean()), sd=float(e["current"][p].std(ddof=1)),
                         min=float(e["current"][p].min()), max=float(e["current"][p].max())) for p, s in enumerate(("plus", "minus"))}))
    loads = [dict(skew=skew, g_row_mS=g, plus=float(f.result()["current"][0, 0]), minus=float(f.result()["current"][1, 0]), v_plus=float(f.result()["v_near"][0, 0])) for (skew, g), f in f_load.items()]
    check = {}
    for n, (a, b) in f_fine.items():
        ea, eb = a.result(), b.result()
        a, b = ea["current"], eb["current"]
        other = {q: float(np.abs(ea[q] / eb[q] - 1).max()) for q in ("rise50", "fall50", "i_set", "q_vdd", "q_vss", "q_in", "i_peak", "i_peak0")}
        check[n] = dict(near_max_change_ps=float(np.abs(ea["near"] - eb["near"]).max()), near_max_change_rel=float(np.abs(ea["near"] / eb["near"] - 1).max()), others_max_change_rel=other, max_change_ps=float(np.abs(a - b).max()), max_change_rel=float((np.abs(a - b) / np.abs(b)).max()), **({"sd_change_rel": float(np.abs(a.std(1, ddof=1) / b.std(1, ddof=1) - 1).max())} if a.shape[1] > 1 else {}))
    edge = {f"{e}ns": dict(zip(("plus", "minus"), f.result()["current"][:, 0].tolist())) for e, f in f_edge.items()}

    # 换算成芯片评估的轴:宽度误差 / 读窗
    main_rows = lambda cm: [r for r in real if r["mismatch"] and r["c_mem_fF"] == cm]
    m = {s: mc["main_1x"]["current"][s]["mean"] for s in ("plus", "minus")}
    typ10 = next(q for q in sel if (q["corner"], q["temp_C"], round(q["c_mem_fF"]), q["row"]) == ("typical", 27, 10, "mid"))
    big = lambda d: max(abs(d["min"]["value"]), abs(d["max"]["value"]))
    ps = dict(mean_plus=m["plus"], mean_minus=m["minus"], mean_common=(m["plus"] + m["minus"]) / 2, mean_half_difference=(m["plus"] - m["minus"]) / 2, mean_plus_10fF=typ10["plus"]["current"], mean_minus_10fF=typ10["minus"]["current"],
              worst_corner=big(worst["width_ps"]), worst_corner_full_tiles=big(worst["width_ps_full_tiles"]),
              sd_mismatch_1x=max(mc["main_1x"]["current"][s]["sd"] for s in ("plus", "minus")), sd_mismatch_4x=max(mc["main_4x"]["current"][s]["sd"] for s in ("plus", "minus")),
              sd_rows_1x=max(r[s]["sd"] for r in main_rows(1) for s in ("plus", "minus")), sd_rows_1x_10fF=max(r[s]["sd"] for r in main_rows(10) for s in ("plus", "minus")),
              delay_typical=max(mc["main_1x"][n][s]["mean"] for n in ("rise50", "fall50") for s in ("plus", "minus")), delay_typical_10fF=max(typ10[s][n] for n in ("rise50", "fall50") for s in ("plus", "minus")), delay_worst_corner=worst["delay_ps"]["max"]["value"])
    convert = [dict(t_read_ns=tw, **{n: v / (tw * 1e3) for n, v in ps.items()}) for tw in WINDOWS]
    ohm = {f"{k}x": switch_ohm(k) for k in SIZES}
    rr, cr = wires()
    out = dict(what="行驱动器的脉冲宽度误差(ps);current = 进位线的总电流,near/far = 行线近端/远端电压", supply_V=VDD, rails_V=[V_READ, 0.0, -V_READ], digital_edge_ns=EDGE * 1e9, sizes_um_1x=widths(), sizes_um_1x_plain=widths(1.0), skew=SKEW,
               switch_ohm=ohm, load=dict(cells=CELLS, r_row_ohm=rr, c_row_fF=cr * 1e15, c_mem_fF=1.0, g_row_mS=float(g0.sum() * 1e3), from_="TC4W_abs4r5x4 blocks.0.W1 第一个小块总电导居中的一行"),
               pulses=pulses, width_span=span, mc=mc, mismatch_off=off, area_check=dict(sd_ratio_4x_over_1x=ratio, expected=0.5, sampling_error_rel=1 / math.sqrt(2 * args.samples)), worst=worst, static_asymmetry=static, supply=supply, finger_check=finger_check(), corner=corner, real_rows=real, load_sweep=loads,
               convert_note="名字里没有 10fF 的平均、标准差、典型延迟都是 1 fF;worst_corner、delay_worst_corner 是所有工艺角、温度、1 和 10 fF、四种行里最大的(worst_corner_full_tiles 不含没用满的小块)", convert_ps=ps, convert=convert, check_3x_finer=check, digital_edge=edge, solver_reruns=RETRY, seconds=round(time.time() - began, 1))
    path = CWD / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    f3 = lambda d: {n: ({k: round(v, 3) for k, v in x.items()} if isinstance(x, dict) else x) for n, x in d.items()}
    print("传输门导通电阻", ohm, "\n宽度误差 2–400 ns:", span)
    for n, r in mc.items():
        print(n, "宽度误差", f3(r["current"]), "上升", f3(r["rise50"]), "下降", f3(r["fall50"]), "相关", r["corr_plus_minus"])
    print("关掉失配", off, "\n面积 4 倍,标准差的比", ratio, "应为 0.5")
    for r in corner:
        print(r["skew"], r["corner"], r["temp_C"], round(r["c_mem_fF"]), r["row"], r["plus"]["near"], r["minus"]["near"], r["plus"]["rise50"], round(r["static_asymmetry"], 4))
    for n, v in (worst | static).items():
        print(n, v)
    for r in supply + out["finger_check"]:
        print(r)
    for r in real:
        print(r["line"], r["matrix"], "失配", r["mismatch"], r["c_mem_fF"], "fF", [round(x, 2) for x in r["g_row_mS"]], f3({s: r[s] for s in ("plus", "minus")}))
    for r in loads:
        print(r)
    for r in convert:
        print({n: round(v, 6) for n, v in r.items()})
    print("加密 3 倍", check, "\n数字边沿", edge, "\n重跑", RETRY, "\n用时", out["seconds"], "s")


if __name__ == "__main__":
    main()
