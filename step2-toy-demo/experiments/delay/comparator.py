"""晶体管级的示范比较器和减阈值电路:一次"比较 + 减阈值"最短要多久(设计 2026-12-29-delay-design.md 的 A3)。

    source /data/chaoyihe/dm_snn/eda/activate
    .venv/bin/python experiments/delay/comparator.py --out results/delay/comparator.json [--jobs 24] [--part blocks]

全部用 GF180MCU 的 3.3 V 管子(nmos_3p3 / pmos_3p3 子电路,失配和统计关掉)。假设外围电源是 0 V 读电平上下各 1.65 V(一共 3.3 V)。
膜电容 C_m = 1 pF;一级阈值 θ:T = 4 用 0.2 V,T = 8 用 0.1 V(膜电压最高到 T·θ = 0.8 V;T = 8 还用 0.2 V 就是 1.6 V,顶到电源了)。

比较器:StrongARM(时钟低 = 复位,时钟高 = 判决),两个输出各过一个反相器再进或非门锁存器,锁存器两边各带 3 个小反相器当负载。判决时间从比较器自己的时钟过中点算起,
  算到锁存器的输出到 90%;上一次的结果总取相反的,所以锁存器一定要翻(最慢的情况)。时钟由理想脉冲经两级反相器送进来,耗电算在内。
减阈值两种:
  share   最简单的开关电容:小电容先接 0 V(下极板 +1.65 V),减的时候接到膜上,下极板拉到 −1.65 V。稳定得干脆(指数),但两只电容分电荷,减多少和膜电压有关:膜电压比阈值多出来的部分每减一次也少一截。
  packet  定量电荷包:小电容先放到 −1.65 V,减的时候经一只栅压固定(V_B)的管子接到膜上,小电容充到 V_B 减开启电压就自己停。减多少和膜电压几乎无关,不用静态电流;
          代价是停得慢(亚阈区的对数尾巴),包的大小和窗长有关,所以窗长要固定,用全片共用的 V_B 把包调到 θ。
整个神经元(neuron):一个时钟,高的半个周期判决、同时把小电容复位,低的半个周期减阈值、同时把比较器复位。
  减的窗的命令在下一个时钟上沿之前 gap 就结束,但电荷包管子的栅还要再过几级门才真的关上(p 管一边最慢)。gap 按角取,要求栅在下一次判决开始之前关上(GAPS;实际差多少见结果里的 gate_off_ps,关晚了阈值挪多少见 after_subtract_shift_pct)。
  三值有两个比较器(+θ、−θ)和正负两套电荷包(n 管一套、p 管一套),二值只有正的一套。每个周期长度都重新调 V_B 和参考电压(全片共用的四个量),抵掉"包没减完"和"比较器推膜"这两个固定的量(V_B 调到从 (T + 0.5) θ 开始减 T 次一共正好 T·θ)。
  过不过看两件事:膜从 (n ± 2% 或 5%)·θ 开始(n = 1、T/2、T),发放数全对;减完以后膜电压和理想的差(T 步加起来)不超过 2% 或 5% 个 θ。另跑一组"只比阈值多 0.1–1 mV":判得晚,减的窗被切短。
最短周期按误差分开报,不能混着用(shortest_slot 的 error 一栏):
  "理想"        时钟和 V_B 都一点不差。只说明电路本身能多快,不能当设计值。
  "窗 ±50 ps"   V_B 调好以后,每一步的窗都长或短 50 ps(最坏的情况:T 步都往同一边偏;50 ps 是假设,和 speeds.py 里中、快两组脉冲宽度的误差一样大)。窗越短越要紧。
  "V_B ±5 mV"   V_B 偏 5 mV。包的大小 = 小电容 × (V_B − 开启电压 + 1.65 V),每步量到差约 0.3% 个 θ,和周期多长几乎无关,T 步加起来,放慢时钟没有用。
  "两样都有"     两种误差往同一边。
  neuron 每行的 window_allowed_ps、vb_allowed_mV:只有这一种误差时,误差多大还在 2% 以内(在量到的几点之间线性插值;50 和 5 是试过的最大值,表示"至少")。
怎么换算:判决时间和 C_m 无关,主要看输入差多少毫伏(阈值从 +0.2 V 换到 −0.2 V 慢不到一成);比较器推膜的毫伏数和 C_m 成反比,三值的两个比较器都接在膜上,约是一个的两倍;小电容和 C_m·θ 成正比,管子跟着加宽,电荷包的时间不变,不加宽就变慢(结果里 scaling_window_20ns 一段)。
失配:比较器的失调不在这里(另一个轴已经算了)。电荷包自己的失配单独抽样(packet_mismatch):每个神经元的包固定大一点或小一点,全片共用的 V_B 抵不掉,T 步加起来;闭环里没有加。
没算:版图的寄生(另有一格每个内部节点加 5 fF 看影响)、热噪声、V_B 和参考电压的产生(当理想电压源)、时钟树、位线放大器还在往膜上送的晚到的电荷。
分几段跑(--part,每段各自改 json 里自己的那几项,别的不动):blocks = 1、2、3、5 和零件;mismatch = 电荷包的失配;T4_… / T8_… = 一种 T、一个角、一段周期的闭环。不写就按顺序全跑(机器忙的时候约 20 分钟;每段 15–115 秒)。
"""
import argparse
import fcntl
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CWD, STEP2 = Path.cwd(), Path(__file__).resolve().parents[2]
for p in (STEP2, STEP2.parent / "step1-spiking-layer"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from experiments.spice.gf180 import HEADER, LINKS                    # noqa: E402
from experiments.spice.runner import run_ngspice                     # noqa: E402

VS, C_M = 1.65, 1e-12
DIFFS = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 50, 100)                  # mV
STAYS = (1, 2, 5, 10, 20)                                            # ns
LONG = 50.0                                                          # ns,"减完了"的参照
CORNERS = [(c, t) for c in ("typical", "ss", "ff") for t in (-40, 27, 125)]
SIZE = dict(wt=4.0, wi=4.0, wn=2.0, wp=2.0, wr=2.0)                  # µm:尾管、输入管、交叉耦合 n、p、复位管;L 都是 0.28
DT = 4e-12                                                           # 最大步长
GAPS = {("typical", 27): 0.3, ("ss", 125): 0.45, ("ss", -40): 0.35}   # ns:减的窗的命令比下一个时钟上沿早多少结束(按角取,让电荷包的栅在判决开始前关上)
NEAR = (0.1, 0.3, 1.0)                                               # mV:只比阈值多这么一点
D_WIN, D_VB = 50e-12, 5e-3                                           # 时钟和偏置的误差:减的窗长或短 50 ps,V_B 偏 5 mV
ERRS = {"窗 +50 ps": (D_WIN, 0.0), "窗 −50 ps": (-D_WIN, 0.0), "V_B +5 mV": (0.0, D_VB), "V_B −5 mV": (0.0, -D_VB), "两样都 +": (D_WIN, D_VB), "两样都 −": (-D_WIN, -D_VB)}
CASES = {"T4": (4, 0.2, True), "T8": (8, 0.1, False)}                # T、θ(V)、是不是三值
SLOTS = {("typical", 27): (6, 5, 4.5, 4, 3.5, 3, 2.4, 2, 1.8, 1.6, 1.4), ("ss", 125): (6, 5, 4.5, 4, 3.5, 3, 2.8, 2.6, 2.4, 2.2, 2), ("ss", -40): (6, 5, 4.5, 4, 3.5, 3, 2.4, 2, 1.8, 1.6, 1.4)}      # ns:试的周期
ERR_FROM = {("typical", 27): 1.6, ("ss", 125): 2.4, ("ss", -40): 1.6}      # ns:比这更短的周期只跑理想的(理想的都快不过了)


# ----------------------------------------------------------------------------- 网表

class Net:
    """攒网表行;管子自动编号,源漏面积按 0.44 µm 长的接触扩散区算。"""
    def __init__(self, title="cmp"):
        self.L, self.n = [f"Vdd vdd 0 {VS}", f"Vss vss 0 {-VS}", f"Vdc vdc 0 {VS}", f"Vsc vsc 0 {-VS}"], 0      # vdc / vsc:时钟反相器单独的电源,只为分开算耗电

    def add(self, *lines):
        self.L += lines

    def mos(self, typ, d, g, s, w, l=0.28):
        self.n += 1
        a, p = 0.44 * w, 2 * (w + 0.44)
        self.L.append(f"X{typ}{self.n} {d} {g} {s} {'vss' if typ == 'n' else 'vdd'} {typ}mos_3p3 w={w:.4g}u l={l:.4g}u as={a:.4g}p ad={a:.4g}p ps={p:.4g}u pd={p:.4g}u")

    def inv(self, i, o, wn=0.5, wp=None, lo="vss", hi="vdd"):
        self.mos("n", o, i, lo, wn)
        self.mos("p", o, i, hi, wp or 2.5 * wn)

    def nor(self, a, b, o, wn=0.5):
        self.mos("n", o, a, "vss", wn)
        self.mos("n", o, b, "vss", wn)
        self.mos("p", f"{o}_m", a, "vdd", 5 * wn)
        self.mos("p", o, b, f"{o}_m", 5 * wn)

    def clock(self, name, out, wave):
        """理想脉冲 → 两级反相器 → 节点 out。"""
        self.add(f"V{name} {name} 0 {wave}")
        self.inv(name, f"{name}_1", 1.0, lo="vsc", hi="vdc")
        self.inv(f"{name}_1", out, 3.0, lo="vsc", hi="vdc")

    def comparator(self, inp, inn, tag="", size=1.0, c_par=0.0, load=3):
        """inp > inn 时锁存器 s = 高、sb = 低。"""
        z = {k: v * size for k, v in SIZE.items()}
        t, p, q, x, y, xi, yi, s, sb = (k + tag for k in ("tl", "p", "q", "x", "y", "xi", "yi", "s", "sb"))
        self.mos("n", t, "clk", "vss", z["wt"])
        self.mos("n", p, inp, t, z["wi"])
        self.mos("n", q, inn, t, z["wi"])
        self.mos("n", x, y, p, z["wn"])
        self.mos("n", y, x, q, z["wn"])
        self.mos("p", x, y, "vdd", z["wp"])
        self.mos("p", y, x, "vdd", z["wp"])
        for k in (x, y, p, q):
            self.mos("p", k, "clk", "vdd", z["wr"])
            if c_par:
                self.add(f"Cpar{k} {k} 0 {c_par:.4g}")
        self.inv(x, xi, 1.5, 1.0)                                        # 翻转点故意做低:差很小时 x、y 会一起停在 −0.17 V 附近,普通反相器会两边都误翻
        self.inv(y, yi, 1.5, 1.0)
        self.nor(yi, sb, s)
        self.nor(xi, s, sb)
        for k in range(load):
            self.inv(s, f"{s}_l{k}")
            self.inv(sb, f"{sb}_l{k}")

    def packet(self, sign, en, w, cs, vb, l=0.5):
        """电荷包。en 高 = 减。sign = 1:从膜上取走(n 管,小电容接 −1.65 V);−1:送进膜(p 管,接 +1.65 V)。
        那只管子(长 l)的栅由一个接在 V_B 上的反相器推:关 = 电源轨,开 = V_B。复位管总是先关后开(比栅早一级关、晚一级开)。"""
        g = "n" if sign > 0 else "p"
        off, on, rst, gate, c = (k + g for k in ("off", "on", "rst", "gate", "c"))
        self.add(f"Vb{g} vb{g} 0 {vb:.8g}", f"Cs{g} {c} {'vss' if sign > 0 else 'vdd'} {cs:.6g}")
        self.inv(en, off, 1.0)
        self.inv(off, on, 1.0)
        self.nor(en, on, rst, 1.0)
        if sign > 0:
            self.inv(off, gate, 1.0, 4.0, hi="vbn")
            self.mos("n", "u", gate, c, w, l)                            # L 取 0.5 µm:膜电压对包的影响更小
            self.mos("n", c, rst, "vss", w / 2)
        else:
            self.inv(on, gate, 2.0, 2.5, lo="vbp")
            self.inv(rst, rst + "b", 1.0)
            self.mos("p", "u", gate, c, 2.5 * w, l)
            self.mos("p", c, rst + "b", "vdd", 1.25 * w)

    def share(self, en, w, cs):
        """开关电容(只搭了减的一边):en 低时小电容上极板接 0 V、下极板 +1.65 V;en 高时上极板接膜、下极板 −1.65 V。传输门 n 管宽 w、p 管 2.5 w。"""
        self.add(f"Cs c b {cs:.6g}")
        self.inv(en, "off", 2.0)
        self.inv("off", "on", 2.0)
        for a, g, gb in (("u", "on", "off"), ("0", "off", "on")):
            self.mos("n", a, g, "c", w)
            self.mos("p", a, gb, "c", 2.5 * w)
        self.inv("on", "b", w)

    def run(self, stop, probes, corner="typical", temp=27, dt=DT, seed=None):
        """seed 给了就打开失配(每只管子各抽一个阈值偏差),同一个 seed 抽到的一样。
        ngspice 偶尔会半路停下("timestep too small"),这时波形是截断的,不能用:步长缩小一点重跑,三次都不行就报错。"""
        probes, head = list(dict.fromkeys(probes)), HEADER.replace("typical", corner)
        if seed is not None:
            head = f".options seed={seed}\n" + head.replace("sw_stat_mismatch=0", "sw_stat_mismatch=1")
        for step in (dt, 0.75 * dt, 0.5 * dt):
            text = "\n".join(["* comparator", head, f".temp {temp}", ".options method=gear reltol=1e-4 abstol=1e-13 vntol=1e-7 chgtol=1e-17 num_threads=1"] + self.L
                             + [".control", "set wr_singlescale", "set wr_vecnames", "set numdgt=12", f"tran {step:.4g} {stop:.8g} 0 {step:.4g}", "wrdata wave.txt " + " ".join(probes), ".endc", ".end"]) + "\n"
            log, files = run_ngspice(text, files=("wave.txt",), links=LINKS)
            if "wave.txt" in files:
                names, body = files["wave.txt"].split("\n", 1)            # 和 runner.parse_wrdata 一样,只是快得多(一次跑上千个波形)
                names = names.split()
                w = dict(zip(names, np.array(body.split(), dtype=float).reshape(-1, len(names)).T))
                if w["time"][-1] > stop * (1 - 1e-6):
                    return w
        raise RuntimeError(log[-2000:])


def cross(t, v, level, after, rise=True, before=np.inf, last=False):
    """[after, before] 里第一次(last:最后一次)穿过 level 的时刻;没有就是 nan。"""
    s = (v - level) if rise else (level - v)
    i = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0) & (t[1:] > after) & (t[1:] < before))
    if not len(i):
        return float("nan")
    i = i[-1 if last else 0]
    return float(t[i] - s[i] / (s[i + 1] - s[i]) * (t[i + 1] - t[i]))


CORE, CLOCK = (("vdd", VS), ("vss", -VS)), (("vdc", VS), ("vsc", -VS))
CURRENTS = [f"i({n})" for n, _ in CORE + CLOCK]


def energy(w, a, b, sources=CORE):
    """[a, b] 里这些电源给出的能量(fJ)。"""
    t = w["time"]
    k = (t >= a) & (t <= b)
    return float(sum(-np.trapezoid(w[f"i({s})"][k] * v, t[k]) for s, v in sources)) * 1e15


# ----------------------------------------------------------------------------- 1、2、5:比较器

def two_cycles(diff, cm=0.2, prev=None, t_reset=5e-9, t_eval=5e-9, c_mem=None, dt=DT, corner="typical", temp=27, size=1.0, c_par=0.0, both=False):
    """先判一次 prev(V,默认和 diff 反号的 100 mV),复位 t_reset,再判 diff(V)。c_mem 给了就把 inp 接成浮空的膜电容(上电时充好)。both:像三值神经元那样,膜上再接一个比较器(参考在 −cm)。返回波形和第二次时钟上沿的时刻。"""
    prev = (-0.1 if diff > 0 else 0.1) if prev is None else prev
    n, t1, tr = Net(), 2e-9, min(0.1e-9, t_reset / 4)
    t2 = t1 + 3e-9 + t_reset                                             # 第一次判 3 ns,足够翻满
    n.clock("ck", "clk", f"PWL(0 {-VS} {t1} {-VS} {t1 + tr} {VS} {t1 + 3e-9:.6g} {VS} {t1 + 3e-9 + tr:.6g} {-VS} {t2:.8g} {-VS} {t2 + tr:.8g} {VS} {t2 + t_eval:.8g} {VS} {t2 + t_eval + tr:.8g} {-VS})")
    move = t1 + 2e-9                                                     # 第一次早已判完,判决期里换输入不影响结果
    if c_mem is None:
        for node, k in (("inp", 0.5), ("inn", -0.5)):
            n.add(f"V{node} {node} 0 PWL(0 {cm + k * prev:.9g} {move:.4g} {cm + k * prev:.9g} {move + tr:.4g} {cm + k * diff:.9g})")
    else:                                                                # 膜:浮空的 c_mem;开头用理想开关充到 cm + diff,之后断开;上一次的判决靠把参考端挪开
        n.add(".model SWM sw vt=0.5 vh=0.1 ron=100 roff=1e15", f"Vset set 0 PWL(0 1 {t2 - 1.2e-9:.6g} 1 {t2 - 1.1e-9:.6g} 0)", f"Vu uset 0 {cm + diff:.9g}", "Sm uset inp set 0 SWM", f"Cm inp 0 {c_mem:.4g}",
              f"Vinn inn 0 PWL(0 {cm + diff - prev:.9g} {move:.4g} {cm + diff - prev:.9g} {move + tr:.4g} {cm:.9g})")
    n.comparator("inp", "inn", size=size, c_par=c_par)
    if both:                                                             # 左右对称,所以 cm = −0.2 就是三值里 −θ 的那一个在判
        n.add(f"Voth oth 0 {-cm}")
        n.comparator("oth", "inp", tag="_o", size=size, c_par=c_par)
    w = n.run(t2 + t_eval + 4e-9, ["v(clk)", "v(x)", "v(y)", "v(xi)", "v(yi)", "v(s)", "v(sb)", "v(inp)"] + CURRENTS, corner, temp, dt)
    return w, cross(w["time"], w["v(clk)"], 0.0, t2 - 0.5e-9), t2


def decide(diff, **k):
    """一次判决的时间(ps):raw = 内部输出过反相器后到中点,mid / out = 锁存器输出到 50% / 90%(都取最后一次穿过:之后一直有效)。
    tau_wave:内部两节点之差从 30 mV 长到 300 mV 这段的指数时间常数;other:不该动的那一边的反相器输出最高到过几伏(低电平是 −1.65)。"""
    w, t0, t2 = two_cycles(diff, **k)
    t, up, end = w["time"], diff > 0, t2 + k.get("t_eval", 5e-9)
    a, a2, b, c = ("v(xi)", "v(yi)", "v(s)", "v(sb)") if up else ("v(yi)", "v(xi)", "v(sb)", "v(s)")
    last = lambda n, level, rise=True: (cross(t, w[n], level, t0, rise, end, True) - t0) * 1e12
    d = np.abs(w["v(x)"] - w["v(y)"])
    hi = cross(t, d, 0.3, t0)
    lo = cross(t, d, 0.03, t0, before=hi, last=True)
    k0 = (t > lo) & (t < hi)
    return dict(raw=last(a, 0.0), mid=last(b, 0.0), out=max(last(b, 0.8 * VS), last(c, -0.8 * VS, False)), tau_wave=float(1e12 / np.polyfit(t[k0], np.log(d[k0]), 1)[0]) if k0.sum() > 3 else None,
                other_V=float(w[a2][(t > t0) & (t < end)].max()))


def flip_point(span=30e-3, tol=2e-6, **k):
    """比较器翻转时的输入差(V),二分。"""
    lo, hi = -span, span
    while hi - lo > tol:
        m = (lo + hi) / 2
        w, t0, t2 = two_cycles(m, **k)
        up = np.interp(t2 + k.get("t_eval", 5e-9) - 0.2e-9, w["time"], w["v(x)"]) < 0
        lo, hi = (lo, m) if up else (m, hi)
    return (lo + hi) / 2 if span - max(-lo, hi) > 2 * tol else None        # None:记忆比 span 还大


def kick(diff, c_mem, cm=0.2, **k):
    """比较器推膜电压多少(mV):判决里最大的偏移、锁存器出结果时的偏移、复位以后还留下的。"""
    w, t0, t2 = two_cycles(diff, cm=cm, c_mem=c_mem, prev=-0.1 if diff > 0 else 0.1, **k)
    t, u = w["time"], w["v(inp)"]
    u0 = np.interp(t2 - 0.3e-9, t, u)
    s = (t > t2 - 0.3e-9) & (t < t2 + 4.9e-9)
    d = (u - u0) * 1e3
    done = cross(t, w["v(s)" if diff > 0 else "v(sb)"], 0.8 * VS, t0)
    return dict(comparators=1 + k.get("both", False), u_V=cm + diff, diff_mV=diff * 1e3, c_mem_pF=c_mem * 1e12, peak_mV=float(d[s][np.abs(d[s]).argmax()]), at_decision_mV=float(np.interp(done, t, d)), after_reset_mV=float(d[-1]))


def cycle_energy(diff, prev, **k):
    """一个周期(判决 + 复位)的耗电(fJ):[比较器、锁存器和负载, 两级时钟反相器]。"""
    w, _, t2 = two_cycles(diff, prev=prev, **k)
    return [energy(w, t2 - 0.2e-9, t2 + 8.8e-9, s) for s in (CORE, CLOCK)]


# ----------------------------------------------------------------------------- 3:减阈值

def subtract(kind, u0, window, w=4.0, theta=0.2, c_mem=C_M, vb=0.8, sign=1, corner="typical", temp=27, dt=DT, seed=None, l=0.5):
    """减一次:膜从 u0 开始,控制信号 en 高 window(s)。返回 (从 en 过中点算起的时间, 膜走了多少(取成正数), 关上以后 1.5 ns 走了多少)。"""
    n, t0 = Net(), 2e-9
    n.add(f"Cm u 0 {c_mem:.4g}", f".ic v(u)={u0:.9g}", f"Ven en0 0 PWL(0 {VS} {t0} {VS} {t0 + 5e-11:.8g} {-VS} {t0 + window:.8g} {-VS} {t0 + window + 5e-11:.8g} {VS})")
    n.inv("en0", "en", 1.0)
    if kind == "packet":
        n.packet(sign, "en", w, packet_cap(theta, c_mem), vb, l)
    else:
        n.share("en", w, share_cap(theta, c_mem))
    r = n.run(t0 + window + 1.8e-9, ["v(u)", "v(en)"], corner, temp, dt, seed)
    t, u = r["time"], (r["v(u)"][0] - r["v(u)"]) * sign
    return t - cross(t, r["v(en)"], 0.0, t0 - 0.2e-9), u, float(np.interp(t0 + window + 1.6e-9, t, u))


def step_of(**k):
    return subtract(**k)[2]


def settle(window, qs=(0.9, 0.99, 0.999), **k):
    """窗长 window 里走到"窗结束前的值"的 90% / 99% / 99.9% 的时间(ns),和关上开关以后的步长、关开关带来的那一下(mV)。"""
    t, u, step = subtract(window=window, **k)
    full = float(np.interp(window - 1e-10, t, u))
    return dict(**{f"t{100 * q:g}_ns": cross(t, u, full * q, 0) * 1e9 for q in qs}, step_mV=step * 1e3, switch_off_kick_mV=(step - full) * 1e3)


def packet_cap(theta, c_mem):
    return c_mem * theta / 1.25                                          # 小电容上的摆幅约 1.25 V


def share_cap(theta, c_mem):
    k = theta / (theta + 2 * VS)                                         # 膜电压正好 θ 时减 θ
    return c_mem * k / (1 - k)


def secant(f, a, b, tol, limit=VS):
    """割线法求 f = 0,从安全的一头 a 出发;走过头(f 给 None)就退回一半;不收敛或者顶到电源返回 None。"""
    fa, fb = f(a), f(b)
    for _ in range(12):
        if fb is None:
            b = (a + b) / 2
            fb = f(b)
        elif abs(fb) < tol:
            return b
        elif fa is None or fa == fb:
            return None
        else:
            a, fa, b = b, fb, float(np.clip(b - fb * (b - a) / (fb - fa), -limit, limit))
            fb = f(b)
    return None


def tune_vb(theta, window, sign=1, **k):
    """调 V_B 让窗长 window 的一个电荷包(膜从 2 θ 开始)正好是 θ。"""
    return secant(lambda v: subtract("packet", 2 * theta * sign, window, theta=theta, vb=v, sign=sign, **k)[2] - theta, 0.7 * sign, 0.9 * sign, 1e-4 * theta)


# ----------------------------------------------------------------------------- 4:整个神经元,T 次"比较 + 减阈值"

def neuron(u0, T, theta, half, gap=None, vb=(0.8, None), off=(0.0, 0.0), d_win=0.0, d_vb=0.0, w=4.0, c_mem=C_M, corner="typical", temp=27, dt=DT):
    """膜从 u0 开始,跑 T 个周期(周期 = 2·half:时钟高的一半判决,低的一半减、同时比较器复位;减的窗的命令在下一个时钟上沿之前 gap 结束,不给就按角取 GAPS)。
    vb = (减的 V_B, 加的 V_B),后一个是 None 就是二值。off:正负两个比较器参考电压的修正(V)。d_win、d_vb:时钟和偏置的误差——每一步的窗都长 d_win(s),V_B 的大小偏 d_vb(V)(正 = 包变大)。
    spikes:每个周期 +1 / 0 / −1;u:每个周期末(下一个时钟上沿之前,比较器已经复位,它推的那一下已经退回去)的膜电压;energy_fJ:每个周期的耗电(比较器、锁存器、门、电荷包、推栅的 V_B),clock_fJ:两个时钟各两级反相器每个周期的耗电(实际上由许多神经元分摊);
    gate_off_ps:第一次减完,电荷包的栅过半摆幅的时刻比下一个时钟上沿(比较器自己的时钟)早多少(负 = 晚了,判决已经开始)。"""
    gap = GAPS[corner, temp] * 1e-9 if gap is None else gap
    vb = tuple(v and v + np.sign(v) * d_vb for v in vb)
    n, t00, tr = Net(), 2e-9, 0.05e-9
    t1 = t00 + 2 * half                                                  # 先空转一个周期(膜用开关按在 0 V,不发),低的那一半里换成 u0,时钟上沿之前放开
    n.add(".model SWM sw vt=0.5 vh=0.1 ron=20 roff=1e15", f"Vset set 0 PWL(0 1 {t1 - 0.03e-9:.8g} 1 {t1 - 0.02e-9:.8g} 0)", f"Vu uset 0 PWL(0 0 {t00 + 1.2 * half:.8g} 0 {t00 + 1.2 * half + tr:.8g} {u0:.9g})",
          "Sm uset u set 0 SWM", f"Cm u 0 {c_mem:.4g}", f"Vrp refp 0 {theta + off[0]:.9g}")
    n.clock("ck", "clk", f"PULSE({-VS} {VS} {t00} {tr} {tr} {half - tr:.8g} {2 * half:.8g})")
    n.clock("cs", "phb", f"PULSE({VS} {-VS} {t00 + half:.8g} {tr} {tr} {half - gap - tr + d_win:.8g} {2 * half:.8g})")      # 低 = 允许减
    sides = [(1, "a", "u", "refp", vb[0])]
    if vb[1] is not None:
        n.add(f"Vrn refn 0 {-theta - off[1]:.9g}")
        sides.append((-1, "b", "refn", "u", vb[1]))
    for sign, g, inp, inn, v in sides:
        n.comparator(inp, inn, tag=g, load=1)
        n.nor(f"sb{g}", "phb", f"en{g}", 1.0)                             # 发了脉冲而且允许减
        n.packet(sign, f"en{g}", w, packet_cap(theta, c_mem), v)
    r = n.run(t1 + 2 * half * T + 0.1e-9, ["v(clk)", "v(u)"] + CURRENTS + [f"v(sb{g})" for _, g, *_ in sides] + [f"i(vb{'n' if sign > 0 else 'p'})" for sign, *_ in sides] + [f"v(gate{'n' if sign > 0 else 'p'})" for sign, *_ in sides], corner, temp, dt)
    t = r["time"]
    at = lambda k, node, x: float(np.interp(t1 + 2 * half * (k + x), t, r[node]))
    spikes, gate_off = [sum(sign for sign, g, *_ in sides if at(k, f"v(sb{g})", 0.7) < 0) for k in range(T)], None
    if T > 1 and spikes[0]:
        up, v = spikes[0] > 0, vb[0 if spikes[0] > 0 else 1]
        gate_off = 1e12 * (cross(t, r["v(clk)"], 0.0, t1 + 1.8 * half) - cross(t, r["v(gaten)" if up else "v(gatep)"], (v - spikes[0] * VS) / 2, t1 + half, not up, t1 + 2.8 * half, True))
    return dict(spikes=spikes, gate_off_ps=gate_off, u=[at(k, "v(u)", 1.0) for k in range(T)],
                energy_fJ=[energy(r, t1 + 2 * half * k, t1 + 2 * half * (k + 1), CORE + tuple(zip(("vbn", "vbp"), vb))[:len(sides)]) for k in range(T)],
                clock_fJ=energy(r, t1, t1 + 2 * half * T, CLOCK) / T)


def neuron_vb(sign, T, theta, half, ternary, **k):
    """在这个周期下调一边的 V_B:从 (T + 0.5) θ 开始,T 次一共正好减 T·θ(把 T 次的总误差调到 0,误差往两边留的余地一样大)。另一边不发,它的 V_B 是多少没关系。"""
    def miss(v):
        r = neuron(sign * (T + 0.5) * theta, T + 1, theta, half, vb=((v, -1.0 if ternary else None) if sign > 0 else (0.8, v)), **k)
        return ((T + 0.5) * theta - sign * r["u"][-1]) / abs(sum(r["spikes"])) - theta if r["spikes"][:T] == [sign] * T else None
    a = 0.5 if theta < 0.15 else 0.7                                     # V_B 小 = 包小,一定够发 T 次
    return secant(miss, sign * a, sign * (a + 0.1), 2e-4 * theta)


def neuron_ref(sign, theta, half, ternary, **k):
    """一边的比较器参考电压要修正多少(V,抵掉比较器推膜的那一下):二分出"膜 = θ + x 时刚好翻"的 x,返回 −x。"""
    lo, hi = (-2e-3, 14e-3) if sign > 0 else (-14e-3, 2e-3)               # 比较器总把膜往下推
    a, b = lo, hi
    while hi - lo > 6e-5:
        x = (lo + hi) / 2
        lo, hi = (lo, x) if neuron(sign * (theta + x), 1, theta, half, vb=(0.8, -1.0 if ternary else None), **k)["spikes"][0] == sign else (x, hi)
    return None if lo == a or hi == b else -(lo + hi) / 2


def after_shift(sign, theta, half, vb, off, **k):
    """刚减过一次以后,比较器的阈值比静止时挪了多少(θ 的百分数):二分膜从 2 θ + x 开始、第二次刚好翻的 x,换成"减完、全部停稳"的膜电压,减去 θ。栅关得太晚,包的尾巴落进下一次判决,就会挪。"""
    go = lambda x: neuron(sign * (2 * theta + x), 2, theta, half, vb=vb, off=off, **k)
    lo, hi, r = -0.05 * theta, 0.05 * theta, go(-0.05 * theta)
    step = 1.95 * theta - abs(r["u"][1])
    if r["spikes"] != [sign, 0]:
        return None
    while hi - lo > 1e-4:
        x = (lo + hi) / 2
        lo, hi = (lo, x) if go(x)["spikes"][1] == sign else (x, hi)
    return None if hi == 0.05 * theta else 100 * ((lo + hi) / 2 + theta - step) / theta


def allowed(points, limit):
    """[(误差的大小, 剩下的误差 %)](误差从负到正,中间一点是 0):这种误差正负各最多多大,剩下的还在 ±limit 以内,取小的一边;两点之间线性插值,到头还没超就写到头的值。中间那点就超了返回 None。"""
    xs, es = np.array(sorted(points)).T
    if abs(np.interp(0, xs, es)) > limit:
        return None
    grid = np.linspace(0, xs[-1], 2001)
    ok = [np.abs(np.interp(s * grid, xs, es)) <= limit for s in (1, -1)]
    return float(min(grid[-1] if o.all() else grid[np.argmin(o) - 1] for o in ok))


def fit(rows):
    """判决时间对 ln(1 / 输入差) 的直线(只用 5 mV 以下):斜率 = 再生时间常数(ps)。"""
    k = [r for r in rows if abs(r["diff_mV"]) <= 5]
    return float(-np.polyfit(np.log([abs(r["diff_mV"]) for r in k]), [r["raw"] for r in k], 1)[0])


def reach(points, level):
    """[(时间, 记忆 mV)] 里记忆降到 level 的时间,对数插值;头一个点就够小或者一直不够小返回 None。"""
    for (a, va), (b, vb) in zip(points, points[1:]):
        if va is not None and va >= level > vb:
            return float(a + (b - a) * np.log(va / level) / np.log(va / vb))
    return None


def spikes_from_steps(steps, theta, T):
    """按量到的"一次减多少"(膜电压 → 步长,线性插值,单位 V)推算:膜电压至少要几个 θ 才发得满 T 个;从 (T + 0.5) θ 开始减 T 次以后还剩多少(θ)。理想的是 T 和 0.5。"""
    us, ds = np.array(sorted(steps)).T
    ds = ds * theta / np.interp(theta, us, ds)                            # 先把"膜 = θ 时减 θ"调准
    step = lambda u: np.interp(u, us, ds) if u <= us[-1] else ds[-1] + (u - us[-1]) * (ds[-1] - ds[-2]) / (us[-1] - us[-2])
    def go(u):
        n = 0
        for _ in range(T):
            if u < theta:
                break
            u, n = u - step(u), n + 1
        return n, u / theta
    need = next(x for x in np.arange(T - 1, 3 * T, 0.01) if go(x * theta)[0] == T)
    u = (T + 0.5) * theta
    for _ in range(T):
        u -= step(u)
    return dict(T=T, need_theta=float(need), left_theta=float(u / theta))


NOM = dict(corner="typical", temp=27)
GROUP = {"xlong": (5, 99), "long": (3.5, 5), "mid": (2.4, 3.5), "short": (0, 2.4)}      # 一个角的周期分四段跑(ns,含头不含尾)
PARTS = ["blocks", "mismatch"] + [f"{c}_{corner}{t}_{g}" for c in CASES for corner, t in SLOTS for g in GROUP]


def head():
    """json 开头不随计算变的说明。"""
    return dict(supply_V=[-VS, VS], c_mem_pF=C_M * 1e12, theta_V={c: th for c, (_, th, _) in CASES.items()}, size_um=SIZE, dt_ps=DT * 1e12, gap_ns={f"{c} {t}": g for (c, t), g in GAPS.items()}, error_tried=dict(window_ps=D_WIN * 1e12, vb_mV=D_VB * 1e3), notes=dict(
        decision="raw:内部输出过一个反相器后到中点;mid / out:锁存器输出到 50% / 90%,上一次的结果取相反的(锁存器要翻);都从比较器的时钟过中点算起",
        kickback="comparators = 1:二值(膜上一个比较器);2:三值(膜上两个比较器)。u_V:判决开始时的膜电压,diff_mV:它比在判的那个阈值高多少",
        subtract="时间从控制信号 en 过中点算起;left_pct = 窗长 1、2、5、10、20 ns 比 50 ns 少减的百分数;packet 的 V_B 调到窗长 2 ns 时正好减 0.2 V(tt、27 °C),角和温度变了没有重新调",
        step_vs_membrane="窗长 2 ns(短周期里真正用的窗见 packet_at_slot);need_theta:膜至少要几个 θ 才发得满 T 个(理想 = T);left_theta:从 T + 0.5 个 θ 减 T 次以后剩几个 θ(理想 = 0.5);都由量到的步长推算",
        scaling_window_20ns="窗长 20 ns,t90 / t99 = 走到窗结束时的 90% / 99%;V_B 没有重新调;推开关栅的反相器没有跟着加宽",
        packet_mismatch="每个样本的管子各抽一个阈值偏差(sw_stat_mismatch = 1);sd_pct_per_step:一步的标准差(θ 的百分数);after_T:T 步加起来(同一个神经元每步错得一样);over_2pct:T 步以后偏过 2% 的神经元占百分之几(先减去平均,平均由共用的 V_B 抵掉)",
        packet_at_slot="单独的一个电荷包,窗长和 V_B 取这个周期里真正用的;change_pct:窗长 ±50 ps、V_B ±5 mV 时一步变多少;extra_pct_of_theta_per_theta:膜每高一个 θ 多减多少",
        neuron="slot_ns 是一次比较加一次减的周期,高低各一半;前面几列是时钟和 V_B 都准的(理想),with_error 是有误差的(膜从 (T ± 2% 或 5%) θ 开始,和只多 0.1 mV);energy 不含 clock_buffers(两个时钟各两级反相器,实际由许多神经元分摊);gate_off_ps:栅比下一次判决的时钟早多少关(两边里最晚的,负 = 晚了);after_subtract_shift_pct:刚减过一次以后阈值挪多少(正、负两边)",
        shortest_slot="error = 理想:时钟和 V_B 都准,不能当设计值;其余见 error_tried,两个方向的误差都要过。slot_ns = null:试过的最长的周期也不过",
        slot_from_parts="判决(输入差 0.1 mV)+ max(复位, 减的窗 + gap);时钟和 V_B 都准"))


def blocks(ex, go):
    """1、2、3、5,和由零件加起来的周期。"""
    kt, res = [dict(corner=c, temp=t) for c, t in CORNERS], {}
    # 1 判决时间
    todo = [dict(diff=s * d * 1e-3, cm=cm, **k) for k in kt for cm in ((0.2, -0.2, 0.1) if k == NOM else (0.2, -0.2)) for d in DIFFS for s in (1, -1)]
    res["decision"] = rows = [dict(corner=a["corner"], temp=a["temp"], cm_V=a["cm"], diff_mV=round(a["diff"] * 1e3, 3), **r) for a, r in zip(todo, go(decide, todo))]
    res["decision_summary"] = []
    for k in kt:
        for cm in (0.2, -0.2, 0.1):
            sel = [r for r in rows if (r["corner"], r["temp"], r["cm_V"]) == (k["corner"], k["temp"], cm)]
            if sel:
                worst = lambda d: max(r["out"] for r in sel if abs(r["diff_mV"]) == d)
                res["decision_summary"].append(dict(**k, cm_V=cm, tau_ps=fit(sel), tau_wave_ps=max(r["tau_wave"] for r in sel if abs(r["diff_mV"]) == 0.05), wrong_side_max_V=max(r["other_V"] for r in sel),
                                                    **{f"out_{d}mV_ps": worst(d) for d in (0.05, 0.1, 1, 10, 100)}))

    # 2 复位:上一次判了 +100 mV,复位 t 以后翻转点偏多少
    grid = (0.25, 0.3, 0.35, 0.4, 0.5, 0.6)
    k3 = [NOM, dict(corner="ss", temp=125), dict(corner="ff", temp=-40)]
    todo = [dict(k, t_reset=t * 1e-9, prev=0.1, t_eval=3e-9, tol=2e-6) for k in k3 for t in grid]
    mem = [dict(corner=a["corner"], temp=a["temp"], reset_ns=round(a["t_reset"] * 1e9, 3), memory_mV=None if v is None else abs(v) * 1e3) for a, v in zip(todo, go(flip_point, todo))]
    res["reset_memory"] = mem
    res["reset_needed"] = [dict(**k, reset_ns_for_0p1mV=reach([(r["reset_ns"], r["memory_mV"]) for r in mem if (r["corner"], r["temp"]) == (k["corner"], k["temp"])], 0.1)) for k in k3]

    # 5 比较器推膜:膜上一个比较器(二值)和两个(三值);大小;寄生
    todo = [dict(diff=d, c_mem=c * 1e-12, both=b) for b in (False, True) for c in (0.5, 1, 2, 5) for d in (0.02, -0.02, 0.2, 0.6)] + [dict(diff=d, c_mem=C_M, both=True, cm=-0.2) for d in (0.02, -0.02, -0.6)]
    res["kickback"] = go(kick, todo)
    todo = [dict(c_mem=c * 1e-12, tol=1e-5, both=b, cm=cm) for b, cm in ((False, 0.2), (False, 0.1), (True, 0.2), (True, -0.2)) for c in (0.5, 1, 2, 5)]
    res["kickback_offset"] = [dict(comparators=1 + a["both"], threshold_V=a["cm"], c_mem_pF=a["c_mem"] * 1e12, offset_mV=v * 1e3) for a, v in zip(todo, go(flip_point, todo))]
    out = []
    for v in (dict(), dict(size=0.5), dict(size=2.0), dict(c_par=5e-15)):
        d = go(decide, [dict(diff=x * 1e-3, **v) for x in DIFFS])
        e = go(cycle_energy, [dict(diff=1e-3, prev=-0.1, **v), dict(diff=1e-3, prev=0.1, **v), dict(diff=0.1, prev=-0.1, **v)])
        out.append(dict(size=v.get("size", 1.0), node_parasitic_fF=v.get("c_par", 0) * 1e15, tau_ps=fit([dict(diff_mV=x, **r) for x, r in zip(DIFFS, d)]), out_1mV_ps=d[4]["out"], out_0p05mV_ps=d[0]["out"],
                        energy_flip_fJ=e[0][0], energy_same_fJ=e[1][0], energy_flip_100mV_fJ=e[2][0], clock_buffer_fJ=e[0][1], kick_peak_mV=kick(0.02, C_M, **v)["peak_mV"]))
    res["comparator_variants"] = out

    # 3 减阈值:V_B 先调到"2 ns 的窗正好 θ"
    base = [dict(kind="share", w=w) for w in (1.0, 2.0, 4.0, 8.0)] + [dict(kind="packet", w=w, sign=s) for s in (1, -1) for w in (2.0, 4.0, 8.0)]
    vbs = [0.0] * 4 + go(tune_vb, [dict(theta=0.2, window=2e-9, sign=b["sign"], w=b["w"]) for b in base[4:]])
    todo = [dict(b, vb=v, **k) for b, v in zip(base, vbs) for k in (kt if b["w"] == 4.0 else [NOM])]
    at = [dict(kind=a["kind"], sign=a.get("sign", 1), w=a["w"], vb=a["vb"], corner=a["corner"], temp=a["temp"], u0=0.4 * a.get("sign", 1)) for a in todo]
    ref = go(settle, [dict(a, window=LONG * 1e-9) for a in at])
    got = iter(go(step_of, [dict(a, window=t * 1e-9) for a in at for t in STAYS]))
    res["subtract"] = []
    for a, f in zip(at, ref):
        st = {t: next(got) * 1e3 for t in STAYS}
        long = f.pop("step_mV")
        res["subtract"].append(dict(kind=a["kind"], sign=a["sign"], w_um=a["w"], corner=a["corner"], temp=a["temp"], vb_V=a["vb"], step_long_mV=long, **f, left_pct={str(t): 100 * (1 - v / long) for t, v in st.items()}, step_2ns_mV=st[2]))
    vb4 = {b["sign"]: v for b, v in zip(base, vbs) if b["kind"] == "packet" and b["w"] == 4.0}
    vb1 = tune_vb(0.1, 2e-9)
    kinds = [("share", 1, 0.2, 4, 0.0), ("packet", 1, 0.2, 4, vb4[1]), ("packet", -1, 0.2, 4, vb4[-1]), ("share", 1, 0.1, 8, 0.0), ("packet", 1, 0.1, 8, vb1)]
    us = {th: [th * x for x in (1, 0.25 * T + 0.5, 0.5 * T, 0.75 * T, T)] for _, _, th, T, _ in kinds}
    got = iter(go(step_of, [dict(kind=k, sign=s, u0=u * s, window=2e-9, vb=v, theta=th) for k, s, th, _, v in kinds for u in us[th]]))
    res["step_vs_membrane"] = []
    for k, s, th, T, _ in kinds:
        st = [next(got) for _ in us[th]]
        res["step_vs_membrane"].append(dict(kind=k, sign=s, theta_V=th, window_ns=2.0, u_V=us[th], step_mV=[x * 1e3 for x in st], extra_pct_of_theta_per_theta=float(100 * np.polyfit(us[th], st, 1)[0]), **spikes_from_steps(list(zip(us[th], st)), th, T)))
    # 膜电容、阈值变大:管子跟着变宽和不变
    sc = [(c, th, w) for c, th, w in ((1, 0.1, 2), (1, 0.1, 4), (1, 0.2, 4), (2, 0.2, 4), (2, 0.2, 8), (5, 0.2, 4), (5, 0.2, 20), (10, 0.2, 4), (10, 0.2, 40))]
    sc = [(k, *x) for k in ("share", "packet") for x in sc]
    got = go(settle, [dict(kind=k, u0=2 * th, window=20e-9, theta=th, c_mem=c * 1e-12, w=float(w), vb=vb4[1]) for k, c, th, w in sc])
    res["scaling_window_20ns"] = [dict(kind=k, c_mem_pF=c, theta_V=th, w_um=w, **g) for (k, c, th, w), g in zip(sc, got)]

    # 由零件加起来:判决(输入差 0.1 mV,两种共模里慢的)+ max(复位, 减的窗 + gap)
    res["slot_from_parts"] = []
    for k in k3:
        gap = GAPS.get((k["corner"], k["temp"]), 0.3)
        dec = max(r["out_0.1mV_ps"] for r in res["decision_summary"] if (r["corner"], r["temp"]) == (k["corner"], k["temp"])) / 1e3
        rst = next(r["reset_ns_for_0p1mV"] for r in res["reset_needed"] if (r["corner"], r["temp"]) == (k["corner"], k["temp"]))
        sh = next(r["t99.9_ns"] for r in res["subtract"] if (r["kind"], r["w_um"], r["corner"], r["temp"]) == ("share", 4.0, k["corner"], k["temp"]))
        for name, win in (("share,减到 99.9%", sh), ("packet,窗 0.7 ns", 0.7), ("packet,窗 1 ns", 1.0), ("packet,窗 2 ns", 2.0)):
            t = dec + max(rst, win + gap)
            res["slot_from_parts"].append(dict(**k, how=name, decide_ns=dec, reset_ns=rst, window_ns=win, gap_ns=gap, slot_ns=t, T4_ns=4 * t, T8_ns=8 * t))

    # 步长缩到 1/3
    mem2 = lambda x: reach([(0.4, abs(x[0]) * 1e3), (0.5, abs(x[1]) * 1e3)], 0.1)
    res["finer_step_check"] = finer(ex, {
        "decision_0.05mV_ps": (decide, [dict(diff=5e-5)], lambda x: x[0]["out"]), "decision_1mV_ps": (decide, [dict(diff=1e-3)], lambda x: x[0]["out"]), "decision_100mV_ps": (decide, [dict(diff=0.1)], lambda x: x[0]["out"]),
        "reset_ns_for_0p1mV": (flip_point, [dict(prev=0.1, t_reset=t * 1e-9, t_eval=3e-9, tol=2e-6) for t in (0.4, 0.5)], mem2), "kick_peak_mV": (kick, [dict(diff=0.02, c_mem=C_M)], lambda x: x[0]["peak_mV"]),
        "kick_peak_two_comparators_mV": (kick, [dict(diff=0.02, c_mem=C_M, both=True)], lambda x: x[0]["peak_mV"]), "kick_offset_two_comparators_mV": (flip_point, [dict(c_mem=C_M, tol=2e-6, both=True)], lambda x: x[0] * 1e3),
        "energy_flip_fJ": (cycle_energy, [dict(diff=1e-3, prev=-0.1)], lambda x: x[0][0]), "share_1ns_mV": (step_of, [dict(kind="share", u0=0.4, window=1e-9)], lambda x: x[0] * 1e3),
        "share_t99.9_ns": (settle, [dict(kind="share", u0=0.4, window=10e-9)], lambda x: x[0]["t99.9_ns"]), "packet_1ns_mV": (step_of, [dict(kind="packet", u0=0.4, window=1e-9, vb=vb4[1])], lambda x: x[0] * 1e3),
        "packet_minus_1ns_mV": (step_of, [dict(kind="packet", u0=-0.4, window=1e-9, vb=vb4[-1], sign=-1)], lambda x: x[0] * 1e3)})
    return res


def finer(ex, probe):
    """{名字: (函数, 参数表, 从结果里取哪个数)}:步长缩到 1/3 变多少。"""
    runs = {(n, dt): [ex.submit(f, **a, dt=dt) for a in items] for n, (f, items, _) in probe.items() for dt in (DT, DT / 3)}
    val = {k: probe[k[0]][2]([x.result() for x in v]) for k, v in runs.items()}
    return {n: dict(used=val[n, DT], third=val[n, DT / 3], change_pct=100 * abs(val[n, DT / 3] / val[n, DT] - 1)) for n in probe}


def mismatch(ex, go, samples=200):
    """电荷包自己的失配:窗长取短周期里用的和长的,V_B 各自调好(没有失配时正好 θ);再试把那只管子加宽、加长。"""
    todo = [(case, s, win, w, l) for case, s in (("T4", 1), ("T4", -1), ("T8", 1)) for win, w, l in ((0.6, 4.0, 0.5), (1.7, 4.0, 0.5), (1.7, 16.0, 0.5), (1.7, 8.0, 1.0))]
    arg = [dict(theta=CASES[c][1], sign=s, window=win * 1e-9, w=w, l=l) for c, s, win, w, l in todo]
    vbs, rows = go(tune_vb, arg), []
    jobs = [[ex.submit(step_of, kind="packet", u0=2 * a["theta"] * a["sign"], vb=v, seed=q + 1, **a) for q in range(samples)] if v else None for a, v in zip(arg, vbs)]
    for (case, s, win, w, l), a, v, js in zip(todo, arg, vbs, jobs):
        row = dict(case=case, sign=s, window_ns=win, w_um=w if s > 0 else 2.5 * w, l_um=l, vb_V=v)
        if js:
            e = np.array([j.result() for j in js]) / a["theta"] * 100
            T, d = CASES[case][0], e - e.mean()
            row.update(samples=samples, mean_pct=float(e.mean() - 100), sd_pct_per_step=float(e.std(ddof=1)), T=T, sd_pct_after_T=float(T * e.std(ddof=1)), worst_pct_after_T=float(T * np.abs(d).max()), over_2pct=float(100 * np.mean(T * np.abs(d) > 2)))
        rows.append(row)
    return dict(packet_mismatch=rows)


def loop(ex, go, case, corner, temp, group):
    """4:整个神经元在一个角下的闭环(group:只跑哪一段周期)。每个周期长度先调 V_B 和参考电压,再跑理想的和有误差的。"""
    (T, th, tern), signs, me = CASES[case], (1, -1) if CASES[case][2] else (1,), dict(case=case, corner=corner, temp=temp)
    slots, gap = [s for s in SLOTS[corner, temp] if GROUP[group][0] <= s < GROUP[group][1]], GAPS[corner, temp]
    base = {s: dict(theta=th, half=s / 2 * 1e-9, corner=corner, temp=temp) for s in slots}
    knobs = {s: [(ex.submit(neuron_vb, g, T, ternary=tern, **base[s]), ex.submit(neuron_ref, g, ternary=tern, **base[s])) for g in signs] for s in reversed(slots)}
    cal = {}
    for s in slots:
        v, o = zip(*((a.result(), b.result()) for a, b in knobs[s]))
        cal[s] = None if None in v + o else dict(vb=(v + (None,))[:2], off=(o + (0.0,))[:2])
    good, errs_at = [s for s in slots if cal[s]], lambda s: ERRS if s >= ERR_FROM[corner, temp] else {}
    jobs, shift, single = {}, {}, {}
    for s in good:
        k = dict(base[s], **cal[s])
        for g in signs:
            for m in (-0.05, -0.02, 0.02, 0.05):
                for n in (1, T // 2, T):
                    jobs[s, "理想", g * (n + m), None] = ex.submit(neuron, u0=g * (n + m) * th, T=T + 1, **k)
                for e, (dw, dv) in errs_at(s).items():                     # 多跑一个不发的周期:最后一次减完、关上以后才读
                    jobs[s, e, g * (T + m), None] = ex.submit(neuron, u0=g * (T + m) * th, T=T + 1, d_win=dw, d_vb=dv, **k)
            for d in NEAR:
                jobs[s, "理想", g, d] = ex.submit(neuron, u0=g * (th + d * 1e-3), T=2, **k)
            for e, (dw, dv) in errs_at(s).items():
                jobs[s, e, g, NEAR[0]] = ex.submit(neuron, u0=g * (th + NEAR[0] * 1e-3), T=2, d_win=dw, d_vb=dv, **k)
            shift[s, g] = ex.submit(after_shift, g, **k)
            v, win = cal[s]["vb"][0 if g > 0 else 1], (s / 2 - gap) * 1e-9
            for name, x, dw, dv in [("base", T / 2, 0, 0), ("+win", T / 2, D_WIN, 0), ("-win", T / 2, -D_WIN, 0), ("+vb", T / 2, 0, D_VB), ("-vb", T / 2, 0, -D_VB), ("lo", 1, 0, 0), ("hi", T, 0, 0)]:
                single[s, g, name] = ex.submit(step_of, kind="packet", sign=g, u0=g * x * th, window=win + dw, theta=th, vb=v + g * dv, corner=corner, temp=temp)
    got, rows, at = {k: j.result() for k, j in jobs.items()}, [], []

    def judge(s, e):
        """一种误差下:发放数错几个、剩下的误差最大多少、只多一点点时差多少。"""
        bad, err, near = {2: 0, 5: 0}, {}, {}
        for (s1, e1, u, d), r in got.items():
            if (s1, e1) != (s, e):
                continue
            if d:                                                         # 只比阈值多一点点:判得晚,减的窗被切短;离"减 0 个"和"减 1 个"里近的那个差多少
                gone = 100 * abs(u * th + np.sign(u) * d * 1e-3 - r["u"][-1]) / th
                near[f"{d}mV"] = max(near.get(f"{d}mV", 0.0), float(min(gone, abs(gone - 100))))
                continue
            n = sum(r["spikes"])
            bad[round(100 * abs(abs(u) - round(abs(u))))] += abs(n) != min(int(abs(u)), T) or n * u < 0
            err[u] = 100 * (r["u"][-1] - (u - n) * th) / th
        return dict(wrong_counts={f"{m}%": v for m, v in bad.items()}, cases_each=len(err) // 2, worst_left_error_pct=float(max(map(abs, err.values()))), near_threshold_error_pct=near), err

    for s in slots:
        c = cal[s]
        row = dict(**{k: me[k] for k in ("case",)}, T=T, corner=corner, temp=temp, slot_ns=s, all_slots_ns=s * T, window_ns=round(s / 2 - gap, 4), vb_V=c and c["vb"], ref_shift_mV=c and [o * 1e3 for o in c["off"]])
        if c:
            ideal, e0 = judge(s, "理想")
            errs = {e: judge(s, e) for e in errs_at(s)}
            mine = [(u, r) for (s1, e, u, d), r in got.items() if s1 == s and e == "理想" and not d]
            spk, quiet = [[x for _, r in mine for n, x in zip(r["spikes"], r["energy_fJ"]) if bool(n) == b] for b in (True, False)]
            room = lambda a, b, size: min((allowed([(-size, errs[b][1][u]), (0.0, e0[u]), (size, errs[a][1][u])], 2) for u in errs[a][1]), key=lambda x: -1 if x is None else x)
            row.update(ideal, gate_off_ps=float(min(r["gate_off_ps"] for u, r in mine if r["gate_off_ps"] is not None)), after_subtract_shift_pct=[shift[s, g].result() for g in signs], with_error={e: x for e, (x, _) in errs.items()},
                       window_allowed_ps=room("窗 +50 ps", "窗 −50 ps", D_WIN * 1e12) if errs else None, vb_allowed_mV=room("V_B +5 mV", "V_B −5 mV", D_VB * 1e3) if errs else None, energy_spike_fJ=float(np.mean(spk)), energy_quiet_fJ=float(np.mean(quiet)), clock_buffers_fJ=float(np.mean([r["clock_fJ"] for _, r in mine])))
            for g in signs:
                x = {n: single[s, g, n].result() for n in ("base", "+win", "-win", "+vb", "-vb", "lo", "hi")}
                at.append(dict(**me, sign=g, slot_ns=s, window_ns=row["window_ns"], vb_V=c["vb"][0 if g > 0 else 1], step_mV=x["base"] * 1e3, change_pct={"窗 +50 ps": 100 * (x["+win"] / x["base"] - 1), "窗 −50 ps": 100 * (x["-win"] / x["base"] - 1), "V_B +5 mV": 100 * (x["+vb"] / x["base"] - 1), "V_B −5 mV": 100 * (x["-vb"] / x["base"] - 1)},
                               extra_pct_of_theta_per_theta=100 * (x["hi"] - x["lo"]) / th / (T - 1)))
        rows.append(row)

    res = dict(neuron=rows, packet_at_slot=at)

    if group != "mid":
        return res
    if (case, corner) == ("T4", "ss"):                                    # gap 不按角放长(都用典型的 0.3)会怎样
        k = dict(base[3], gap=GAPS["typical", 27] * 1e-9)
        v, o = [go(f, [dict(sign=g, ternary=tern, **k, **({"T": T} if f is neuron_vb else {})) for g in signs]) for f in (neuron_vb, neuron_ref)]
        sh = go(after_shift, [dict(sign=g, vb=v, off=o, **k) for g in signs])
        off = go(neuron, [dict(u0=g * 2.5 * th, T=2, vb=v, off=o, **k) for g in signs])
        res["short_gap_check"] = [dict(**me, slot_ns=3, gap_ns=GAPS["typical", 27], sign=g, gate_off_ps=r["gate_off_ps"], after_subtract_shift_pct=x) for g, r, x in zip(signs, off, sh)]
    if (corner, temp) == ("typical", 27):
        k, u = dict(base[3], T=T + 1, **cal[3]), (T + 0.05) * th
        left = lambda x: (u - x[0]["u"][-1]) * 1e3
        res["finer_step_check"] = finer(ex, {f"neuron_{case}_total_subtracted_mV": (neuron, [dict(k, u0=u)], left), f"neuron_{case}_total_window_minus_50ps_mV": (neuron, [dict(k, u0=u, d_win=-D_WIN)], left),
                                             f"neuron_{case}_energy_spike_fJ": (neuron, [dict(k, u0=u)], lambda x: x[0]["energy_fJ"][1])})
    return res


def shortest(rows):
    """一种 T、一个角的闭环各行(所有周期都跑过)→ 每种误差、每个上限下最短的周期。"""
    T, corner, temp = (rows[0][k] for k in ("T", "corner", "temp"))
    rows, names, out = sorted(rows, key=lambda r: -r["slot_ns"]), list(ERRS), []
    ok = lambda x, lim, strict: not any(v for m, v in x["wrong_counts"].items() if int(m[:-1]) >= lim) and max([x["worst_left_error_pct"]] + list(x["near_threshold_error_pct"].values()) * strict) <= lim
    for lim in (2, 5):
        for name, es, strict in (("理想", [], False), ("理想", [], True), ("窗 ±50 ps", names[:2], True), ("V_B ±5 mV", names[2:4], True), ("两样都有", names[4:], True)):
            best = None
            for r in rows:                                                # 从长到短,第一个不过的之前那一档
                if r["vb_V"] is None or (es and not r["with_error"]) or not all(ok(x, lim, strict) for x in [r] + [r["with_error"][e] for e in es]):
                    break
                best = r["slot_ns"]
            out.append(dict(case=rows[0]["case"], corner=corner, temp=temp, limit_pct=lim, error=name, also_near_threshold=strict, slot_ns=best, all_slots_ns=best and best * T, shortest_tried=best == rows[-1]["slot_ns"], longest_tried_ns=rows[0]["slot_ns"]))
    return out


def merge(out, new, part, seconds):
    """把一段的结果并进 json:闭环的几张表按 (T, 角, 温度, 周期) 换掉自己的行,其余的键整个换掉;最短周期由并好的行重新算。加锁,几段同时跑也不会互相盖掉。返回并好的。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        old = json.loads(f.read() or "{}")
        res = dict(old, **head())
        key, order = lambda r: (r["case"], r["corner"], r["temp"], r["slot_ns"]), [(c, *k, s) for c in CASES for k in SLOTS for s in SLOTS[k]]
        for k, v in new.items():
            if k in ("neuron", "packet_at_slot", "short_gap_check"):
                mine = {key(r) for r in v}
                res[k] = sorted([r for r in old.get(k, []) if key(r) not in mine] + v, key=lambda r: order.index(key(r)))
            else:
                res[k] = {**old.get(k, {}), **v} if k == "finer_step_check" else v
        sel = [[r for r in res.get("neuron", []) if key(r)[:3] == (c, *k)] for c in CASES for k in SLOTS]
        res["shortest_slot"] = [x for rows in sel if rows and len(rows) == len(SLOTS[rows[0]["corner"], rows[0]["temp"]]) for x in shortest(rows)]
        res["seconds"] = {**old.get("seconds", {}), part: seconds}
        f.seek(0), f.truncate()
        f.write(json.dumps(res, ensure_ascii=False, indent=1))
    return res


SHOW = {"decision_summary": ("corner", "temp", "cm_V", "tau_ps", "tau_wave_ps", "out_0.05mV_ps", "out_1mV_ps", "out_100mV_ps", "wrong_side_max_V"), "reset_needed": None, "kickback": None, "kickback_offset": None, "comparator_variants": None,
        "subtract": ("kind", "sign", "w_um", "corner", "temp", "step_long_mV", "step_2ns_mV", "switch_off_kick_mV", "t99_ns", "t99.9_ns", "left_pct"), "step_vs_membrane": ("kind", "sign", "theta_V", "step_mV", "extra_pct_of_theta_per_theta", "T", "need_theta", "left_theta"),
        "scaling_window_20ns": ("kind", "c_mem_pF", "theta_V", "w_um", "t90_ns", "t99_ns", "step_mV"), "slot_from_parts": None, "packet_mismatch": None,
        "neuron": ("case", "corner", "temp", "slot_ns", "wrong_counts", "worst_left_error_pct", "near_threshold_error_pct", "gate_off_ps", "after_subtract_shift_pct", "window_allowed_ps", "vb_allowed_mV", "vb_V", "ref_shift_mV", "energy_spike_fJ", "energy_quiet_fJ", "clock_buffers_fJ"),
        "packet_at_slot": None, "short_gap_check": None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--part", choices=["all"] + PARTS, default="all")
    args = ap.parse_args()
    tidy = lambda v: float(round(v, 3)) if isinstance(v, float) else [tidy(x) for x in v] if isinstance(v, (list, tuple)) else {k: tidy(x) for k, x in v.items()} if isinstance(v, dict) else v
    with ProcessPoolExecutor(args.jobs) as ex:                           # 用进程:解析波形很占 Python,线程会互相等
        go = lambda f, items: [x.result() for x in [ex.submit(f, **i) for i in items]]
        for part in PARTS if args.part == "all" else [args.part]:
            start = time.time()
            if part in ("blocks", "mismatch"):
                new = dict(blocks=blocks, mismatch=mismatch)[part](ex, go)
            else:
                case, rest, group = part.split("_")
                new = loop(ex, go, case, *next(k for k in SLOTS if f"{k[0]}{k[1]}" == rest), group)
            all_ = merge(CWD / args.out, new, part, round(time.time() - start, 1))
            print("==", part, round(time.time() - start, 1), "s")
            for name, v in new.items():
                if name in SHOW:
                    print(name)
                    for r in v:
                        print("  ", {k: tidy(r[k]) for k in SHOW[name] or r if k in r})
                elif name == "finer_step_check":
                    print(name, tidy(v))
        print("shortest_slot")
        for r in all_["shortest_slot"]:
            print("  ", r)


if __name__ == "__main__":
    main()
