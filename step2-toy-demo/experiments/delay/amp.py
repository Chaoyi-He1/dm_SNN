"""位线末端的示范放大器,晶体管级(设计 2026-12-29-delay-design.md 的 A2):把一条位线钳在 0 V 附近,双向吸收 / 送出电流,并把电流的 1/10 复制到膜电容。

    source /data/chaoyihe/dm_snn/eda/activate
    .venv/bin/python experiments/delay/amp.py --out results/delay/amp.json [--jobs 24] [--check]
不加 --check 约 1 分钟;加上以后阵列和跳变用 3 倍细的时间步再跑一遍,约 1.5 分钟(存下来的 json 是加了的)。

只是"有一个能工作的例子":GF180 的 3.3 V 管子(nmos_3p3 / pmos_3p3,L = 0.28 µm 为主),没有优化,没有版图、走线寄生和噪声。电源取 ±1.65 V(一共 3.3 V),读电平 0 V 在正中间。
电路 = 折叠共源共栅运放 + Monticelli 浮动 AB 类偏置 + 推挽输出级(P、N 各 10 指,带共源共栅管),输出接回反相输入端(位线 x),同相输入端接 0 V;
同样的栅压再接 1 指的推挽输出级,就是缩小 10 倍的电流副本(第二代电流传输器的常见做法)。每个输出管的栅和位线之间有补偿电容 c_m/2 串电阻 2·r_z。
理想的部分:偏置发生器里的 6 个电流源(进二极管接法的真实管子)和 2 个输出共源共栅的栅压 ±0.15 V;偏置发生器由一个小块的全部位线共用,耗电单列。膜电容的清零开关、行驱动(array_tran 里的 200 Ω、0.2 ns 边沿)也是理想的。
副本的方向和位线电流相反(位线流进来多少,就从膜电容抽走多少的 1/10);正负两条位线各有一个膜电容,差在比较器里取。
两种尺寸:slow 偏置小,fast 偏置大;输出管一样大(都要能过 1 mA)。

量的东西(json 的键):
  static   直流扫位线电流:钳位电阻 dV/dI(零电流处用 ±0.1 µA 的差,别处 ±5 µA)、复制误差(膜电压 0、±0.3 V)、误差 < 1% / 5% 的电流范围 [最小, 最大]、耗电。复制误差 = (10 × 副本 − 位线电流) / 位线电流。
           范围只减一个固定的失调(膜电压 0、电流 0 时的副本):膜电压在读的时候会动,校准跟不上,所以电流太小时也会超过 1%。最小 = 0.005 mA 就是扫描的第一点。
  loop     在输出级的漏极断开环路,电流、电压各注入一次(Middlebrook 双注入,T = (Ti·Tv − 1) / (Ti + Tv + 2)),给相位裕度;5 个工艺角 × 3 个温度。只注入电流的结果(phase_margin_current_only)偏乐观,一起存着。
  step     行电压跳变,量副本电流:落后时间 lag = 少到的电荷 / 稳定后的电流变化(从边沿中点算),单指数拟合的 τ,稳定到 1% 的时间,过冲。负载是集中的:总电导 G 串在行电压和位线之间,位线上接总电容。
           small0 从 0 跳 1 µA;smallb 在半满的电流上跳 1 µA;rise / rise_neg 行电压从 0 跳到 ±0.2 V(G = 2.5 mS 时就是 ±0.5 mA);rise50、25、10 跳到 0.2 V 的 50%、25%、10%;fall / fall_neg 从 ±0.2 V 回到 0(读窗结束、比较之前就是这一下,尾巴比 rise 长)。
           v_bit_peak_mV 是跳变时位线偏离 0 V 的最大值:"停在 0 V 附近"只在稳定以后成立。step_corners 是其余 14 个角,负载取全是最低电导 / 0.5 mS / 2.5 mS。
  mismatch PDK 的失配模型抽样(每一指单独抽):位线的失调电压和复制的误差。设计里没有要求,放在这里说明上面的静态误差只是"没有失配"时的数。
  array    8 个这样的放大器接在 array_tran.py 的真实阵列上(64 行 × 8 条位线,真实的码和读窗序列),比较时刻的电荷和两种参照比,都取正负两条位线之差:
             ref   = 直流解(理想的 0 Ω 钳位)× 读窗;                 err_dc   = 到了的电荷 − ref
             model = 直流解 × (1 − snn_spec.delay.tail(τ));              err_tail = 到了的电荷 − model
           τ 有五种取法:tau1 只用一个数(2.5 mS、0.5 mA 跳变的 lag);tau0 也是一个数(2.5 mS、从 0 跳 1 µA 的 lag,最慢的,设计的改正里说 τ 取这个);tauGI 每条位线按自己的总电导和平均电流在 lag 表里插值;
           tau_fit 按停 0 时的结果反过来拟合的一个数(看"等效的 τ"有多大);tau_here 按这一行自己的停顿拟合(停 1 个读窗时比 tau_fit 大多少,就是一个 τ 描述不了的部分)。
           err_dc 拆成三份:static = 放大器的直流解 × 读窗 − ref(失调、有限增益;停 1 个读窗时把这一个读窗里的失调也算进去);timing = 膜电压不动时到了的电荷 − 放大器的直流解 × 读窗(只有时间的影响);mem_swing = 膜电压动 0.3 V 带来的(副本的输出电阻有限)。
           都按输出取均方根,以 ref 的均方根为 1;*_each 是每一对的相对误差;diff_over_timing = 公式和 SPICE 的差 / timing(设计里定的:≤ 10% 可用,10–30% 大体可用,> 30% 不可用;停 0 和停 1 个读窗分开看,摘要的 formula 里都有)。
           energy_pJ = 这几条位线的放大器从 ±1.65 V 电源取的能量 / 位线数 / 读窗数(不含共用的偏置发生器和行驱动);AB 类的信号电流也从电源来,所以比静态的大。这里的位线是电流最大的几条,不是平均。
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CWD, STEP2 = Path.cwd(), Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.delay.array_tran import EDGE, ROWS, RUNS, V_READ, array, cells, dc_currents      # noqa: E402  (导入时会切到 step2-toy-demo 目录)
from experiments.spice.crossbar import r_on_sel                      # noqa: E402
from experiments.spice.gf180 import HEADER, LINKS                    # noqa: E402
from experiments.spice.runner import parse_wrdata, run_ngspice       # noqa: E402
from snn_spec.delay import tail                                      # noqa: E402

VDD, COPY, UNIT = 1.65, 10, 2e-6                                      # 电源 ±VDD;主输出级 / 副本的指数比;偏置电流镜一份的电流
SIZES = {"slow": dict(i_tail=4e-6, i_br=2e-6, i_out=6e-6, w_in=1.0, m_in=2, c_m=0.2e-12, r_z=3000.0),
         "fast": dict(i_tail=60e-6, i_br=40e-6, i_out=160e-6, w_in=2.5, m_in=4, c_m=0.8e-12, r_z=300.0)}
NOUT, POUT = (1.6, 0.28), (4.8, 0.28)                                 # 输出管一指的 W、L(µm)
CORNERS, TEMPS = ("typical", "ss", "ff", "fs", "sf"), (-40, 27, 125)
LAY = json.loads((STEP2 / "results/layout/summary.json").read_text(encoding="utf-8"))["cells"]["2f_min"]["rc"]["nominal"]
RC = ((LAY["r_ohm"]["row"], LAY["r_ohm"]["bit"]), (LAY["c_fF"]["row"] * 1e-15, LAY["c_fF"]["bit"] * 1e-15))      # 和 array_tran.py 一样
WIRE = RC[1][1] + 2.2e-15                                             # 位线每个单元的电容:版图提取的线电容 + 选通管的结电容(后者和 array_tran.py 用同一个数)
LOADS = (0.064e-3, 0.5e-3, 1e-3, 2.5e-3, 6.4e-3)                      # 位线的总电导:全是最低电导 / 任务给的范围 / 全是最高电导
CMEM = (1e-15, 10e-15)
VMEM = 0.3                                                            # 膜电压的摆幅
CASES = (("TC4W_abs4r5x4", "blocks.0.W1"), ("TC4W_abs4r5x4", "head"), ("BR8_8k_abs2", "blocks.1.Wk"))
OPT = ".options method=gear reltol=1e-5 abstol=1e-13 vntol=1e-8 chgtol=1e-18"
OUT = ["set wr_singlescale", "set wr_vecnames", "set numdgt=12"]


def header(corner="typical", temp=27, seed=None):
    h = HEADER.replace("typical", corner) + f".temp {temp}\n"
    return h if seed is None else h.replace("sw_stat_mismatch=0", "sw_stat_mismatch=1") + f".option seed={seed}\n"


def fet(name, d, g, s, b, kind, w, l, m=1, split=False):
    """m 指并联的管子,源漏区按不共用算(长 0.44 µm)。split:每一指单独写成子电路(失配按指抽样);PDK 的子电路不认 X 行上的 m,所以平时直接用模型加 m。"""
    m, geo = max(1, round(m)), f"as={w * 0.44:.4g}p ad={w * 0.44:.4g}p ps={2 * w + 0.88:.4g}u pd={2 * w + 0.88:.4g}u"
    if split:
        return "\n".join(f"X{name}_{k} {d} {g} {s} {b} {kind}mos_3p3 w={w:.4g}u l={l:.4g}u {geo}" for k in range(m))
    return f"Mf{name} {d} {g} {s} {b} {kind}mos_3p3 W={w:.4g}u L={l:.4g}u m={m} {geo}"


def bias(p, split=False):
    """电源和共用的偏置发生器(单独的电源支路 vddb / vssb,好把耗电分开)。"""
    i = p["i_out"] / COPY
    F = lambda *a, **k: fet(*a, split=split, **k)
    return [f"Vdd vdd 0 {VDD}\nVss vss 0 {-VDD}\nVddb vddb 0 {VDD}\nVssb vssb 0 {-VDD}\nVon von 0 0.15\nVop vop 0 -0.15",
            f"Ibn vddb vbn {UNIT}", F("bn", "vbn", "vbn", "vssb", "vssb", "n", 0.5, 0.5), f"Ibp vbp vssb {UNIT}", F("bp", "vbp", "vbp", "vddb", "vddb", "p", 2, 0.5),
            f"Icn vddb vcn {UNIT}", F("cn", "vcn", "vcn", "vssb", "vssb", "n", 0.5, 1.5), f"Icp vcp vssb {UNIT}", F("cp", "vcp", "vcp", "vddb", "vddb", "p", 2, 1.5),
            f"Ian vddb van {i:.4g}", F("an1", "nn", "nn", "vssb", "vssb", "n", *NOUT), F("an2", "van", "van", "nn", "vssb", "n", 0.5, 0.28, m=i / 1e-6),
            f"Iap vap vssb {i:.4g}", F("ap1", "np", "np", "vddb", "vddb", "p", *POUT), F("ap2", "vap", "vap", "np", "vddb", "p", 2, 0.28, m=i / 1e-6)]


def front(t, x, out, p, split=False):
    """一条位线的放大器:x 位线,out 副本的输出,t 名字后缀。输出级和 x 之间串一个 0 V 源 Vo{t},量输出级的电流。"""
    n, br, tail_ = (lambda a: f"{a}_{t}"), p["i_br"] / UNIT, p["i_tail"] / UNIT
    F = lambda a, *r, **k: fet(n(a), *r, split=split, **k)
    L = [F("t", n("t"), "vbn", "vss", "vss", "n", 0.5, 0.5, m=tail_), F("i1", n("a1"), x, n("t"), "vss", "n", p["w_in"], 0.28, m=p["m_in"]), F("i2", n("a2"), "0", n("t"), "vss", "n", p["w_in"], 0.28, m=p["m_in"])]
    for k, top, bot in (("1", n("c1"), n("c1")), ("2", n("gp"), n("gn"))):                       # 折叠支路:左边是电流镜的输入,右边两端就是输出管的栅
        L += [F("s" + k, n("a" + k), "vbp", "vdd", "vdd", "p", 2, 0.5, m=tail_ / 2 + br), F("c" + k, top, "vcp", n("a" + k), "vdd", "p", 2, 0.28, m=br),
              F("d" + k, bot, "vcn", n("e" + k), "vss", "n", 0.5, 0.28, m=br), F("m" + k, n("e" + k), n("c1"), "vss", "vss", "n", 0.5, 0.5, m=br)]
    L += [F("fn", n("gp"), "van", n("gn"), "vss", "n", 0.5, 0.28, m=p["i_br"] / 2e-6), F("fp", n("gn"), "vap", n("gp"), "vdd", "p", 2, 0.28, m=p["i_br"] / 2e-6)]
    for k, o, m in (("o", n("o"), COPY), ("y", out, 1)):
        L += [F(k + "p", n(k + "p"), n("gp"), "vdd", "vdd", "p", *POUT, m=m), F(k + "pc", o, "vop", n(k + "p"), "vdd", "p", *POUT, m=m),
              F(k + "n", n(k + "n"), n("gn"), "vss", "vss", "n", *NOUT, m=m), F(k + "nc", o, "von", n(k + "n"), "vss", "n", *NOUT, m=m)]
    return L + [f"Vo{t} {x} {n('o')} 0"] + [f"Cz{k}{t} {x} {n('z' + k)} {p['c_m'] / 2:.4g}\nRz{k}{t} {n('z' + k)} {n('g' + k)} {2 * p['r_z']:.6g}" for k in "pn"]


def run(head, lines, ctrl, files):
    """跑一次 ngspice,返回各个输出文件的列。中途停掉的仿真(步长太小、不收敛)也会写出半截波形,必须当错误,否则后面的插值会悄悄拿到最后一个点。"""
    net = head + "\n".join(["* amp"] + lines + [".control"] + OUT + ctrl + [".endc", ".end"]) + "\n"
    log, got = run_ngspice(net, files=files, links=LINKS, timeout=3600)
    if any(f not in got for f in files) or "aborted" in log or "Timestep too small" in log:
        raise RuntimeError(log[-2500:])
    return [{k: np.array(v) for k, v in parse_wrdata(got[f]).items()} for f in files]


def static(p, corner="typical", temp=27, v_mem=0.0, i_max=2.5e-3, step=5e-6):
    """直流扫流进位线的电流。"""
    w, z = run(header(corner, temp), [".options reltol=1e-6 abstol=1e-13 vntol=1e-9"] + bias(p) + front("a", "x", "y", p) + [f"Vy y 0 {v_mem}", "Iin 0 x 0"],
               [f"dc Iin {-i_max} {i_max} {step}", "wrdata w.txt v(x) i(vy) i(vdd) i(vss) i(vddb)", "dc Iin -0.1u 0.1u 0.1u", "wrdata z.txt v(x)"], ("w.txt", "z.txt"))
    i = np.array(list(w.values())[0])
    return dict(i=i, vx=w["v(x)"], r=np.gradient(w["v(x)"], i), r0=float(z["v(x)"][2] - z["v(x)"][0]) / 0.2e-6, err=COPY * w["i(vy)"] * np.sign(w["i(vy)"][-1]) - i, idd=-w["i(vdd)"], iss=w["i(vss)"], ibias=-w["i(vddb)"])


def static_row(p, corner="typical", temp=27):
    s = {v: static(p, corner, temp, v) for v in (0.0, VMEM, -VMEM)}
    a, at = s[0.0], lambda w, k, I: float(np.interp(I * 1e-3, w["i"], w[k]))
    pts = (-1, -0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5, 1)

    def span(ws, tol):                                                 # 误差不超过 tol 的一段电流(mA),两个方向取窄的;几条膜电压的曲线都减同一个失调
        ends = []
        for sg in (1, -1):
            k = np.argsort(a["i"] * sg)
            k = k[a["i"][k] * sg > 1e-9]
            I, g = np.abs(a["i"][k]), np.max([np.abs(w["err"][k] - at(a, "err", 0)) for w in ws], 0) - tol * np.abs(a["i"][k])
            x = [I[j] + (I[j + 1] - I[j]) * g[j] / (g[j] - g[j + 1]) for j in np.where((g[:-1] > 0) != (g[1:] > 0))[0]]
            x = ([] if g[0] > 0 else [I[0]]) + x + ([] if g[-1] > 0 else [I[-1]])
            ends.append(max(zip(x[::2], x[1::2]), key=lambda e: e[1] - e[0]))      # 不止一段时取最宽的
        return [float(max(e[0] for e in ends) * 1e3), float(min(e[1] for e in ends) * 1e3)]

    return dict(corner=corner, temp=temp, clamp_ohm={str(I): at(a, "r", I) if I else a["r0"] for I in pts}, v_offset_mV=at(a, "vx", 0) * 1e3, v_bit_mV={str(I): at(a, "vx", I) * 1e3 for I in pts},
                copy_err_pct={f"{v:+.1f}V": {str(I): at(w, "err", I) / (I * 1e-3) * 100 for I in pts if I} for v, w in s.items()}, copy_offset_uA={f"{v:+.1f}V": at(w, "err", 0) * 1e6 for v, w in s.items()},
                i_1pct_mA=dict(mem_0V=span([a], 0.01), mem_swing=span(s.values(), 0.01)), i_5pct_mA=dict(mem_0V=span([a], 0.05), mem_swing=span(s.values(), 0.05)), sweep_mA=float(a["i"].max() * 1e3),
                supply_uA={str(I): dict(vdd=at(a, "idd", I) * 1e6, vss=at(a, "iss", I) * 1e6) for I in pts}, power_uW={str(I): VDD * (at(a, "idd", I) + at(a, "iss", I)) * 1e6 for I in pts}, shared_bias_uA=at(a, "ibias", 0) * 1e6)


def loop(p, corner="typical", temp=27, loads=LOADS):
    """[(G, 单元电容, 位线电流)] 的相位裕度,双注入:w{k} 注入电流,v{k} 注入电压(Vo 就是探针,它的电流 = 输出级接走的电流)。"""
    pts = [(G, c, f * G * V_READ) for G in loads for c in CMEM for f in (0, 1, -1)]
    ctrl = []
    for k, (G, c, I) in enumerate(pts):
        ctrl += [f"alter rg = {1 / G:.8g}", f"alter cx = {ROWS * (WIRE + c):.6g}", f"alter @iin[dc] = {I:.8g}", "alter @iin[acmag] = 1", "alter @voa[acmag] = 0", "ac dec 60 10k 30g", "let hr = real(i(voa))", "let hi = imag(i(voa))", f"wrdata w{k}.txt hr hi",
                 "alter @iin[acmag] = 0", "alter @voa[acmag] = 1", "ac dec 60 10k 30g", "let u = -v(o_a) / v(x)", "let hr = real(u)", "let hi = imag(u)", f"wrdata v{k}.txt hr hi"]
    ws = run(header(corner, temp), [".options reltol=1e-5 abstol=1e-13 vntol=1e-9"] + bias(p) + front("a", "x", "y", p) + ["Vy y 0 0", "Rg x 0 1k", "Cx x 0 1p", "Iin 0 x dc 0 ac 1"], ctrl, tuple(f"{a}{k}.txt" for k in range(len(pts)) for a in "wv"))
    rows = []

    def margin(T):
        """(相位裕度, 最后一个 |T| = 1 的频率的下标)。|T| = 1 的地方不止一处时取最小的;相位裕度 = 那里的 T 和 −1 差多少度(G 很小时补偿电容让开环有一个右半面极点,相位从 +180° 那边绕过来,所以按夹角算)。"""
        db = 20 * np.log10(np.abs(T))
        x = np.where((db[:-1] > 0) != (db[1:] > 0))[0]
        return float(min(180 - abs(np.degrees(np.angle(T[i] + db[i] / (db[i] - db[i + 1]) * (T[i + 1] - T[i])))) for i in x)), x[-1]

    for (G, c, I), w, v in zip(pts, ws[::2], ws[1::2]):
        f, h, Tv = w["frequency"], w["hr"] + 1j * w["hi"], v["hr"] + 1j * v["hi"]
        Ti = h / (1 - h)
        T = (Ti * Tv - 1) / (Ti + Tv + 2)
        pm, last = margin(T)
        rows.append(dict(G_mS=round(G * 1e3, 6), c_mem_fF=c * 1e15, i_mA=I * 1e3, dc_gain_dB=float(20 * np.log10(np.abs(T[0]))), f_unity_MHz=float(f[last] / 1e6), phase_margin=pm, phase_margin_current_only=margin(Ti)[0], peak_dB=float(20 * np.log10(np.abs(h).max())), f_3dB_MHz=float(f[np.abs(h) > 0.5 ** 0.5][-1] / 1e6)))
    return rows


FRAC = {"rise": 1.0, "rise50": 0.5, "rise25": 0.25, "rise10": 0.1}
KINDS = {"small0": lambda G: (0.0, 1e-6), "smallb": lambda G: (G * V_READ / 2, 1e-6), "rise_neg": lambda G: (0.0, -G * V_READ), "fall": lambda G: (G * V_READ, -G * V_READ), "fall_neg": lambda G: (-G * V_READ, G * V_READ),
         **{k: (lambda G, a=a: (0.0, a * G * V_READ)) for k, a in FRAC.items()}}


def step(p, G, c_mem, kind, corner="typical", temp=27, fine=1):
    """行电压跳变(0.2 ns 边沿)后的副本电流。"""
    i0, di = KINDS[kind](G)
    slow = p["i_tail"] < 20e-6
    t0, stop, h = 2e-9, (1.5e-6 if slow else 150e-9), (0.5e-9 if slow else 0.03e-9) / fine
    w, = run(header(corner, temp), [OPT] + bias(p) + front("a", "x", "y", p) + ["Vy y 0 0", f"Rg r x {1 / G:.8g}", f"Cx x 0 {ROWS * (WIRE + c_mem):.6g}", f"Vr r 0 PWL(0 {i0 / G:.9g} {t0} {i0 / G:.9g} {t0 + EDGE:.6g} {(i0 + di) / G:.9g})"],
             [f"tran {h:.4g} {stop + t0:.6g} 0 {h:.4g}", "wrdata w.txt i(vy) v(x)"], ("w.txt",))
    t, i = w["time"] - t0 - EDGE / 2, w["i(vy)"]
    y = (i - i[0]) / (i[-1] - i[0])
    late = float(((1 - y)[1:] + (1 - y)[:-1]) @ np.diff(t) / 2) - float(-t[0])      # 边沿中点之前 y = 0,不算
    g = np.gradient(t)
    fit = lambda x: float((((1 - np.exp(-np.maximum(t, 0) / x)) - y) ** 2 * g).sum())
    grid = np.geomspace(1e-11, stop, 400)
    k = int(np.argmin([fit(x) for x in grid]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    tau = min(np.linspace(lo, hi, 200), key=fit)
    bad = np.where(np.abs(y - 1) > 0.01)[0][-1]
    return dict(G_mS=round(G * 1e3, 6), c_mem_fF=c_mem * 1e15, kind=kind, corner=corner, temp=temp, i_from_mA=i0 * 1e3, i_step_mA=di * 1e3, copy_step_mA=float(abs(i[-1] - i[0])) * COPY * 1e3, lag_ns=late * 1e9, tau_ns=float(tau) * 1e9, t_1pct_ns=float(np.interp(0.01, [abs(y[bad + 1] - 1), abs(y[bad] - 1)], [t[bad + 1], t[bad]])) * 1e9,
                overshoot_pct=float(max(y.max() - 1, 0) * 100), v_bit_peak_mV=float(np.abs(w["v(x)"]).max() * 1e3), tail_left_pct=float(abs(y[t < stop * 0.8][-1] - 1) * 100))


def mismatch(p, seed):
    """一次抽样:失调电压(mV)、位线电流 0 时的副本(折回位线,µA)、±0.1 和 ±0.5 mA 时的复制误差(%)。"""
    pts = (0.0, 0.1e-3, -0.1e-3, 0.5e-3, -0.5e-3)
    ctrl = [c for k, I in enumerate(pts) for c in (f"alter iin = {I}", "op", f"wrdata w{k}.txt v(x) i(vy)")]
    ws = run(header(seed=seed), [".options reltol=1e-6 abstol=1e-13 vntol=1e-9"] + bias(p, True) + front("a", "x", "y", p, True) + ["Vy y 0 0", "Iin 0 x 0"], ctrl, tuple(f"w{k}.txt" for k in range(len(pts))))
    v, y = [float(w["v(x)"][0]) for w in ws], [-COPY * float(w["i(vy)"][0]) for w in ws]
    y = [a * np.sign(y[1] - y[2]) for a in y]                          # 副本的方向和位线相反
    return [v[0] * 1e3, y[0] * 1e6] + [(a - y[0] - I) / I * 100 for a, I in zip(y[1:], pts[1:])]


def array_dc(G, wins, rc, p):
    """放大器接在阵列上、每个读窗一次的直流解:副本 × 10 [读窗, 位线],符号和位线电流一致。"""
    M, N = G.shape
    L = [".options reltol=1e-6 abstol=1e-13 vntol=1e-9"] + array(G, rc, 0) + [f"Vd{i} d{i} 0 0" for i in range(M)] + bias(p) + [s for j in range(N) for s in front(j, f"x{j}", f"y{j}", p) + [f"Vy{j} y{j} 0 0"]]
    ctrl = [c for k, w in enumerate(wins) for c in [f"alter vd{i} = {V_READ * w[i]:.6g}" for i in range(M)] + ["op", f"wrdata w{k}.txt " + " ".join(f"i(vy{j})" for j in range(N))]]
    ws = run(header(), L, ctrl, tuple(f"w{k}.txt" for k in range(len(wins))))
    return np.array([[COPY * float(w[f"i(vy{j})"][0]) for j in range(N)] for w in ws])


def array_run(G, cnt, sgn, top, tw, rc, c_mem, p, c_neuron, stops=(0.0, 1.0), fine=20):
    """放大器接在阵列上的瞬态,从稳定的静态开始。返回比较时刻膜电容上的电荷 × 10 [停多久, 位线](C)、膜电压和位线电压的最大值、每条位线每个读窗从电源取的能量(J)。
    清零开关要接近 0 Ω、到行的边沿开始才放开:失调电流在开关上的压降 × 膜电容会被当成信号(膜电容放大 100 倍时最明显)。"""
    M, N = G.shape
    t0, L = 5e-9, [OPT, ".model SWR sw vt=0.5 vh=0.1 ron=1m roff=1e12", f"Vrst rst 0 PWL(0 1 {5e-9 + EDGE - 0.1e-9:.4g} 1 {5e-9 + EDGE:.4g} 0)"] + array(G, rc, c_mem) + bias(p)
    for i in range(M):                                                 # 边沿和 array_tran.transient 一样:中点在读窗的边界上
        L.append(f"Vd{i} d{i} 0 " + (f"PULSE(0 {V_READ * sgn[i]:.6g} {t0 + EDGE:.6g} {EDGE:.4g} {EDGE:.4g} {cnt[i] * tw - EDGE:.6g} 1)" if cnt[i] else "0"))
    for j in range(N):
        L += front(j, f"x{j}", f"y{j}", p) + [f"Cy{j} y{j} 0 {c_neuron:.6g}\nSy{j} y{j} 0 rst 0 SWR"]
    t1 = t0 + 1.5 * EDGE
    end = t1 + (top + max(stops)) * tw
    w, = run(header(), L, [f"tran {tw / 40:.4g} {end + tw / 20:.8g} 0 {tw / fine:.6g}", "wrdata w.txt " + " ".join(f"v(y{j}) v(x{j})" for j in range(N)) + " i(vdd) i(vss)"], ("w.txt",))
    P, t = VDD * (w["i(vss)"] - w["i(vdd)"]), w["time"]
    E = np.append(0.0, np.cumsum((P[1:] + P[:-1]) / 2 * np.diff(t)))
    V = np.stack([w[f"v(y{j})"] for j in range(N)], 1)
    q = np.array([[np.interp(t1 + (top + s) * tw, w["time"], V[:, j]) for j in range(N)] for s in stops]) * c_neuron * COPY
    return q, float(np.abs(V).max()), float(max(np.abs(w[f"v(x{j})"]).max() for j in range(N))), float(np.interp(t1 + top * tw, t, E) - np.interp(t1, t, E)) / (N * top)


def lag_at(table, G, I):
    """跳变量出来的 lag(s)按 (总电导, 电流) 插值。table:{G: (电流, lag)}。全是最低电导的位线 lag 是负的(过冲比落后多),公式里没有这种情况,按 0 算。"""
    gs = sorted(table)
    return max(float(np.interp(np.log(G), np.log(gs), [np.interp(np.log(max(I, 1e-9)), np.log(table[g][0]), table[g][1]) for g in gs])), 0.0)


def array_case(name, data, tw, c_mem, lag, lag0, table, fine=20):
    """一格:(尺寸, 阵列, 读窗)。跑两次瞬态:真实大小的膜电容(膜电压动 0.3 V 左右),和 100 倍大的(膜电压基本不动,只剩时间的影响)。"""
    p, (G, cnt, sgn, top) = SIZES[name], data
    wins = np.stack([(cnt > k) * sgn for k in range(top)])
    ideal, real = dc_currents(G, wins, RC, 1e-3), array_dc(G, np.vstack([wins, 0 * wins[:1]]), RC, p)      # 最后多一行:没有输入时(停的那段时间)失调还在流
    c_neuron = float(np.abs(ideal.sum(0)).max() * tw / COPY / VMEM)
    q, v_mem, v_bit, energy = array_run(G, cnt, sgn, top, tw, RC, c_mem, p, c_neuron, fine=fine)
    q0 = array_run(G, cnt, sgn, top, tw, RC, c_mem, p, 100 * c_neuron, fine=fine)[0]
    s = [-1.0 if (a * ideal.sum(0)).sum() < 0 else 1.0 for a in (real[:-1].sum(0), q[0])]      # 副本的方向
    pair, rms = (lambda a: a[..., ::2] - a[..., 1::2]), (lambda a: float(np.sqrt((a ** 2).mean())))
    ref, dc = pair(ideal.sum(0)) * tw, [pair(s[0] * (real[:-1].sum(0) + st * real[-1])) * tw for st in (0.0, 1.0)]
    late = lambda tau, st: pair((ideal * np.stack([np.diff(tail(top, float(x) / tw, st).numpy()) for x in tau], 1)).sum(0)) * tw
    N, got0 = G.shape[1], pair(s[1] * q0)
    grid = np.geomspace(1e-3, 30, 2000) * tw
    same = lambda x, st: pair(np.diff(tail(top, float(x) / tw, st).numpy()) @ ideal) * tw                # 8 条位线同一个 τ
    fits = [grid[int(np.argmin([rms(g - d + same(x, st)) for x in grid]))] for st, g, d in zip((0.0, 1.0), got0, dc)]
    taus = dict(tau1=[lag] * N, tau0=[lag0] * N, tauGI=[lag_at(table, g, i) for g, i in zip(G.sum(0), np.abs(ideal).mean(0))], tau_fit=[fits[0]] * N)
    rows = []
    for st, got, g0, d, here in zip((0.0, 1.0), pair(s[1] * q), got0, dc, fits):
        row = dict(size=name, t_read_ns=tw * 1e9, stop=st, top=top, c_mem_fF=c_mem * 1e15, c_neuron_pF=c_neuron * 1e12, v_mem_peak=v_mem, v_bit_peak_mV=v_bit * 1e3, i_peak_mA=float(np.abs(ideal).max() * 1e3), energy_pJ=energy * 1e12, G_mS=[float(x) for x in G.sum(0) * 1e3], i_mean_mA=[float(x) for x in np.abs(ideal).mean(0) * 1e3],
                   ref_rms_pC=rms(ref) * 1e12, err_dc=rms(got - ref) / rms(ref), err_dc_each=[float(x) for x in (got - ref) / ref], static=rms(d - ref) / rms(ref), timing=rms(g0 - d) / rms(ref), mem_swing=rms(got - g0) / rms(ref))
        for k, tau in {**taus, "tau_here": [here] * N}.items():
            m = late(tau, st)
            row[k] = dict(tau_ns=[float(x) for x in np.array(tau) * 1e9], predicted_late=rms(m) / rms(ref), err_tail=rms(got - (ref - m)) / rms(ref), err_tail_each=[float(x) for x in (got - (ref - m)) / ref], timing_minus_tail=rms(g0 - d + m) / rms(ref), diff_over_timing=rms(g0 - d + m) / rms(g0 - d))
        rows.append(row)
    return rows


def short(x):
    """json 里的数留 6 位有效数字。"""
    if isinstance(x, dict):
        return {k: short(v) for k, v in x.items()}
    return [short(v) for v in x] if isinstance(x, (list, tuple)) else float(f"{x:.6g}") if isinstance(x, float) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--samples", type=int, default=100, help="失配抽样次数")
    ap.add_argument("--check", action="store_true", help="另外用 3 倍细的时间步重跑阵列和一部分跳变,把差别写进 check")
    args = ap.parse_args()
    data = {(l, m): v for l in dict(CASES) for m, v in cells(RUNS[l]).items() if (l, m) in CASES}
    r_on_sel()
    pvt = [(c, T) for c in CORNERS for T in TEMPS]
    t_start, out = time.time(), dict(supply_V=[-VDD, VDD], copy_ratio=1 / COPY, sizes=SIZES, c_bit_fF={str(int(c * 1e15)): ROWS * (WIRE + c) * 1e15 for c in CMEM}, v_mem=VMEM)
    with ThreadPoolExecutor(args.jobs) as ex:
        go = lambda f, *a, **k: ex.submit(f, *a, **k)
        S = {n: [go(static_row, p, c, T) for c, T in pvt] for n, p in SIZES.items()}
        A = {n: [(c, T, go(loop, p, c, T)) for c, T in pvt] for n, p in SIZES.items()}
        J = {n: [go(step, p, G, c, k) for G in LOADS for c in CMEM for k in KINDS] for n, p in SIZES.items()}
        C = {n: [go(step, p, G, c, k, co, T) for co, T in pvt if (co, T) != ("typical", 27) for G, c in ((0.064e-3, 10e-15), (0.5e-3, 10e-15), (2.5e-3, 1e-15)) for k in ("small0", "rise", "rise_neg", "fall", "fall_neg")] for n, p in SIZES.items()}
        X = {n: [go(mismatch, p, 1000 + s) for s in range(args.samples)] for n, p in SIZES.items()}
        val = lambda d: {n: [f.result() for f in v] for n, v in d.items()}
        out["static"], out["step"], out["step_corners"] = val(S), val(J), val(C)
        out["loop"] = {n: [dict(corner=c, temp=T, rows=f.result()) for c, T, f in v] for n, v in A.items()}
        X = {n: np.array(v) for n, v in val(X).items()}
        out["mismatch"] = {n: dict(samples=len(v), **{k: dict(mean=float(v[:, i].mean()), sigma=float(v[:, i].std(ddof=1)), worst=float(np.abs(v[:, i]).max())) for i, k in enumerate(("v_offset_mV", "copy_offset_uA", "gain_err_pct_+0.1mA", "gain_err_pct_-0.1mA", "gain_err_pct_+0.5mA", "gain_err_pct_-0.5mA"))}) for n, v in X.items()}
        lag, lag0, table = {}, {}, {}
        for n, rows in out["step"].items():
            r = {(x["G_mS"], x["kind"]): x["lag_ns"] * 1e-9 for x in rows if round(x["c_mem_fF"]) == 1}
            lag[n], lag0[n] = r[2.5, "rise"], r[2.5, "small0"]
            table[n] = {G: ([FRAC[k] * G * V_READ for k in reversed(FRAC)], [r[round(G * 1e3, 6), k] for k in reversed(FRAC)]) for G in LOADS}
        keys = [(n, k, tw, 1e-15) for n in SIZES for k in CASES for tw in (100e-9, 10e-9)] + [("fast", CASES[0], 10e-9, 10e-15), ("slow", CASES[0], 100e-9, 10e-15)]
        B = [(k, go(array_case, k[0], data[k[1]], k[2], k[3], lag[k[0]], lag0[k[0]], table[k[0]])) for k in keys]
        out["array"] = [dict(line=k[1][0], matrix=k[1][1], **r) for k, f in B for r in f.result()]
        if args.check:
            B = [(k, go(array_case, k[0], data[k[1]], k[2], k[3], lag[k[0]], lag0[k[0]], table[k[0]], fine=60)) for k in keys]
            J = {n: [go(step, p, G, 1e-15, k, fine=3) for G in LOADS for k in KINDS] for n, p in SIZES.items()}
            fine = [r for _, f in B for r in f.result()]
            old = {(n, r["G_mS"], r["kind"]): r for n in SIZES for r in out["step"][n] if round(r["c_mem_fF"]) == 1}
            out["check"] = dict(what="时间步细 3 倍以后,结果变了多少(占自己的比例)的最大值", array={k: max(abs(a[k] - b[k]) / abs(b[k]) for a, b in zip(out["array"], fine)) for k in ("err_dc", "timing", "energy_pJ")},
                                step={k: max(abs(old[n, r["G_mS"], r["kind"]][k] - r[k]) / abs(r[k]) for n, v in val(J).items() for r in v) for k in ("lag_ns", "tau_ns", "t_1pct_ns")})
    # 摘要:正文里引用的数都从这里取
    out["summary"] = {}
    for n in SIZES:
        tt = next(r for r in out["static"][n] if (r["corner"], r["temp"]) == ("typical", 27))
        pick = lambda G, k, c=1: next(r for r in out["step"][n] if r["G_mS"] == G and r["kind"] == k and round(r["c_mem_fF"]) == c)
        pm = [(r["phase_margin"], v["corner"], v["temp"], r["G_mS"], r["c_mem_fF"], r["i_mA"]) for v in out["loop"][n] for r in v["rows"]]
        rng, tt_pm = [x for x in pm if 0.5 <= x[3] <= 2.5], [x for x in pm if x[1:3] == ("typical", 27)]
        every = out["step"][n] + out["step_corners"][n]
        big, KEEP = ("rise", "rise_neg", "fall", "fall_neg"), ("lag_ns", "tau_ns", "t_1pct_ns", "overshoot_pct", "v_bit_peak_mV")

        def worst(key, rows):                                          # 最大的一个和它在哪里
            r = max(rows, key=lambda r: r[key])
            return {key: r[key], **{k: r[k] for k in ("kind", "corner", "temp", "G_mS", "c_mem_fF")}}

        at25 = [r for r in every if r["G_mS"] == 2.5 and round(r["c_mem_fF"]) == 1]
        span = lambda k: dict(typical=tt[k]["mem_swing"], worst_pvt=[f(r[k]["mem_swing"][i] for r in out["static"][n]) for i, f in enumerate((max, min))])
        arr = [r for r in out["array"] if r["size"] == n]
        out["summary"][n] = dict(quiescent_uA=tt["supply_uA"]["0"]["vdd"], quiescent_uW=tt["power_uW"]["0"], quiescent_pJ_per_100ns=tt["power_uW"]["0"] * 0.1, shared_bias_uA=tt["shared_bias_uA"],
                                 array_energy_pJ_per_window=[{k: r[k] for k in ("matrix", "t_read_ns", "c_mem_fF", "energy_pJ")} for r in arr if not r["stop"]],
                                 clamp_ohm=tt["clamp_ohm"], clamp_ohm_0mA_worst_pvt=max(r["clamp_ohm"]["0"] for r in out["static"][n]), i_1pct_mA=span("i_1pct_mA"), i_5pct_mA=span("i_5pct_mA"),
                                 half_mA_step={k: {q: pick(2.5, k)[q] for q in KEEP} for k in big}, small_step={q: pick(2.5, "small0")[q] for q in KEEP}, small_step_on_quarter_mA={q: pick(2.5, "smallb")[q] for q in KEEP},
                                 worst_pvt_2p5mS=dict(small_step={q: worst(q, [r for r in at25 if r["kind"] == "small0"]) for q in ("lag_ns", "t_1pct_ns")}, half_mA_rise={q: worst(q, [r for r in at25 if r["kind"] in big[:2]]) for q in ("lag_ns", "t_1pct_ns", "v_bit_peak_mV")},
                                                      half_mA_fall={q: worst(q, [r for r in at25 if r["kind"] in big[2:]]) for q in ("lag_ns", "t_1pct_ns", "v_bit_peak_mV")}),
                                 phase_margin_typical=dict(in_range=min(x[0] for x in tt_pm if 0.5 <= x[3] <= 2.5), all_loads=min(x[0] for x in tt_pm)), phase_margin_worst_pvt=dict(in_range=min(rng), all_loads=min(pm),
                                                             current_only_minus_double=[f(r["phase_margin_current_only"] - r["phase_margin"] for v in out["loop"][n] for r in v["rows"]) for f in (min, max)]),
                                 overshoot_pct=dict(typical_in_range=worst("overshoot_pct", [r for r in out["step"][n] if 0.5 <= r["G_mS"] <= 2.5]), typical_all_loads=worst("overshoot_pct", out["step"][n]),
                                                    worst_pvt_in_range=worst("overshoot_pct", [r for r in every if 0.5 <= r["G_mS"] <= 2.5]), worst_pvt_all_loads=worst("overshoot_pct", every)),
                                 tail_left_pct_max=max(r["tail_left_pct"] for r in every),
                                 formula=[dict({k: r[k] for k in ("matrix", "t_read_ns", "stop", "c_mem_fF", "err_dc", "timing", "v_bit_peak_mV")}, **{k: dict(tau_ns=r[k]["tau_ns"][0] if k != "tauGI" else r[k]["tau_ns"], predicted=r[k]["predicted_late"], diff_over_timing=r[k]["diff_over_timing"],
                                               verdict="可用" if r[k]["diff_over_timing"] <= 0.1 else "大体可用" if r[k]["diff_over_timing"] <= 0.3 else "不可用") for k in ("tau1", "tau0", "tauGI", "tau_fit", "tau_here")}) for r in arr])
    out["seconds"] = round(time.time() - t_start, 1)
    out = short(out)
    path = CWD / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for n, s in out["summary"].items():
        print(n, json.dumps({k: v for k, v in s.items() if k != "formula"}, ensure_ascii=False))
    for r in out["array"]:
        print(r["size"], r["line"], r["matrix"], r["t_read_ns"], "ns 停", r["stop"], "| 对直流 × 读窗", round(r["err_dc"], 4), "= 静态", round(r["static"], 4), "+ 时间", round(r["timing"], 5), "+ 膜电压", round(r["mem_swing"], 4),
              "| 公式说晚到(tau1 / tau0 / tauGI)", *(f"{r[k]['predicted_late']:.2g}" for k in ("tau1", "tau0", "tauGI")), "| 差 / 时间部分", *(round(r[k]["diff_over_timing"], 3) for k in ("tau1", "tau0", "tauGI")), "| 拟合的 τ", round(r["tau_here"]["tau_ns"][0], 2), "ns | 能量", round(r["energy_pJ"], 2), "pJ")
    print("check", out.get("check"), out["seconds"], "s")


if __name__ == "__main__":
    main()
