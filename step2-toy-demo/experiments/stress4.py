"""硬件误差压力测试:每项误差逐级加大,找 4 bit 模型还能过判据的最大值(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md)。

在 step2-toy-demo 目录执行(任意 cwd 也可,脚本自行切换):
    .venv/bin/python experiments/stress4.py --run results/noise4/BR8_s1_abs2_8k --ref results/quant4/BR8_s1_int4
    .venv/bin/python experiments/stress4.py --run ... --ref ... --axes all,prog --chips 10 --chip-seed 100

每条轴是一项误差的一串大小,两种口径:
  <轴>      其余误差保持 N1_full 的值,只把这一项换成该大小(all 轴把 N1_full 的全部误差一起乘 k);
  <轴>_alone 其余误差全关(理想),只开这一项。
掉幅同时以两个理想为准:模型自己的理想电路,和 --ref 的理想电路(基准,与 noise4 相同:同一种子、4000 步、不注入误差的 4 bit 模型)。
判据仍是 token 准确率掉 ≤ 0.5、整句背对率掉 ≤ 2 个百分点(10 块芯片平均),以基准计。结果写 --out/<运行名>.json,每做完一个点就写一次。
wta 轴(2026-12-21):输出头不用 ADC,改成赢者通吃,每一列一个静态失调,大小以该模型理想电路上 ADC 的平均满量程为单位(结果里的 wta_ref);
adct 轴:ADC 的满量程改取每次读出最大的 logit(见 toy_demo/circuit_int4.py 的 Errors)。
 输出头读出(2026-12-21 17:25 PT 补充):read_a6 / read_a5 / read_t5 / read_t4 / read_w = 读噪声轴,读出换成 6、5 位 ADC(满量程取最大绝对值)、
 5、4 位 ADC(满量程取最大 logit)、赢者通吃(每一列静态失调 0.5%),read_a8 / read_a7 / read_t7 只给现在最好的模型;hgain = 输出头每一列增益不同;adcf = 固定参考的 ADC(量程存在结果的 adc_range),adcu = 上端换成每次最大的 logit、其余同 adcf;
 tree / treen = 比较器树的静态失调 / 动态噪声(单位同 wta)。
 2026-12-22 01:45 PT 补充:adcm = 固定参考的 ADC,量程两端各留 20% 余量(下端只在低于 0 时留);read_m7 / read_m6 / read_m5 = 读噪声轴,读出换成这种 ADC 的 7、6、5 位;
 treep = 比较器树把赢的电压传到下一级时的静态误差;treeq = 比较器失调和传电压的误差一样大、同时有。
2026-12-22 05:30 PT 补充:pcmn / hermn = 整套公开模型去掉 1/f 噪声;pcmfs = pcmf 再把读噪声和阈值失配按补偿的倍数放大;pcmfi = 整套模型在 t 时测的增益用到 2t;
 rtmpgb / rtmpgx = rtmpg 换另外两组温度系数;rtmpr / ptmpr = 重测增益时按回归斜率定(rtmpg / ptmpg 按绝对值的平均)。
2026-12-22 10:10 PT 补充:pcmfa = pcmfs 再把比较器的失调也按补偿的倍数放大,时间的网格加密;pcmi20 / pcmi15 / pcmi12 = 同样全放大,在 t 时测的增益用到 2t / 1.5t / 1.2t;
 rtmprb / rtmprx = rtmpr 换另外两组温度系数。
2026-12-23 13:10 PT 补充:hermfa = hermf 再把读噪声、阈值失配和比较器的失调按补偿的倍数放大,时间的网格同 pcmfa;hermi20 = 同样全放大,在 t 时测的增益用到 2t;
 herm2fa / herm2i20 = 同上,参数换成 HERMES 每个极性两个器件并联的拟合(每个权重 4 个器件,和 --variant pairs2 一样多;这两条轴不要再加 pairs2)。
2026-12-27 补充:hermr7 / hermr30、herm2r7 / herm2r30 = hermfa、herm2fa 固定在 7 天、30 天,大小 = 读噪声(放大之前)。
w<S> 轴(2026-12-21):导线电阻(Ω / 单元),每个矩阵切成 S × S 个单元的小块;w<S>c 再加每块每个输出的增益校准(多一档 r = 0 作对照);
 末尾带 o 的(w64o、w64co):嵌入表没有输入的行断开,其余矩阵没有输入的行仍接 0 V。
l<S>o / l<S>co 轴(2026-12-22 14:40 PT 补充):同 w<S>o / w<S>co,但大小是位线每个单元的电阻,行线固定是它的 0.21 倍(版图量出来的比例);
 drv64(c)o / clp64(c)o / end64(c)o:线电阻固定在版图的值(位线 0.542 Ω),大小 = 每块每条行线驱动器、每条位线钳位、两者各有的电阻(Ω);
 end32(c)o(2026-12-23 04:10 PT 补充)= 同 end64(c)o,小块 32 见方。
延迟(2026-12-29,见 DELAY 和 snn_spec/delay.py,时间以读窗为 1):late / latx / lateg = 位线到膜电容的时间常数(读完马上比较;神经元里晚到的也丢掉;停 1 个读窗再比较);
 wid_lo / wid_hi / wid_r = 每个脉冲都短 / 长 / 每行一个固定随机量;这几条里嵌入表用 4 倍长的读窗,后面的比较器阈值按到得了的比例调低;late4 是阈值不调的,late1 / wid1_lo / wid1_r 是嵌入表也只用 1 个普通读窗的;
 imax = 64 行小块每条位线的电流上限(mA);cmpn = 每次比较各抽一次的随机噪声;rst = 每次减阈值少减的比例;
 leakn_hi / leakn_lo = 神经元的泄漏窗长 / 短多少个 RC,leakm_hi / leakm_lo = 记忆表的(leakm_hi 和 hold 是同一件事,只用来核对);
tw_* / twf_* = 读窗(ns)缩短,上面各项按 experiments/delay/speeds.py 的一组速度一起加(没有电流上限);tw 的膜电容跟着读窗缩,twf 的固定在 100 ns 那么大。
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.beam_eval import eval_sets, load_model                       # noqa: E402
from experiments.delay import speeds                                           # noqa: E402
from experiments.circuit_int4 import evaluate_chip, summarise                 # noqa: E402
from experiments.convert_lab import get_device, load_env                      # noqa: E402
from toy_demo.circuit_int4 import CONFIGS, IDEAL, Int4CircuitLM               # noqa: E402
from snn_spec.aging import PCM_T, STATIC                                          # noqa: E402
from toy_demo.data import split_inputs_targets                                 # noqa: E402
from toy_demo.train import teacher_forced_metrics                             # noqa: E402

N1 = CONFIGS["N1_full"]


def scaled(k, base=N1):
    """base 的全部误差一起乘 k(gain cell 的保持误差 1 - eps_hold 也乘 k)。"""
    return replace(base, sigma_g=base.sigma_g * k, read_noise=base.read_noise * k, write_err=base.write_err * k,
                   read_err=base.read_err * k, eps_hold=1.0 - (1.0 - base.eps_hold) * k, offset=base.offset * k,
                   thr_sigma=base.thr_sigma * k)


AGE_T = [100.0, 1000.0, 3600.0, 86400.0, 604800.0, 2592000.0, 31536000.0]      # 100 s、1000 s、1 小时、1 天、1 周、30 天、1 年
AGE_K = [5.0, 10.0, 20.0, 30.0, 40.0, 60.0]
AGE_KR = AGE_K + [80.0, 100.0]                                                  # RRAM 的数据到 400 K


def age(kind, comp=None, **kw):
    """编程之后电导的变化;comp = "mean" / "fit" 每个矩阵一个增益,"out" 64 × 64 小块的每个输出一个增益。"""
    if comp == "out":
        kw.update(tile=64, tile_cal=True)
    elif comp:
        kw.update(age_comp=comp)
    return lambda base, v: replace(base, age=kind, age_x=v, **kw)


def louder(base, v):
    """PCM 漂移补偿时信号放大多少,读噪声和阈值失配也放大多少。"""
    k = ((v + 20.0) / 20.0) ** 0.05
    return age("pcm", "mean")(replace(base, read_noise=base.read_noise * k, thr_sigma=base.thr_sigma * k), v)


# 编程之后随时间漂移(秒)和温度(比校准时高多少 K),设计 2026-12-21 21:10 和 23:30 PT 两次补充:{轴: (大小, (底子, 大小) → 误差)}
AGING = {
    "pcmt": (AGE_T, age("pcm")), "pcmtg": (AGE_T, age("pcm", "mean")), "pcmtc": ([0.0] + AGE_T, age("pcm", "out")),
    "pcmtm": (AGE_T, age("pcm_mean", "mean")),
    "pcmi": (AGE_T[1:], lambda base, v: replace(age("pcm", "mean")(base, 2 * v), age_cal=v)),           # 在 v 时测的增益用到 2v
    "pcmf": ([0.0] + AGE_T, age("pcm_full", "mean", prog="pcm", sigma_g=1.0)), "pcms": (AGE_T, louder),
    "hermr": (AGE_T, age("hermes", "fit")), "hermg": (AGE_T, age("hermes", "mean")), "hermc": ([0.0] + AGE_T, age("hermes", "out")),
    "hermm": (AGE_T, age("hermes_mean", "fit")), "hermf": ([0.0] + AGE_T, age("hermes_full", "fit", prog="hermes", sigma_g=1.0)),
    "cmo": (AGE_T + [315360000.0], age("cmo")), "cmoz": (AGE_T + [315360000.0], age("cmo_off")),
    "cmop": (AGE_T + [315360000.0], age("cmo", prog="cmo", sigma_g=1.0)),
    "rtmp": (AGE_KR, age("rram_t")), "rtmpg": (AGE_KR, age("rram_t", "mean")), "rtmpb": (AGE_KR, age("rram_t_b")), "rtmpx": (AGE_KR, age("rram_t_x")),
    "ptmp": (AGE_K, age("pcm_t")), "ptmpg": (AGE_K, age("pcm_t", "mean")),
    "hold": ([0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20], lambda base, v: replace(base, eps_hold=1.0 - v)),
}
# 2026-12-22 05:30 PT 补充(结论 18 审查之后加的,只有"其余误差在 N1 值"的口径)
FULL_PCM = dict(prog="pcm", sigma_g=1.0)
AGING.update({
    "pcmn": ([0.0] + AGE_T, age("pcm", "mean", **FULL_PCM)), "hermn": ([0.0] + AGE_T, age("hermes", "fit", prog="hermes", sigma_g=1.0)),      # 整套模型去掉 1/f 噪声
    "pcmfs": (AGE_T, lambda base, v: replace(louder(base, v), age="pcm_full", **FULL_PCM)),                                                    # 整套模型,读噪声和阈值失配也放大
    "pcmfi": (AGE_T[1:], lambda base, v: replace(age("pcm_full", "mean", **FULL_PCM)(base, 2 * v), age_cal=v)),                                # 整套模型,在 v 时测的增益用到 2v
    "rtmpgb": (AGE_KR, age("rram_t_b", "mean")), "rtmpgx": (AGE_KR, age("rram_t_x", "mean")),                                                  # 重测增益,另外两组系数
    "rtmpr": (AGE_KR, age("rram_t", "fit")), "ptmpr": (AGE_K, age("pcm_t", "fit")),                                                            # 重测增益,增益按回归斜率定
})
# 2026-12-22 10:10 PT 补充(再一次审查之后加的):重测增益时读噪声、阈值失配、比较器的失调一起放大,时间的网格加密
AGE_F = [100.0, 1000.0, 3600.0, 7200.0, 21600.0, 43200.0, 86400.0, 172800.0, 604800.0, 1209600.0, 2592000.0, 7776000.0, 31536000.0]


# 补偿的倍数按 ((t + t0) / t0)^指数 算。突触、输出头、嵌入表的矩阵实际的指数:90 nm 约 0.048,HERMES 0.022–0.044(嵌入表最低),
# 所以对大多数矩阵偏保守;HERMES 1 天以内个别突触矩阵实际的倍数比取的大,最多大 1%
LOUD = {"pcm": ("mean", 0.05), "hermes": ("fit", 0.04), "hermes2": ("fit", 0.04)}


def loudest(base, t, use=None, chip="pcm"):
    """整套 PCM 模型(默认 90 nm),在 t 时重测增益、用到 use(None = 就在 t);读噪声、阈值失配和比较器的失调都放大到 t 时补偿的倍数。"""
    (comp, nu), t0 = LOUD[chip], PCM_T[chip][0]
    k = ((t + t0) / t0) ** nu
    e = replace(base, read_noise=base.read_noise * k, thr_sigma=base.thr_sigma * k, offset=base.offset * k)
    return replace(age(f"{chip}_full", comp, prog=chip, sigma_g=1.0)(e, use or t), age_cal=t if use else None)


AGING.update({
    "pcmfa": (AGE_F, loudest),
    **{f"pcmi{round(10 * m)}": (AGE_F[1:], lambda base, v, m=m: loudest(base, v, m * v)) for m in (2.0, 1.5, 1.2)},
    "rtmprb": (AGE_KR, age("rram_t_b", "fit")), "rtmprx": (AGE_KR, age("rram_t_x", "fit")),
})
# 2026-12-23 13:10 PT 补充:HERMES 也把放大的电路误差全算上;herm2… 用每个极性两个器件的拟合
for _a, _chip in (("herm", "hermes"), ("herm2", "hermes2")):
    AGING.update({f"{_a}fa": ([0.0] + AGE_F, lambda base, v, c=_chip: loudest(base, v, chip=c)),
                  f"{_a}i20": (AGE_F[1:], lambda base, v, c=_chip: loudest(base, v, 2 * v, c))})
# 2026-12-27 补充:HERMES 放了 7 天、30 天时读噪声还能多大(两样同时加大;读噪声的大小是放大之前的,2 对器件时加 --variant pairs2)
JOINT_READ = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
AGING.update({f"{_a}r{_d}": (JOINT_READ, lambda base, v, c=_chip, d=_d: loudest(replace(base, read_noise=v), 86400.0 * d, chip=c))
              for _a, _chip in (("herm", "hermes"), ("herm2", "hermes2")) for _d in (7, 30)})
# 2026-12-22 14:40 PT 补充:行线、位线用从版图量出来的电阻(两者不同,results/layout),再加驱动器、位线钳位的电阻。嵌入表没有输入的行断开
LAY_BIT, LAY_ROW = 0.542, 0.116 / 0.542                                          # 双指单元最小线宽:位线 Ω / 单元、行线是它的几倍
LAY_R = [0.1, 0.2, 0.35, 0.55, 0.85, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]             # 0.35 ≈ 最宽线,0.55 ≈ 最小线宽,0.85 ≈ 最小线宽在高电阻角 125 °C
LAY_END = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]


def layout_wires(n, cal, ends=()):
    """n 见方的小块。ends 空:大小 = 位线每个单元的电阻;否则线电阻固定在版图的值,大小 = 驱动器和 / 或钳位的电阻(Ω)。"""
    def f(base, v):
        e = replace(base, r_wire=LAY_BIT if ends else v, wire_row=LAY_ROW, tile=n, tile_cal=cal, emb_open=True)
        return replace(e, **{k: v for k in ends})
    return f


LAYOUT = {**{f"l{n}{'c' if cal else ''}o": (LAY_R[:6] if n == 256 else LAY_R, layout_wires(n, cal)) for n, cal in ((32, False), (64, False), (64, True), (128, True), (256, True))},
          **{f"{a}64{'c' if cal else ''}o": (LAY_END, layout_wires(64, cal, k)) for a, k in (("drv", ("wire_drive",)), ("clp", ("wire_clamp",)), ("end", ("wire_drive", "wire_clamp")))
             for cal in (False, True)},
          **{f"end32{'c' if cal else ''}o": (LAY_END, layout_wires(32, cal, ("wire_drive", "wire_clamp"))) for cal in (False, True)}}
# 2026-12-29 补充:电路延迟(设计 docs/superpowers/specs/2026-12-29-delay-design.md),时间以读窗为 1
WID = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
TW = [1000, 700, 500, 300, 200, 150, 100, 70, 50, 30, 20, 15, 10, 7, 5, 3, 2, 1]      # 读窗(ns)
LEAKN = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2]
LEAKM = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1]
LATE = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
E4 = dict(emb_long=4.0, emb_ref=True)       # 嵌入表只读一个窗,后面没有窗等电荷到齐:单独用 4 倍长的读窗(每个词多 3 个读窗),后面的比较器阈值按到得了的比例调低
DELAY = {
    "late": (LATE, lambda base, v: replace(base, late_tau=v, **E4)),                    # 读完马上比较,神经元里晚到的留到下一个词,记忆表里晚到的写入在读出之后补上,别处丢掉
    "latx": (LATE, lambda base, v: replace(base, late_tau=v, late_keep=False, **E4)),    # 神经元里晚到的也丢掉(记忆表的写入仍会补上)
    "lateg": ([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0], lambda base, v: replace(base, late_tau=v, late_gap=1.0, **E4)),       # 停 1 个读窗再比较
    "late1": (LATE, lambda base, v: replace(base, late_tau=v)),                         # 嵌入表也只用 1 个普通读窗,比较器阈值不调
    "late4": (LATE, lambda base, v: replace(base, late_tau=v, emb_long=4.0)),           # 嵌入表用 4 倍长的读窗,比较器阈值不调
    "wid_lo": (WID, lambda base, v: replace(base, pulse=-v, **E4)), "wid_hi": (WID, lambda base, v: replace(base, pulse=v, **E4)),
    "wid_r": (WID, lambda base, v: replace(base, pulse_row=v, **E4)),
    "wid1_lo": (WID, lambda base, v: replace(base, pulse=-v)), "wid1_r": (WID, lambda base, v: replace(base, pulse_row=v)),
    "imax": ([1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05], lambda base, v: replace(base, i_max=v)),
    "cmpn": ([0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2], lambda base, v: replace(base, cmp_noise=v)),
    "rst": ([0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3], lambda base, v: replace(base, reset_short=v)),
    "leakn_hi": (LEAKN, lambda base, v: replace(base, leak_shift=v, leak_shift_mem=0.0)), "leakn_lo": (LEAKN, lambda base, v: replace(base, leak_shift=-v, leak_shift_mem=0.0)),
    "leakm_hi": (LEAKM, lambda base, v: replace(base, leak_shift_mem=v)), "leakm_lo": (LEAKM, lambda base, v: replace(base, leak_shift_mem=-v)),
    **{f"{a}_{g}": (TW, lambda base, v, g=g, fix=fix: replace(base, **speeds.fields(g, v, base, fix))) for a, fix in (("tw", False), ("twf", True)) for g in speeds.GROUPS},
}
AGE_ALONE = ("pcmt", "pcmtg", "hermr", "cmo", "rtmp", "rtmpg", "ptmp", "ptmpg", "hold")

FIXM = dict(adc_fs="fixed", adc_margin=0.2)
TREE = [0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06]

# 轴:(大小,按加大误差的方向排;把一个大小变成 N1 里的误差;把它变成单独一项的误差,None = 没有单独口径)
AXES = {
    "all": ([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0], scaled, None),
    "prog": ([0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10],
             lambda v: replace(N1, sigma_g=v), lambda v: replace(IDEAL, sigma_g=v, prog="abs", side=True)),
    "read": ([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10],
             lambda v: replace(N1, read_noise=v), lambda v: replace(IDEAL, read_noise=v, side=True)),
    "thr": ([0.02, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
            lambda v: replace(N1, thr_sigma=v), lambda v: replace(IDEAL, thr_sigma=v)),
    "state": ([0.02, 0.05, 0.10, 0.125, 0.15, 0.175, 0.20],
              lambda v: replace(N1, write_err=v, read_err=v), lambda v: replace(IDEAL, write_err=v, read_err=v)),
    "offset": ([0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08],
               lambda v: replace(N1, offset=v), lambda v: replace(IDEAL, offset=v)),
    "stuck": ([0.0001, 0.0002, 0.0003, 0.0005, 0.0007, 0.001, 0.0015, 0.002],
              lambda v: replace(N1, stuck=v), lambda v: replace(IDEAL, stuck=v, side=True)),
    "gain_lo": ([0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90],
                lambda v: replace(N1, gain=v), lambda v: replace(IDEAL, gain=v, side=True)),
    "gain_hi": ([1.01, 1.02, 1.03, 1.04, 1.05, 1.07],
                lambda v: replace(N1, gain=v), lambda v: replace(IDEAL, gain=v, side=True)),
    "adc": ([8, 7, 6, 5, 4], lambda v: replace(N1, adc_bits=v), lambda v: replace(IDEAL, adc_bits=v)),
    "adct": ([8, 7, 6, 5, 4, 3], lambda v: replace(N1, adc_bits=v, adc_fs="top"), lambda v: replace(IDEAL, adc_bits=v, adc_fs="top")),
    "wta": ([0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06],
            lambda v: replace(N1, wta=v), lambda v: replace(IDEAL, wta=v)),
    **{f"read_{n}": ([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10], lambda v, kw=kw: replace(N1, read_noise=v, **kw), None)
       for n, kw in (("a8", dict(adc_bits=8)), ("a7", dict(adc_bits=7)), ("t7", dict(adc_bits=7, adc_fs="top")),
                     ("a6", dict(adc_bits=6)), ("a5", dict(adc_bits=5)), ("t5", dict(adc_bits=5, adc_fs="top")),
                     ("t4", dict(adc_bits=4, adc_fs="top")), ("w", dict(wta=0.005)))},
    "hgain": ([0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10], lambda v: replace(N1, head_gain=v), lambda v: replace(IDEAL, head_gain=v)),
    "adcf": ([10, 9, 8, 7, 6, 5, 4, 3], lambda v: replace(N1, adc_bits=v, adc_fs="fixed"), lambda v: replace(IDEAL, adc_bits=v, adc_fs="fixed")),
    "adcu": ([8, 7, 6, 5, 4, 3, 2], lambda v: replace(N1, adc_bits=v, adc_fs="topu"), lambda v: replace(IDEAL, adc_bits=v, adc_fs="topu")),
    **{f"tree{s}": ([0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06],
                    lambda v, k=k: replace(N1, **{k: v}), lambda v, k=k: replace(IDEAL, **{k: v})) for s, k in (("", "tree"), ("n", "tree_noise"))},
    # 2026-12-22 01:45 PT 补充:固定参考的量程两端各留 20%,和大读噪声一起测;比较器树传电压的误差(只有它、和比较器失调一样大)
    "adcm": ([10, 9, 8, 7, 6, 5, 4], lambda v: replace(N1, adc_bits=v, **FIXM), lambda v: replace(IDEAL, adc_bits=v, **FIXM)),
    **{f"read_m{b}": ([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10], lambda v, b=b: replace(N1, read_noise=v, adc_bits=b, **FIXM), None) for b in (7, 6, 5)},
    "treep": (TREE, lambda v: replace(N1, tree_pass=v), lambda v: replace(IDEAL, tree_pass=v)),
    "treeq": (TREE, lambda v: replace(N1, tree=v, tree_pass=v), lambda v: replace(IDEAL, tree=v, tree_pass=v)),
    "pcm": ([0.25, 0.5, 0.75, 1.0, 1.25], lambda v: replace(N1, prog="pcm", sigma_g=v), None),
    "rram1s": ([0.25, 0.5, 0.6, 0.75, 1.0], lambda v: replace(N1, prog="rram_1s", sigma_g=v), None),
    **{f"w{n}{'c' if cal else ''}{'o' if op else ''}": (
        ([0.0] if cal else []) + [0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        lambda v, n=n, cal=cal, op=op: replace(N1, r_wire=v, tile=n, tile_cal=cal, emb_open=op),
        lambda v, n=n, cal=cal, op=op: replace(IDEAL, side=True, r_wire=v, tile=n, tile_cal=cal, emb_open=op))
       for op in (False, True) for cal in (False, True) for n in (32, 64, 128, 256)},
    **{a: (vals, lambda v, f=f: f(N1, v), (lambda v, f=f: f(replace(IDEAL, side=True), v)) if a in AGE_ALONE else None) for a, (vals, f) in AGING.items()},
    **{a: (vals, lambda v, f=f: f(N1, v), None if a == "l256co" else lambda v, f=f: f(replace(IDEAL, side=True), v)) for a, (vals, f) in LAYOUT.items()},
    **{a: (vals, lambda v, f=f: f(N1, v), lambda v, f=f: f(replace(IDEAL, side=True), v)) for a, (vals, f) in DELAY.items()},
    "rram1d": ([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0], lambda v: replace(N1, prog="rram_1d", sigma_g=v), None),
}


def stress_jobs(axes=None, alone_too=True):
    """{点的名字: (轴, 大小, Errors)};点的名字是 "<轴>=<大小>" 或 "<轴>_alone=<大小>"。"""
    out = {}
    for axis, (values, in_n1, alone) in AXES.items():
        if axes and axis not in axes:
            continue
        for v in values:
            out[f"{axis}={v}"] = (axis, v, in_n1(v))
            if alone is not None and alone_too:
                out[f"{axis}_alone={v}"] = (f"{axis}_alone", v, alone(v))
    return out


# 不重训的硬件改法:每个点的误差上再加这些字段(--variant,可用 + 连接)
VARIANTS = {"pairs2": dict(pairs=2), "pairs3": dict(pairs=3), "pairs4": dict(pairs=4),
            "emb_exact": dict(emb_exact=True), "stuck_comp": dict(stuck_comp=True)}


def variant_fields(spec):
    out = {}
    for v in (spec.split("+") if spec else []):
        out.update(VARIANTS[v])
    return out


def no_randomness(e):
    """这组误差里没有随机数:每块芯片都一样,算一次就够。"""
    return not (e.sigma_g or e.read_noise or e.emb_read_noise or e.stuck or e.thr_sigma or e.write_err or e.read_err or e.wta
                or e.tree or e.tree_noise or e.tree_pass or e.head_gain or e.pulse_row or e.cmp_noise
                or (e.age and (e.age.endswith("_full") or (e.age_x and e.age not in STATIC))))


@torch.no_grad()
def head_scale(ckt, tokens, chunk=1024):
    """理想电路上输出头读数的尺度(有目标的位置):每次读出最大绝对值的平均(ADC 的平均满量程)和最大的 logit 的平均。"""
    s_abs = s_top = 0.0
    n = 0
    for i in range(0, tokens.shape[0], chunk):
        inputs, targets, mask = split_inputs_targets(tokens[i:i + chunk].to(ckt.device))
        y = ckt(inputs)[mask].double()
        s_abs += y.abs().amax(-1).sum().item()
        s_top += y.amax(-1).sum().item()
        n += y.shape[0]
    return dict(fs_mean=s_abs / n, top1_mean=s_top / n, n=n)


@torch.no_grad()
def fixed_range(ckt, tokens, n=512, chunk=1024):
    """固定参考的 ADC 的量程:理想电路上前 n 句(有目标的位置)最大 logit 的 99.9% 分位(上端),最低的赢家和 0 里小的那个(下端)。"""
    top = []
    for i in range(0, n, chunk):
        inputs, _, mask = split_inputs_targets(tokens[i:min(i + chunk, n)].to(ckt.device))
        top.append(ckt(inputs)[mask].amax(-1).double())
    top = torch.cat(top)
    return dict(lo=min(top.min().item(), 0.0), hi=torch.quantile(top, 0.999).item(), n=len(top), sentences=n)


def with_ref(summary, ref):
    """在 summarise 的结果上加以基准计的掉幅与判定。"""
    s = dict(summary)
    s["ref_acc_drop_pt"] = 100 * (ref["token_acc"] - s["acc_mean"])
    s["ref_recall_drop_pt"] = 100 * (ref["recall"] - s["recall_mean"])
    s["ref_meets"] = s["ref_acc_drop_pt"] <= 0.5 and s["ref_recall_drop_pt"] <= 2.0
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", required=True, help="基准:同一种子、4000 步、不注入误差的 4 bit 模型的运行目录")
    ap.add_argument("--axes", default=None, help="只跑这些轴,逗号分隔")
    ap.add_argument("--chips", type=int, default=10)
    ap.add_argument("--chip-seed", type=int, default=100)
    ap.add_argument("--out", default="results/stress/eval")
    ap.add_argument("--name", default=None, help="输出文件名(默认用运行目录名)")
    ap.add_argument("--variant", default=None, help=f"不重训的硬件改法,{'/'.join(VARIANTS)},可用 + 连接;输出名加 .<variant>")
    ap.add_argument("--upto", type=float, default=None, help="每条轴只跑到这个大小(误差越大值越大的轴才能用;复核时省掉早就不过的档)")
    ap.add_argument("--stop-after", type=int, default=0, help="一条轴连着这么多档不过(以基准计)就不再跑后面的档(0 = 全跑);上限只看第一次不过之前的档,不受影响")
    ap.add_argument("--no-alone", action="store_true", help="不跑只开这一项的点(复核用)")
    ap.add_argument("--range-sentences", type=int, default=512, help="固定参考的 ADC 的量程用前几句定(0 = 全部)")
    args = ap.parse_args(argv)
    if bad := set(args.axes.split(",") if args.axes else ()) - set(AXES):
        ap.error(f"没有这些轴:{sorted(bad)}")
    torch.set_num_threads(1)
    dev = get_device()
    _, sl, demo, tokens = load_env()
    sets = None

    def build(run):
        m, cfg, info = load_model(Path(run) / "model.pt", sl, dev)
        packed = torch.load(Path(run) / "int4.pt", map_location="cpu")
        return m, cfg, info, packed

    m, cfg, info, packed = build(args.run)
    sets = eval_sets(sl, cfg)
    wta_ref, adc_range = {}, {}
    one_hot = lambda e: any(x is not None for x in (e.wta, e.tree, e.tree_noise, e.tree_pass))

    def go(model, pk, e, seed):
        if not one_hot(e):
            rg = (adc_range["lo"], adc_range["hi"]) if e.adc_fs in ("fixed", "topu") else None
            return evaluate_chip(Int4CircuitLM(model, pk, e, seed, adc_range=rg), sl, cfg, demo, sets, tokens)
        r = evaluate_chip(Int4CircuitLM(model, pk, e, seed, wta_ref=wta_ref["fs_mean"]), sl, cfg, demo, sets, tokens)
        return dict(r, ppl=None)                            # 赢者通吃只给出 one-hot,困惑度没有意义

    ideal = go(m, packed, IDEAL, 0)
    soft = teacher_forced_metrics(m, tokens, chunk=1024)["token_acc"]
    if abs(soft - ideal["token_acc"]) > 1e-4:
        raise RuntimeError(f"理想电路 {ideal['token_acc']} 与软件 {soft} 不一致")
    rm, _, _, rpacked = build(args.ref)
    ref = go(rm, rpacked, IDEAL, 0)
    del rm
    extra = variant_fields(args.variant)
    out = Path(args.out) / f"{args.name or Path(args.run).name}{'.' + args.variant if args.variant else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else dict(rows={})
    if res["rows"] and (res.get("chip_seed") != args.chip_seed or res.get("chips") != args.chips or res.get("run") != args.run
                        or res.get("ref_run", args.ref) != args.ref):
        raise RuntimeError(f"{out} 已有用别的芯片、芯片数、模型或基准算的行,不能续跑;换 --out 或 --name")
    # 记下这个文件跑过的轴(None = 全部);没记 axes 的旧文件按已有的行推
    prev = res["axes"] if "axes" in res else sorted({k.split("=")[0].removesuffix("_alone") for k in res["rows"]})
    axes = sorted(set(prev) | set(args.axes.split(","))) if args.axes and prev is not None else None
    res.update(run=args.run, ref_run=args.ref, variant=args.variant, kind=info["kind"], levels=info["levels"], chips=args.chips,
               chip_seed=args.chip_seed, axes=axes, ideal=ideal, ref_ideal=ref)
    jobs = stress_jobs(args.axes.split(",") if args.axes else None, not args.no_alone)
    if args.upto is not None:
        if any(AXES[a.removesuffix("_alone")][0][0] > AXES[a.removesuffix("_alone")][0][-1] for a, _, _ in jobs.values()):
            raise ValueError("--upto 不能用在从大到小排的轴上")
        jobs = {k: j for k, j in jobs.items() if j[1] <= args.upto}
    if any(e.adc_fs in ("fixed", "topu") for _, _, e in jobs.values()):
        adc_range.update(fixed_range(Int4CircuitLM(m, packed, IDEAL, 0), tokens, args.range_sentences or len(tokens)))
        old = res.get("adc_range")
        if old and any(abs(old[k] - adc_range[k]) > 1e-6 * adc_range["hi"] for k in ("lo", "hi")):
            raise RuntimeError(f"{out} 里的 adc_range {old} 和现在算的 {adc_range} 不一样,不能续跑")
        res["adc_range"] = dict(adc_range)
    if any(one_hot(e) for _, _, e in jobs.values()):
        wta_ref.update(head_scale(Int4CircuitLM(m, packed, IDEAL, 0), tokens))
        old = res.get("wta_ref")
        if old and abs(old["fs_mean"] - wta_ref["fs_mean"]) > 1e-6 * wta_ref["fs_mean"]:
            raise RuntimeError(f"{out} 里的 wta_ref {old} 和现在算的 {wta_ref} 不一样,不能续跑")
        res["wta_ref"] = dict(wta_ref)
    fails = {}                                              # 每条轴已经连着几档不过
    for name, (axis, v, e) in jobs.items():
        if name in res["rows"]:                             # 续跑时算过的也数
            fails[axis] = 0 if res["rows"][name]["summary"]["ref_meets"] else fails.get(axis, 0) + 1
        elif args.stop_after and fails.get(axis, 0) >= args.stop_after:
            continue
        e = replace(e, **extra)
        if name in res["rows"] and res["rows"][name]["summary"]["n_chips"] == args.chips:
            have = res["rows"][name]["errors"]
            if any(have.get(k, v) != v for k, v in asdict(e).items()):
                raise RuntimeError(f"{out} 里 {name} 的误差设置和现在的不一样,不能续跑")
            continue                                        # 断点续跑
        t0 = time.time()
        chips = [go(m, packed, e, args.chip_seed)] * args.chips if (axis.startswith("w") and axis != "wta" or axis.removesuffix("_alone") in AGING | LAYOUT | DELAY) and no_randomness(e) \
            else [go(m, packed, e, args.chip_seed + s) for s in range(args.chips)]
        s = with_ref(summarise(chips, ideal), ref)
        fails[axis] = 0 if s["ref_meets"] else fails.get(axis, 0) + 1
        res["rows"][name] = dict(axis=axis, value=v, errors=asdict(e), chips=chips, summary=s, seconds=round(time.time() - t0, 1))
        print(f"{Path(args.run).name} {name}: acc {s['acc_mean']:.4f} 整句 {s['recall_mean']:.3f} | 以基准计掉 "
              f"{s['ref_acc_drop_pt']:.2f} / {s['ref_recall_drop_pt']:.1f} {'过' if s['ref_meets'] else '不过'}", flush=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
