"""三值加宽注入 6% + 读噪声 5% 和推荐的(注入 4% + 读噪声 5%)、只注入 6% 的并排,按事先定的读法(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-27 的补充)。

    .venv/bin/python experiments/stress4_inject4_tables.py [--out results/stress/inject4.md]

每格:芯片 100–109 / 复核的新芯片;一样的只写一个数,° = 没有复核。上限的定法同 stress4_tables.py。
"""
import argparse
import json
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_aging_tables import cell as limit_txt                                    # noqa: E402
from experiments.stress4_pairs_aging_tables import OTHER, RRAM, drops, has, interval, pool        # noqa: E402
from experiments.stress4_tables import DECREASING, axis_values, crossing, limit, point             # noqa: E402
from experiments.stress4_wire_amp import KINDS, amp_limit, collect, curve                         # noqa: E402

REC, NEW, OLD = "TC4W_abs4r5x4", "TC4W_abs6r5x4", "TC4W_abs6x4"
NAMES = {REC: "注入 4% + 读噪声 5%(推荐)", NEW: "**注入 6% + 读噪声 5%**", OLD: "只注入 6%"}
MONTH = 2592000.0
HERM = [("hermfa.pairs2", "两对各自独立编程取平均"), ("herm2fa", "两个器件一起编程")]
# (标题, 报告用文件夹, 复核文件夹, 轴)
GROUPS = [
    ("基本的几条", ["eval"], ["recheck"], [("prog", "编程误差"), ("all", "所有误差一起放大"), ("read", "读噪声"), ("rram1d", "RRAM 1 天曲线"), *OTHER, ("adct", "ADC,满量程取最大 logit")]),
    ("导线电阻(Ω / 单元,没有算放大的电路误差)", ["wire"], ["wire_open_recheck"], [("w64o", "64 见方不校准"), ("w32co", "32 见方加校准"), ("w64co", "64 见方加校准"), ("w128co", "128 见方加校准"), ("w256co", "256 见方加校准")]),
    ("输出头读出", ["readout2"], ["readout2_recheck"], [("adcm", "固定参考、留 20% 的 ADC"), ("read_m6", "它用 6 位时的读噪声"), ("read_m5", "它用 5 位时的读噪声"), ("wta", "赢者通吃的失调"), ("treeq", "比较器树,传电压 + 失调"), ("hgain", "每一路增益不同")]),
    ("漂移,1 对器件", ["aging3", "aging4"], ["aging3_recheck", "aging4_recheck"], [("pcmfa", "90 nm PCM,刚测过增益"), ("pcmi20", "增益用到 2t"), ("pcmi15", "用到 1.5t"), ("pcmi12", "用到 1.2t"), ("hermf", "HERMES,不算放大"), ("hermfa", "HERMES,算上放大"), ("hermi20", "HERMES,增益用到 2t")]),
    ("RRAM 漂移、升温和状态保持,1 对器件", ["aging3"], ["aging3_recheck"], [*RRAM, ("hold", "状态保持")]),
]
PAIRS = [
    ("漂移,2 对器件(后两列本来就是每个权重 4 个器件)", ["aging3", "aging4"], ["aging3_recheck", "aging4_recheck"],
     [("pcmfa.pairs2", "90 nm PCM,刚测过增益"), ("pcmi20.pairs2", "增益用到 2t"), ("hermfa.pairs2", "HERMES,取平均"), ("hermi20.pairs2", "取平均,增益用到 2t"), ("herm2fa", "HERMES,一起编程"), ("herm2i20", "一起编程,增益用到 2t")]),
    ("RRAM 漂移和升温,2 对器件", ["aging4_rram"], ["aging4_rram_recheck"], [(f"{a}.pairs2", t) for a, t in RRAM]),
    ("其他轴,2 对器件", ["eval"], ["recheck"], [(f"{a}.pairs2", t) for a, t in (("prog", "编程误差"), ("all", "所有误差一起放大"), ("read", "读噪声"), *OTHER)]),
]


def split(k, a):
    """轴名后面的 .pairs2 挪到线名上。"""
    return (f"{k}.pairs2", a.removesuffix(".pairs2")) if a.endswith(".pairs2") else (k, a)


def cell(D, k, a, key="ref_meets"):
    k, a = split(k, a)
    out = [limit_txt(X[k], a, key) if has(X, k, a) else None for X in D]
    if out[0] is None:
        return "—"
    return out[0] + "°" if len(out) < 2 or out[1] is None else out[0] if len(set(out)) == 1 else " / ".join(x or "—" for x in out)


def rank(X, k, a):
    k, a = split(k, a)
    if not has(X, k, a):
        return None
    lim, complete, _ = limit(X[k], a)
    if not complete:
        raise ValueError(f"{k} {a} 没有跑完")
    return 0 if lim is None else axis_values(a).index(lim) + 1


def versus(D, a, new=NEW, base=REC):
    """读法 3:两批都高一档以上 = 高;任何一批低 = 低;两边都到网格一头的比不出。"""
    got = []
    for X in D:
        n, b = rank(X, new, a), rank(X, base, a)
        if n is not None and b is not None:
            top = len(axis_values(split(new, a)[1]))
            got.append("都到网格最高" if n == b == top else "都从第一档就不过" if n == b == 0 else "高" if n > b else "低" if n < b else "一样")
    if not got:
        return "—"
    s = "**低**" if "低" in got else got[0] if len(set(got)) == 1 else "、".join(got)
    if "低" in got and len(set(got)) > 1:
        s += f"({' / '.join(got)})"
    return s + ("" if len(got) == len(D) else "°")


def month(D3, k):
    """HERMES 两种编程方法在三批芯片上的上限(秒)。"""
    out = {}
    for a, _ in HERM:
        kk, aa = split(k, a)
        out[a] = [limit(X[kk], aa)[0] or 0.0 for X in D3]
    return out


def table(head, rows):
    return ["| | " + " | ".join(head) + " |", "|" + "---|" * (1 + len(head)), *rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/inject4.md")
    args = ap.parse_args(argv)
    p = ["# 三值加宽注入 6% + 读噪声 5%:和推荐的、只注入 6% 的并排(experiments/stress4_inject4_tables.py 生成)", "",
         "上限 = 三个种子都过判据(以基准计)的最后一档。每格:芯片 100–109 / 复核的新芯片,一样的只写一个数,° = 没有复核。\\* = 外推。其余误差在 N1 值。",
         "\"对推荐的\":两批都高一档以上写\"高\",任何一批低写\"低\"(括号里按批写)。", ""]
    low = []
    for title, rep, new, axes in [*GROUPS, *PAIRS]:
        D = [pool(*rep), pool(*new)]
        for key, t in (("ref_meets", ""), ("meets", ",以自己的理想电路计(只作参考)")):
            rows = [f"| {t2} | " + " | ".join(cell(D, k, a, key) for k in NAMES) + (f" | {versus(D, a)} |" if key == "ref_meets" else " |") for a, t2 in axes]
            p += [f"## {title}{t}", "", *table([*NAMES.values()] + (["对推荐的"] if key == "ref_meets" else []), rows), ""]
        rows = [f"| {t2} | " + " | ".join(" / ".join(crossing(X[kk], aa) if has(X, kk, aa) else "—" for X in D) for kk, aa in (split(k, a) for k in NAMES)) + " |" for a, t2 in axes]
        p += ["越过判据的位置(插值,最先越过的种子):", "", *table([*NAMES.values()], rows), ""]
        low += [f"{title}:{t2}" for a, t2 in axes if "低" in versus(D, a)]
    amp = {}
    logs, sets, tiles = KINDS["inject2"]
    rows = []
    for a, t in tiles:
        c = []
        for k in NAMES:
            v = [amp_limit(x)[0] if (x := curve(collect(logs, f"amp_{tag}"), k, a)) else None for tag, *_ in sets]
            amp[k, a] = v
            c.append(" / ".join("—" if x is None else f"{x:g}" for x in v))
        rows.append(f"| {t} | " + " | ".join(c) + " |")
    p += ["## 导线,带校准的切法,全部电路误差放大之后(Ω;— = 没有复核或重算的最低一档也不过,看 wire/amp_inject.md)", "", *table([*NAMES.values()], rows), ""]
    D3 = [pool("aging4"), pool("aging4_recheck"), pool("aging4_third")]
    p += ["## HERMES 能放多久,三批芯片(100–109 / 760–779 / 1200–1219),全部外推", "", "| | " + " | ".join(t for _, t in HERM) + " |", "|---|---|---|"]
    for key, t in (("ref_meets", ""), ("meets", ",以自己的理想电路计")):
        for k, name in NAMES.items():
            p.append(f"| {name}{t} | " + " | ".join(" / ".join(limit_txt(X[kk], aa, key) for X in D3) for kk, aa in (split(k, a) for a, _ in HERM)) + " |")
    p += ["", "1 个月和 3 个月时的整句掉幅(个百分点,三个种子的范围):", "", "| | 时刻 | " + " | ".join(t for _, t in HERM) + " |", "|---|---|---|---|"]
    for k, name in NAMES.items():
        for v, t in ((MONTH, "1 个月"), (7776000.0, "3 个月")):
            p.append(f"| {name} | {t} | " + " | ".join(" / ".join(drops(X, *split(k, a), v) for X in D3) for a, _ in HERM) + " |")
    acc = lambda X, k, a: [point(r, a, MONTH)["summary"]["ref_acc_drop_pt"] for r in X[k].values()]
    p += ["", "1 个月时 token 准确率掉多少(线是 0.5):", "", "| | " + " | ".join(t for _, t in HERM) + " |", "|---|---|---|"]
    for k, name in NAMES.items():
        p.append(f"| {name} | " + " | ".join(" / ".join(f"{min(z):.2f}–{max(z):.2f}" for z in (acc(X, *split(k, a)) for X in D3)) for a, _ in HERM) + " |")
    P, Q = pool("aging3", "aging4"), pool("aging3_recheck", "aging4_recheck")
    p += ["", "## 增益每过一倍的时间重测一次够不够", "", "| | 90 nm,1 对 | 90 nm,2 对 | HERMES,1 对 | HERMES,2 对取平均 | HERMES,一起编程 |", "|" + "---|" * 6]
    for k, name in NAMES.items():
        p.append(f"| {name} | " + " | ".join(interval(P, Q, kk, a, j) for kk, a, j in ((k, "pcmi20", "pcmfa"), (f"{k}.pairs2", "pcmi20", "pcmfa"), (k, "hermi20", "hermfa"), (f"{k}.pairs2", "hermi20", "hermfa"), (k, "herm2i20", "herm2fa"))) + " |")
    # 事先定的第 1 条
    R = [pool("readout2"), pool("readout2_recheck")]
    m = month(D3, NEW)
    a_ok = all(x >= MONTH for v in m.values() for x in v)
    b_ok = all((limit(X[NEW], "read_m6")[0] or 0) >= 0.10 for X in R)
    c_ok = all(x is not None and x >= 1.0 for a in ("w64co", "w128co") for x in amp[NEW, a])
    yes = lambda b: "满足" if b else "**不满足**"
    p += ["", "## 事先定的第 1 条", "", f"- (a) 两种编程方法在三批芯片上都 ≥ 1 个月:{yes(a_ok)}", f"- (b) 固定参考的 6 位 ADC 下读噪声两批都 ≥ 10%:{yes(b_ok)}",
          f"- (c) 放大重算后 64、128 见方加校准的导线不低于 1 Ω:{yes(c_ok)}", f"- 结论:{'写成 HERMES 上要放 1 个月、读噪声又大时的可选项' if a_ok and b_ok and c_ok else '不写进怎么选'}", "",
          "比推荐的低一档以上的轴:" + (";".join(low) or "没有") + "。", ""]
    Path(args.out).write_text("\n".join(p), encoding="utf-8")
    print(json.dumps(dict(month=m, a=a_ok, b=b_ok, c=c_ok, low=low), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
