"""编程之后随时间漂移和温度的几项比较,按事先定的读法排(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-21 21:10、23:30 PT 和 2026-12-22 05:30 PT 补充)。

    .venv/bin/python experiments/stress4_aging_tables.py [--out results/stress/aging/compare.md]

每格:报告用芯片 100–109 / 新芯片 760–779(没有复核的轴只有一个数),其余误差在 N1 值,除非写明"只开"。
外推的格子带 *:PCM 超过 1 天(相关的数据到 10⁵ 秒),HERMES 全部(测量时长没查到),CMO 超过 1 小时(只有一个电导测到 1 周),PCM 升温超过 43 K(数据到 70 °C)。
"""
import argparse
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_readout_tables import NAMES                              # noqa: E402
from experiments.stress4_tables import TIMES, axis_values, crossing, fmt, limit, limit_cell, load, point, ran  # noqa: E402

DAY, HOUR = 86400.0, 3600.0
MEASURED = {"pcm": DAY, "herm": -1.0, "cmo": HOUR, "ptmp": 43.0}                  # 数据测到多久(秒)、多热(比校准时高多少 K),之后算外推
AXES = [
    ("PCM(90 nm,公开拟合)", [("pcmt", "不补偿,只加漂移"), ("pcmtg", "每个矩阵一个增益"), ("pcmtc", "64 见方小块每个输出一个增益"), ("pcms", "每个矩阵一个增益,读噪声和阈值失配也放大"),
                        ("pcmtm", "每个矩阵一个增益,器件之间没有差异"), ("pcmf", "**整套公开模型**(自己的编程误差 + 漂移 + 1/f 噪声)"), ("pcmn", "整套模型,去掉 1/f 噪声"), ("pcmfs", "整套模型,读噪声和阈值失配也放大"),
                        ("pcmi", "只加漂移,在 t 测的增益用到 2t"), ("pcmfi", "整套模型,在 t 测的增益用到 2t")]),
    ("PCM(HERMES,一个器件)", [("hermr", "每个矩阵一个增益(回归)"), ("hermg", "每个矩阵一个增益(绝对值平均)"), ("hermc", "64 见方小块每个输出一个增益"),
                           ("hermm", "每个矩阵一个增益,器件之间没有差异"), ("hermf", "**整套公开模型**(自己的编程误差 + 漂移 + 1/f 噪声)"), ("hermn", "整套模型,去掉 1/f 噪声")]),
    ("RRAM(CMO/HfOx),不补偿", [("cmo", "漂移"), ("cmoz", "目标是 G_off 的器件不整体移"), ("cmop", "换成这种器件自己的编程误差")]),
    ("RRAM 温度(HfOx),比校准时高多少", [("rtmp", "不补偿"), ("rtmpb", "不补偿,第二张图的系数"), ("rtmpx", "不补偿,G_off 的器件每 K 涨 3%"), ("rtmpg", "在那个温度重测增益"),
                                    ("rtmpgb", "重测增益,第二张图的系数"), ("rtmpgx", "重测增益,G_off 的器件每 K 涨 3%"), ("rtmpr", "重测增益(按回归定)")]),
    ("PCM 温度,比校准时高多少", [("ptmp", "不补偿"), ("ptmpg", "在那个温度重测增益"), ("ptmpr", "重测增益(按回归定)")]),
    ("注意力状态每步丢掉多少", [("hold", "gain cell 的保持损失")]),
]


def star(axis, seeds, key):
    """上限在外推的范围里就加 *;在 t 测的增益用到 2t 的按 2t 看,PCM 温度的数据到 70 °C(300 K 校准,约 +43 K)。"""
    base = axis.removesuffix("_alone")
    m = next((t for p, t in MEASURED.items() if base.startswith(p)), None)
    if m is None:
        return ""
    lim = limit(seeds, axis, key)[0]
    return "*" if lim is not None and lim * (2 if base in ("pcmi", "pcmfi") else 1) > m else ""


def merged(folder, extra):
    """两个文件夹里同一条线、同一个种子的点放到一起;芯片、模型、基准必须一样,同名的点必须逐位相同。"""
    out, more = load(folder), load(extra)
    for line, seeds in more.items():
        for s, r in seeds.items():
            base = out[line][s]
            assert all(base[k] == r[k] for k in ("chips", "chip_seed", "run", "ref_run")), (line, s)
            assert all(base["rows"].get(k, v) == v for k, v in r["rows"].items()), (line, s)
            base["rows"].update(r["rows"])
            base["axes"] = sorted({*base["axes"], *r["axes"]})
    return out


def cell(seeds, axis, key="ref_meets"):
    txt = limit_cell(seeds, axis, key)
    if txt.startswith("<"):
        txt = "刚编程完就不过" if axis_values(axis)[0] == 0.0 and axis.removesuffix("_alone") in ("pcmf", "hermf", "pcmn", "hermn") else f"{fmt(axis, axis_values(axis)[0])}就不过"
    return txt + star(axis, seeds, key)


def table(P, Q, axes, key="ref_meets", suffix=""):
    rows = ["| 线 | " + " | ".join(t for _, t in axes) + " |", "|" + "---|" * (1 + len(axes))]
    for k, name in NAMES.items():
        if k not in P:
            continue
        cells = []
        for a, _ in axes:
            p = cell(P[k], a + suffix, key)
            q = cell(Q[k], a, key) if not suffix and k in Q and ran(Q[k], a) else None
            cells.append(p if q is None or p == q else f"{p} / {q}")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", default="results/stress/aging")
    ap.add_argument("--recheck", default="results/stress/aging_recheck")
    ap.add_argument("--extra", default="results/stress/aging2", help="补跑的轴,和 --report 同一批芯片")
    ap.add_argument("--extra-recheck", default="results/stress/aging2_recheck", help="补跑的复核,和 --recheck 同一批芯片")
    ap.add_argument("--out", default="results/stress/aging/compare.md")
    args = ap.parse_args(argv)
    P, Q = merged(args.report, args.extra), merged(args.recheck, args.extra_recheck)
    p = ["# 编程之后的漂移和温度(experiments/stress4_aging_tables.py 生成)", "",
         "上限 = 三个种子都过判据(以基准计)的最后一档,且之前的档都过。每格:芯片 100–109 / 新芯片 760–779;两批一样或没有复核的只写一个数。\"≥\" = 网格最高一档也过。其余误差在 N1 值,除非注明\"只开\"。",
         "补偿后过 = 只要刚测过增益,编程后这么久之内不用重新编程;不补偿过 = 这么久之内什么都不用做;\"在 t 测的增益用到 2t\"过 = 编程后过了 t,再过同样长的时间之内不用重测。",
         "\\* = 外推:PCM 超过 1 天(相关的数据到 10⁵ 秒),HERMES 全部(测量时长没查到),CMO 超过 1 小时,PCM 升温超过 43 K(数据到 70 °C)。\"在 t 测的增益用到 2t\"按 2t 看。", ""]
    for title, axes in AXES:
        p += [f"## {title}", "", *table(P, Q, axes), "", "以自己的理想电路计(只作参考):", "", *table(P, Q, axes, key="meets"), ""]
        alone = [(a, t) for a, t in axes if a in ("pcmt", "pcmtg", "hermr", "cmo", "rtmp", "rtmpg", "ptmp", "ptmpg", "hold")]
        if alone:
            p += ["只开这一项(以基准计):", "", *table(P, Q, alone, suffix="_alone"), ""]
        p += ["越过判据的位置(插值,三个种子里最先越过的;时间按对数插值):", "", "| 线 | " + " | ".join(a for a, _ in axes) + " |", "|" + "---|" * (1 + len(axes))]
        for k, name in NAMES.items():
            if k in P:
                p.append(f"| {name} | " + " | ".join(crossing(P[k], a) + (f" / {crossing(Q[k], a)}" if k in Q and ran(Q[k], a) else "") for a, _ in axes) + " |")
        p.append("")
    p += ["## 对照:补偿本身的好处(时间 0,以基准计的整句掉幅,种子 0、1、2)", "", "| 线 | 不加漂移(N1) | pcmtc = 0 | hermc = 0 | pcmf = 0 | hermf = 0 | pcmn = 0 | hermn = 0 |", "|---|---|---|---|---|---|---|---|"]
    E = load("results/stress/eval")
    d = lambda seeds, a, v: "、".join("…" if point(r, a, v) is None else f"{point(r, a, v)['summary']['ref_acc_drop_pt']:.2f} / {point(r, a, v)['summary']['ref_recall_drop_pt']:.1f}" for _, r in sorted(seeds.items()))
    for k, name in NAMES.items():
        if k in P:
            p.append(f"| {name} | {d(E[k], 'read', 0.01)} | " + " | ".join(d(P[k], a, 0.0) for a in ("pcmtc", "hermc", "pcmf", "hermf", "pcmn", "hermn")) + " |")
    Path(args.out).write_text("\n".join(p) + "\n", encoding="utf-8")
    print("\n".join(p))


if __name__ == "__main__":
    main()
