"""导线电阻换成版图量出来的(行线是位线的 0.21 倍),再加驱动器和位线钳位的电阻,按事先定的读法排(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-22 14:40、15:10 PT 补充)。

    .venv/bin/python experiments/stress4_layout_wire_tables.py [--out results/stress/wire_layout/compare.md]

每格:报告用芯片 100–109 / 新芯片 820–839(没有复核的轴、或两批一样时只写一个数)。这里的数都没有放大电路误差;带校准的切法放大之后见 wire_layout/amp.md。
"""
import argparse
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_tables import axis_values, crossing, limit, limit_cell, load, point, ran  # noqa: E402
from experiments.stress4_wire_amp import LAYOUT as NAMES                           # noqa: E402

TILES = [("l32o", "w32o", "32"), ("l64o", "w64o", "64"), ("l64co", "w64co", "64 + 校准"), ("l128co", "w128co", "128 + 校准"), ("l256co", "w256co", "256 + 校准")]
ENDS = [(f"{a}64{c}o", f"{t},{'加校准' if c else '不校准'}") for c in ("c", "") for a, t in (("end", "两个都有"), ("drv", "只有驱动器"), ("clp", "只有钳位"))] + [("end32co", "32 见方,两个都有,加校准"), ("end32o", "32 见方,两个都有,不校准")]
MARKS = [(0.35, "最宽线"), (0.55, "最小线宽"), (0.85, "最小线宽,高电阻角 125 °C")]


def first_fail(seeds, axis):
    """第一个不是三个种子都过的档;都过时 None。"""
    return next((v for v in axis_values(axis) if v > 0 and not all(point(r, axis, v)["summary"]["ref_meets"] for r in seeds.values())), None)


def two(P, Q, k, a, f):
    p = f(P[k], a)
    q = f(Q[k], a) if k in Q and ran(Q[k], a) else None
    return p if q is None or q == p else f"{p} / {q}"


def cross(seeds, axis):
    """越过判据的位置;第一档就不过时没法插值,写 "第一档就不过"(crossing 这时返回第一档本身)。"""
    c, first = crossing(seeds, axis), axis_values(axis)[0]
    return "第一档就不过" if c == f"{first:.2f}" else c


def end_cell(P, Q, k, a, key="ref_meets"):
    """驱动器、钳位的上限;线电阻自己(最小线宽,同一种切法)就不过时写明(设计 15:10 PT 补充第 3 条)。"""
    line = {"64co": "l64co", "32o": "l32o"}.get(a[3:], "l64o")
    if a != "end32co" and (limit(P[k], line, key)[0] or 0) < 0.55:      # 32 见方加校准没有扫线电阻
        return "线电阻自己就不过"
    return two(P, Q, k, a, lambda s, a: limit_cell(s, a, key))


def passes(P, Q, k, a, v):
    return all((limit(S[k], a)[0] or 0) >= v for S in (P, Q) if k in S and ran(S[k], a))


def table(head, rows):
    return ["| 线 | " + " | ".join(head) + " |", "|" + "---|" * (1 + len(head)), *rows, ""]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", default="results/stress/wire_layout")
    ap.add_argument("--recheck", default="results/stress/wire_layout_recheck")
    ap.add_argument("--equal", default="results/stress/wire", help="表 6:行线和位线一样大")
    ap.add_argument("--out", default="results/stress/wire_layout/compare.md")
    args = ap.parse_args(argv)
    P, Q, W = load(args.report), load(args.recheck), load(args.equal)
    L = [k for k in NAMES if k in P]
    p = ["# 版图量出来的线电阻,驱动器和钳位的电阻(experiments/stress4_layout_wire_tables.py 生成)", "", __doc__.split("\n\n")[2].strip(), "",
         "上限 = 三个种子都过判据(以基准计)的最后一档,且之前的档都过。嵌入表没有输入的行断开,其余误差在 N1 值。", ""]
    for key, title in (("ref_meets", "位线每个单元的电阻,上限(Ω;行线固定是它的 0.21 倍)"), ("meets", "同上,以自己的理想电路计(只作参考)")):
        p += [f"## {title}", "", *table([t for *_, t in TILES], [f"| {NAMES[k]} | " + " | ".join(two(P, Q, k, a, lambda s, a: limit_cell(s, a, key)) for a, *_ in TILES) + " |" for k in L])]
    p += ["越过判据的位置(插值,三个种子里最先越过的):", "", *table([t for *_, t in TILES], [f"| {NAMES[k]} | " + " | ".join(two(P, Q, k, a, cross) for a, *_ in TILES) + " |" for k in L])]
    p += ["## 版图的电阻够不够小(两批芯片都过才算)", "", *table([t for *_, t in TILES], [f"| {NAMES[k]} | " + " | ".join("、".join(m for v, m in MARKS if passes(P, Q, k, a, v)) or "都不够" for a, *_ in TILES) + " |" for k in L])]
    rows = []
    for k in L:
        cells = []
        for a, w, _ in TILES:
            if not ran(W[k], w):                      # 注入 4% + 读噪声 5% 的线没有测表 6 不校准的 32 见方
                cells.append("表 6 没测")
                continue
            f = first_fail(W[k], w)
            now = limit(P[k], a)[0]
            top = axis_values(a)[-1]
            cells.append("表 6 到顶" if f is None else f"看不出(只到 {top:g} Ω)" if f > top else ("**有**" if (now or 0) >= f else "没有") + f"(表 6 在 {f:g} Ω 不过,这里到 {'≥' if now == top else ''}{now if now is None else format(now, 'g')} Ω)")
        rows.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")
    p += ["## 行线小有没有好处(芯片 100–109;在表 6 第一个不过的那一档或更大的电阻上也过才算有)", "", *table([t for *_, t in TILES], rows)]
    for key, title in (("ref_meets", "驱动器、钳位的电阻,上限(Ω,每个小块的每条线各一个;没写大小的是 64 见方;线电阻固定在最小线宽的值)"), ("meets", "同上,以自己的理想电路计(只作参考)")):
        p += [f"## {title}", "", *table([t for _, t in ENDS], [f"| {NAMES[k]} | " + " | ".join(end_cell(P, Q, k, a, key) for a, _ in ENDS) + " |" for k in L])]
    p += ["越过判据的位置:", "", *table([t for _, t in ENDS], [f"| {NAMES[k]} | " + " | ".join(two(P, Q, k, a, cross) for a, _ in ENDS) + " |" for k in L])]
    p += ["只开这一项(没有别的误差)的上限:", "", *table([t for *_, t in TILES[:-1]] + [t for _, t in ENDS],
                                               [f"| {NAMES[k]} | " + " | ".join(limit_cell(P[k], a + "_alone") for a in [t[0] for t in TILES[:-1]] + [e[0] for e in ENDS]) + " |" for k in L])]
    Path(args.out).write_text("\n".join(p), encoding="utf-8")
    print("\n".join(p))


if __name__ == "__main__":
    main()
