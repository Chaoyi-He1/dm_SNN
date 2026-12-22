"""输出头读出的几项比较,按事先定的读法算好(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-21 17:25 和 19:20 PT 补充)。

    .venv/bin/python experiments/stress4_readout_tables.py [--out results/stress/readout/compare.md]

1. 读噪声 × 读出:和同一批芯片上理想读出的 read 上限差几档(1% 一档就不过的组合不参加,那是位数不够);
2. 固定参考的 ADC:adcf 减 adcu 的位数;
3. 比较器树和赢者通吃:按每次比较的误差标准差比(wta 乘 √2),用插值的越过位置,每个种子各算一个比值;
   区间 = 对芯片重抽 2000 次(同一次重抽里两条轴用同样的芯片)的 2.5–97.5% 分位,先对三个种子取平均。
   重抽时整个网格都没越过的,按网格最高一档(6%)算。
报告用芯片 100–109:read、wta、adct 分别来自 eval/、wta/、wta/,其余来自 readout/;复核芯片 740–759 全部来自 readout_recheck/;
量程用全部句子定的 adcf、adcu(2026-12-21 23:55 PT 补充,看到结果之后加的)来自 readout_range/ 和 readout_range_recheck/。
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_tables import axis_values, fmt, limit, limit_cell, load, point  # noqa: E402

NAMES = {"BR8_8k_abs2": "现在最好的:二值 T = 8", "BR8W_abs2x4": "二值加宽", "TC4_abs2x4": "三值", "TC4W_abs2x4": "三值加宽",
         "TC4_abs2r5x4": "三值,读噪声 5%", "TC4W_abs2r5x4": "三值加宽,读噪声 5%"}
COMBOS = ["read_a8", "read_a7", "read_a6", "read_a5", "read_t7", "read_t5", "read_t4", "read_w"]
S = Path("results/stress")


def merged(dirs):
    """{线: {种子: 结果}},几个目录里同一个文件的行合在一起(前面的目录优先)。只留 6 条主要的线。"""
    out = {}
    for d in dirs:
        for k, seeds in load(S / d).items():
            if k not in NAMES:
                continue
            for s, r in seeds.items():
                have = out.setdefault(k, {}).get(s)
                if have is None:
                    out[k][s] = {**r, "rows": dict(r["rows"]), "axes": None}
                    continue
                assert (have["chips"], have["chip_seed"], have["run"], have["ref_ideal"]) == (r["chips"], r["chip_seed"], r["run"], r["ref_ideal"]), (d, k, s)
                have["rows"] = {**r["rows"], **have["rows"]}
    return out


def has(seeds, axis):
    return all(point(r, axis, axis_values(axis)[0]) is not None for r in seeds.values())


def step(seeds, axis, key):
    """上限在网格上的位置,第一档就不过 = -1。"""
    lim, complete, _ = limit(seeds, axis, key)
    assert complete, axis
    return -1 if lim is None else axis_values(axis).index(lim)


def verdict(seeds, axis, key="ref_meets"):
    if not has(seeds, axis):
        return "—"
    cell, i, j = limit_cell(seeds, axis, key), step(seeds, axis, key), step(seeds, "read", key)
    if i < 0:
        return f"{cell}:位数不够"
    d = j - i
    return f"{cell}:" + ("不变差" if d <= 0 else "低一档" if d == 1 else f"低 {d} 档")


def drops(res, axis):
    """[值数, 芯片数, 2]:每块芯片以基准计的(准确率, 整句)掉幅,百分点。"""
    ref = res["ref_ideal"]
    return np.array([[[100 * (ref["token_acc"] - c["token_acc"]), 100 * (ref["recall"] - c["recall"])] for c in point(res, axis, v)["chips"]]
                     for v in axis_values(axis)])


def cross(d, vals):
    """掉幅 [值数, 2](芯片平均)第一次越过判据的插值位置;没越过返回最后一档。"""
    over = np.maximum(d[:, 0] / 0.5, d[:, 1] / 2.0)
    i = int(np.argmax(over > 1)) if (over > 1).any() else -1
    if i < 0:
        return vals[-1]
    return vals[0] if i == 0 else vals[i - 1] + (1 - over[i - 1]) / (over[i] - over[i - 1]) * (vals[i] - vals[i - 1])


def ratio(groups, axis, ref_axis, scale, n=2000):
    """每个种子 越过位置(axis) / (scale × 越过位置(ref_axis)):三个种子的平均和按芯片重抽的区间。groups = 几批芯片,合在一起算。"""
    va, vr = np.array(axis_values(axis), float), np.array(axis_values(ref_axis), float)
    both = [(np.concatenate([drops(g[s], axis) for g in groups], 1), np.concatenate([drops(g[s], ref_axis) for g in groups], 1)) for s in sorted(groups[0])]
    f = lambda idx: np.mean([cross(a[:, idx].mean(1), va) / (scale * cross(r[:, idx].mean(1), vr)) for a, r in both])
    m, rng = both[0][0].shape[1], np.random.default_rng(0)
    lo, hi = np.percentile([f(rng.integers(0, m, m)) for _ in range(n)], [2.5, 97.5])
    return float(f(np.arange(m))), float(lo), float(hi)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/readout/compare.md")
    args = ap.parse_args(argv)
    P, Q = merged(["readout", "wta", "eval"]), merged(["readout_recheck"])
    p = ["# 输出头读出的比较(experiments/stress4_readout_tables.py 生成)", "",
         "上限的定法同 `tables.md`。每格两个数:报告用芯片 100–109 / 新芯片 740–759。其余误差在 N1 值,除非注明\"只开\"。", "",
         "## 读噪声 × 读出(以基准计)", "",
         "和同一批芯片上理想读出(`read`)的上限差几档;\"位数不够\" = 读噪声 1% 就不过,不参加比较。理想读出到网格最高一档(≥10%)时,差几档是至少差几档。", "",
         "| 线 | 理想读出 | " + " | ".join(COMBOS) + " |", "|" + "---|" * (2 + len(COMBOS))]
    for key, title in (("ref_meets", None), ("meets", "## 读噪声 × 读出(以自己的理想电路计,只作参考)")):
        if title:
            p += ["", title, "", "| 线 | 理想读出 | " + " | ".join(COMBOS) + " |", "|" + "---|" * (2 + len(COMBOS))]
        for k, name in NAMES.items():
            p.append(f"| {name} | {limit_cell(P[k], 'read', key)} / {limit_cell(Q[k], 'read', key)} | " +
                     " | ".join("—" if not has(P[k], a) else f"{verdict(P[k], a, key)} / {verdict(Q[k], a, key)}" for a in COMBOS) + " |")
    p += ["", "## 固定参考的 ADC", "",
          "`adct` = 满量程取每次读出最大的 logit(码有一半留给负数);`adcu` = 上端每次知道、下端固定、码均匀分;`adcf` = 上下端都固定。代价 = adcf − adcu(\"≥\" = adcu 到了网格最低的 2 位)。\"<10 位\"\"<8 位\" = 网格最高的 10 位、8 位也不过,不是少于这个位数就够。", "",
          "| 线 | adct | adcu | adcf | 固定参考的代价 | adcu 只开 | adcf 只开 | adcu,以自己的理想电路计 | adcf,以自己的理想电路计 | 每个种子 adcf 越线的位置 | 固定的量程(logit,种子间) |", "|" + "---|" * 11]
    for k, name in NAMES.items():
        cost = []
        for X in (P[k], Q[k]):
            f, u = limit(X, "adcf")[0], limit(X, "adcu")[0]
            cost.append(("≥" if u == axis_values("adcu")[-1] else "") + str(f - u))
        two = lambda a, key="ref_meets": f"{limit_cell(P[k], a, key)} / {limit_cell(Q[k], a, key)}"
        seeds = lambda X: "、".join(f"{cross(drops(r, 'adcf').mean(1), np.array(axis_values('adcf'), float)):.1f}" for _, r in sorted(X.items()))
        lo, hi = zip(*[(r["adc_range"]["lo"], r["adc_range"]["hi"]) for r in Q[k].values()])
        p.append(f"| {name} | {two('adct')} | {two('adcu')} | {two('adcf')} | {cost[0]} / {cost[1]} 位 | {limit_cell(P[k], 'adcu_alone')} | {limit_cell(P[k], 'adcf_alone')} | "
                 f"{two('adcu', 'meets')} | {two('adcf', 'meets')} | {seeds(P[k])} / {seeds(Q[k])} | {min(lo):.1f} 到 {max(lo):.1f},{min(hi):.1f} 到 {max(hi):.1f} |")
    if all((S / d).exists() for d in ("readout_range", "readout_range_recheck")):
        A, B = merged(["readout_range"]), merged(["readout_range_recheck"])
        p += ["", "### 量程改用全部 4003 句定(看到结果之后加的;只有二值的两条线,三值的下端是 0 或接近 0)", "",
              "| 线 | adcu | adcf | 代价 | 每个种子 adcf 越线的位置 | 以自己的理想电路计:adcu | adcf | 下端(logit,种子 0、1、2):前 512 句 → 全部 | 上端 |", "|" + "---|" * 9]
        for k in A:
            two = lambda a, key="ref_meets": f"{limit_cell(A[k], a, key)} / {limit_cell(B[k], a, key)}"
            cost = [str(limit(X, "adcf")[0] - limit(X, "adcu")[0]) for X in (A[k], B[k])]
            seeds = lambda X: "、".join(f"{cross(drops(r, 'adcf').mean(1), np.array(axis_values('adcf'), float)):.1f}" for _, r in sorted(X.items()))
            rg = lambda e: "、".join(f"{P[k][s]['adc_range'][e]:.1f} → {A[k][s]['adc_range'][e]:.1f}" for s in sorted(A[k]))
            p.append(f"| {NAMES[k]} | {two('adcu')} | {two('adcf')} | {cost[0]} / {cost[1]} 位 | {seeds(A[k])} / {seeds(B[k])} | {two('adcu', 'meets')} | {two('adcf', 'meets')} | {rg('lo')} | {rg('hi')} |")
    p += ["", "## 比较器树和赢者通吃", "",
          "`wta` 每一列一个静态失调 s,两列之差的标准差 √2·s;`tree` 每个比较器一个静态失调,`treen` 每次比较一个动态噪声。比值 = 树的越线位置 / (√2 × wta 的越线位置),三个种子的平均,方括号是按芯片重抽的 95% 区间;1 = 连比 12 级没有额外代价。", "",
          "| 线 | wta 上限 | tree 上限 | treen 上限 | tree 只开 | treen 只开 | tree 比值,100–109 | 740–759 | 两批合计 30 块 | treen 比值,100–109 | 740–759 | 两批合计 30 块 | tree 上限换成 logit(每个比较器) |", "|" + "---|" * 13]
    for k, name in NAMES.items():
        two = lambda a: f"{limit_cell(P[k], a)} / {limit_cell(Q[k], a)}"
        rat = []
        for a in ("tree", "treen"):
            for X in ([P[k]], [Q[k]], [P[k], Q[k]]):
                m, lo, hi = ratio(X, a, "wta", 2 ** 0.5)
                rat.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
        fs = [r["wta_ref"]["fs_mean"] for r in Q[k].values()]
        lg = [f"{limit(X, 'tree')[0] * min(fs):.2f}–{limit(X, 'tree')[0] * max(fs):.2f}" for X in (P[k], Q[k])]
        p.append(f"| {name} | {two('wta')} | {two('tree')} | {two('treen')} | {limit_cell(P[k], 'tree_alone')} | {limit_cell(P[k], 'treen_alone')} | " + " | ".join(rat) + f" | {lg[0]} / {lg[1]} |")
    p += ["", "## 每一路增益不同(`hgain`,读出理想)", "", "| 线 | 上限 | 只开 | 以自己的理想电路计 |", "|---|---|---|---|"]
    for k, name in NAMES.items():
        p.append(f"| {name} | {limit_cell(P[k], 'hgain')} / {limit_cell(Q[k], 'hgain')} | {limit_cell(P[k], 'hgain_alone')} | {limit_cell(P[k], 'hgain', 'meets')} / {limit_cell(Q[k], 'hgain', 'meets')} |")
    Path(args.out).write_text("\n".join(p) + "\n", encoding="utf-8")
    print("\n".join(p))


if __name__ == "__main__":
    main()
