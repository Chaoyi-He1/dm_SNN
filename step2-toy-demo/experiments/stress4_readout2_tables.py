"""输出头读出剩下两项的比较,按事先定的读法算(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-22 01:45 PT 补充)。

    .venv/bin/python experiments/stress4_readout2_tables.py [--out results/stress/readout2/compare.md]

1. 固定参考的 ADC,量程两端各留 20%:位数和不留余量的 adcf、上端每次知道的 adcu 并排;和大读噪声一起时和理想读出比差几档;
2. 比较器树:传电压的误差(treep)、和比较器失调一样大同时有(treeq),对只有比较器失调(tree)的比值。
芯片 100–109:read 来自 eval/,adcf、adcu、tree 来自 readout/,其余来自 readout2/;新芯片 780–799 全部来自 readout2_recheck/。
"""
import argparse
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_readout_tables import NAMES, merged, ratio, verdict  # noqa: E402
from experiments.stress4_tables import axis_values, crossing, limit, limit_cell  # noqa: E402

READS = ["read_m7", "read_m6", "read_m5"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/readout2/compare.md")
    args = ap.parse_args(argv)
    P, Q = merged(["readout2", "readout", "eval"]), merged(["readout2_recheck"])
    two = lambda k, a, key="ref_meets": f"{limit_cell(P[k], a, key)} / {limit_cell(Q[k], a, key)}"

    def cost(k, a):
        out = []
        for X in (P[k], Q[k]):
            f, u = limit(X, a)[0], limit(X, "adcu")[0]
            out.append("—" if f is None or u is None else ("≥" if u == axis_values("adcu")[-1] else "") + str(f - u))
        return " / ".join(out) + " 位"

    p = ["# 输出头读出剩下的两项(experiments/stress4_readout2_tables.py 生成)", "",
         "上限的定法同 `tables.md`。每格两个数:芯片 100–109 / 新芯片 780–799。其余误差在 N1 值,除非注明\"只开\"。", "",
         "## 固定参考的 ADC,量程两端各留 20%", "",
         "`adcu` = 上端每次知道、下端固定;`adcf` = 上下端都固定,不留余量;`adcm` = 上下端都固定,各往外留 20%(下端是 0 时只留上端)。代价 = 比 `adcu` 多要的位数(\"≥\" = `adcu` 到了网格最低的 2 位)。", "",
         "| 线 | adcu | adcf | adcm | adcf 的代价 | adcm 的代价 | adcm 越线的位置(插值) | adcm 只开 | adcm,以自己的理想电路计 |", "|" + "---|" * 9]
    for k, name in NAMES.items():
        p.append(f"| {name} | {two(k, 'adcu')} | {two(k, 'adcf')} | {two(k, 'adcm')} | {cost(k, 'adcf')} | {cost(k, 'adcm')} | {crossing(P[k], 'adcm')} / {crossing(Q[k], 'adcm')} | "
                 f"{limit_cell(P[k], 'adcm_alone')} | {two(k, 'adcm', 'meets')} |")
    for key, title in (("ref_meets", "## 读噪声 × 留余量的固定参考 ADC(以基准计)"), ("meets", "## 同上,以自己的理想电路计(只作参考)")):
        p += ["", title, "", "和同一批芯片上理想读出(`read`)的上限差几档;\"位数不够\" = 读噪声 1% 就不过。理想读出到网格最高一档(≥10%)时,差几档是至少差几档。", "",
              "| 线 | 理想读出 | 7 位 | 6 位 | 5 位 |", "|" + "---|" * 5]
        for k, name in NAMES.items():
            p.append(f"| {name} | {two(k, 'read', key)} | " + " | ".join(f"{verdict(P[k], a, key)} / {verdict(Q[k], a, key)}" for a in READS) + " |")
    p += ["", "## 比较器树:把赢的电压传到下一级的误差", "",
          "`tree` = 只有比较器失调;`treep` = 只有传电压的误差(逐级累加);`treeq` = 两样一样大、同时有。单位同 `wta`(满量程平均值的比例)。比值 = 越线位置 / `tree` 的越线位置,三个种子的平均,方括号是按芯片重抽的 95% 区间。跑之前的估计:`treep` 的比值 0.2–0.3。", "",
          "| 线 | tree | treep | treeq | treep 只开 | treeq 只开 | treep 比值,100–109 | 780–799 | 两批合计 30 块 | treeq 比值,两批合计 | treep、treeq 上限换成 logit |", "|" + "---|" * 11]
    for k, name in NAMES.items():
        rat = [ratio(X, a, "tree", 1.0) for a, X in (("treep", [P[k]]), ("treep", [Q[k]]), ("treep", [P[k], Q[k]]), ("treeq", [P[k], Q[k]]))]
        fs = [r["wta_ref"]["fs_mean"] for r in Q[k].values()]
        lg = "、".join("—" if (v := min(limit(X, a)[0] or 0 for X in (P[k], Q[k]))) == 0 else f"{v * min(fs):.2f}–{v * max(fs):.2f}" for a in ("treep", "treeq"))
        p.append(f"| {name} | {two(k, 'tree')} | {two(k, 'treep')} | {two(k, 'treeq')} | {limit_cell(P[k], 'treep_alone')} | {limit_cell(P[k], 'treeq_alone')} | " +
                 " | ".join(f"{m:.2f} [{lo:.2f}, {hi:.2f}]" for m, lo, hi in rat) + f" | {lg} |")
    Path(args.out).write_text("\n".join(p) + "\n", encoding="utf-8")
    print("\n".join(p))


if __name__ == "__main__":
    main()
