"""赢者通吃输出头和两种满量程的 ADC 并排(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-21 补充)。

    .venv/bin/python experiments/stress4_wta_tables.py [--wta results/stress/wta] [--eval results/stress/eval]
        [--recheck results/stress/wta_recheck] [--out results/stress/wta/compare.md]

上限的定法同 stress4_tables.py(以基准计,三个种子都过的最后一档)。赢者通吃的失调以该模型理想电路上 ADC 的平均满量程为单位(wta_ref.fs_mean);
另外换算成以最大 logit 的平均为单位(wta_ref.top1_mean)和 logit 的绝对值,只是换算(种子间范围)。
"""
import argparse
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_tables import crossing, limit, limit_cell, load  # noqa: E402

LSB = {b: 1 / (2 ** (b - 1) - 1) for b in (3, 4, 5, 6, 7, 8)}


def rng(z, fmt):
    lo, hi = fmt.format(min(z)), fmt.format(max(z))
    return lo if lo == hi else f"{lo}–{hi}"


def converted(seeds, axis):
    """赢者通吃的上限换算:(以最大 logit 的平均为单位的 %, logit 的绝对值),种子间范围。"""
    lim, complete, _ = limit(seeds, axis)
    if lim is None or not complete:
        return "—", "—"
    refs = [r["wta_ref"] for r in seeds.values()]
    return (rng([100 * lim * x["fs_mean"] / x["top1_mean"] for x in refs], "{:.1f}") + "%",
            rng([lim * x["fs_mean"] for x in refs], "{:.2f}"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wta", default="results/stress/wta")
    ap.add_argument("--eval", default="results/stress/eval")
    ap.add_argument("--recheck", default="results/stress/wta_recheck")
    ap.add_argument("--out", default="results/stress/wta/compare.md")
    args = ap.parse_args(argv)
    W, E = load(args.wta), load(args.eval)
    R = load(args.recheck) if Path(args.recheck).exists() else {}
    keys = sorted(W)
    head = ("| 线 | ADC 平均满量程 | 最大 logit 的平均 | ADC(N1) | ADC 只开 | 取最大 logit 的 ADC(N1) | 只开 | 赢者通吃失调(N1) | 只开 | 越线(N1,插值) "
            "| 以最大 logit 的平均计(N1) | logit 绝对值(N1) | 以自己的理想电路计(N1) | 复核 800–819(N1) | 复核只开 |")
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for k in keys:
        s = W[k]
        refs = [r["wta_ref"] for r in s.values() if "wta_ref" in r]
        fs = rng([x["fs_mean"] for x in refs], "{:.1f}") if refs else "—"
        top = rng([x["top1_mean"] for x in refs], "{:.2f}") if refs else "—"
        e = E.get(k, {})
        top_pct, logit = converted(s, "wta")
        rows.append(f"| {k} | {fs} | {top} | {limit_cell(e, 'adc') if e else '—'} | {limit_cell(e, 'adc_alone') if e else '—'} | "
                    f"{limit_cell(s, 'adct')} | {limit_cell(s, 'adct_alone')} | {limit_cell(s, 'wta')} | {limit_cell(s, 'wta_alone')} | "
                    f"{crossing(s, 'wta')} | {top_pct} | {logit} | {limit_cell(s, 'wta', key='meets')} | "
                    f"{limit_cell(R[k], 'wta') if k in R else '—'} | {limit_cell(R[k], 'wta_alone') if k in R else '—'} |")
    lsb = ",".join(f"{b} 位 {100 * v:.2f}%" for b, v in sorted(LSB.items(), reverse=True))
    sd = ",".join(f"{b} 位 {100 * v / 12 ** 0.5:.2f}%" for b, v in sorted(LSB.items(), reverse=True))
    parts = ["# 赢者通吃输出头和两种满量程的 ADC(experiments/stress4_wta_tables.py 生成)", "",
             "上限 = 三个种子都过判据(以基准计)的最后一档,且之前的档都过;\"<x\" = 第一档就不过;\"≥x\" = 网格最高一档也过;\"—\" = 没跑。"
             "\"N1\" = 其余误差在 N1_full 的值,\"只开\" = 其余误差全关。芯片 100–109,复核 800–819(20 块)。", "",
             "赢者通吃的失调(静态,每块芯片、每一列固定的高斯标准差)以该模型理想电路上 ADC 的平均满量程(每次读出最大绝对值的平均)为单位;"
             "\"以最大 logit 的平均计\"和\"logit 绝对值\"两列是同一个上限换算过去的(种子间范围),不是另外判的。", "",
             f"同一单位下 b 位 ADC 一个台阶(平均):{lsb};四舍五入误差的标准差(台阶 / √12):{sd}。", "",
             "ADC 两列来自 `results/stress/eval`(满量程 = 每次读出的最大绝对值);取最大 logit 的 ADC 在最大的 logit ≤ 0 时仍取最大绝对值。", "",
             *rows, ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
