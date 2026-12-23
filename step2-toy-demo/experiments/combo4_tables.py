"""组合的表(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-19 补充"组合"):
每条 4 倍训练 / 加宽 / 三值的线,不加器件和加 2 对器件(pairs2)的上限并排,和 2 对器件在 8000 步模型上的提高比。

    .venv/bin/python experiments/combo4_tables.py [--out results/stress/combo.md]

"叠加"按设计:组合的提高(上限的差,编程误差以百分点计,所有误差一起放大以倍数计)和 2 对器件在 8000 步模型上的提高(同一批芯片)比,
一样多或更多 = 相加,少一些 = 部分相加,没有 = 不相加;"≥" 的格子提高只是下界。
"""
import argparse
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_tables import PCT, axis_values, crossing, limit, limit_cell, load  # noqa: E402

REF = "BR8_8k_abs2"
LINES = [("BR8W_abs2x4", "加宽 d = 256,训练 4 倍,注入 2%"), ("BR8_abs3x4", "二值 T = 8,训练 4 倍,注入 3%"),
         ("BR8_abs4x4", "二值 T = 8,训练 4 倍,注入 4%"), ("TC4_abs2x4", "三值 T = 4,训练 4 倍,注入 2%"),
         ("TC4W_abs2x4", "三值 T = 4 加宽 d = 256,训练 4 倍,注入 2%"),          # 三值加宽:2026-12-19 17:04 PT 补充
         ("BR8W_abs3x4", "加宽 d = 256,训练 4 倍,注入 3%"), ("BR8W_abs4x4", "加宽 d = 256,训练 4 倍,注入 4%"),          # 加宽注入 3%、4%:2026-12-22 01:20 PT 补充
         ("TC4W_abs3x4", "三值 T = 4 加宽 d = 256,训练 4 倍,注入 3%"), ("TC4W_abs4x4", "三值 T = 4 加宽 d = 256,训练 4 倍,注入 4%"),
         ("BR8W_abs6x4", "加宽 d = 256,训练 4 倍,注入 6%"), ("TC4W_abs6x4", "三值 T = 4 加宽 d = 256,训练 4 倍,注入 6%"),          # 2026-12-22 14:10 PT 补充
         ("TC4W_abs4r5x4", "三值 T = 4 加宽 d = 256,训练 4 倍,注入 4% + 读噪声 5%"), ("TC4W_abs6r5x4", "三值 T = 4 加宽 d = 256,训练 4 倍,注入 6% + 读噪声 5%")]
SETS = [("results/stress/eval", "报告用芯片 100–109", ["prog", "prog_alone", "all", "pcm", "rram1s", "rram1d", "stuck", "stuck_alone"]),
        ("results/stress/recheck", "复核芯片 600–619", ["prog", "prog_alone", "all", "rram1d"])]
VERDICT = ["prog", "prog_alone", "all"]          # 设计里判"叠加"的三列


def lim(seeds, axis):
    """-> (数值或 None, 是不是网格最高一档也过, 是否跑完)。"""
    v, complete, _ = limit(seeds, axis)
    return v, complete and v == axis_values(axis)[-1], complete


def gain(base, combo, axis):
    """-> (提高, 是不是下界);提高以百分点(PCT 轴)或倍数计。"""
    (b, btop, bdone), (c, ctop, cdone) = base, combo
    if not (bdone and cdone):
        return "…", False                          # 还没跑完
    if btop and ctop:
        return "?", False                          # 两边都到网格最高一档:提高不知道
    if b is None or c is None:
        return None, False                         # 有一边第一档就不过:算不出
    k = 100 if axis.removesuffix("_alone") in PCT else 1
    return round(k * (c - b), 4), ctop


def gtxt(g, axis):
    v, lower = g
    if v is None or v in ("…", "?"):
        return {None: "—", "…": "…", "?": "不知道(两边都到网格最高一档)"}[v]
    u = " 个百分点" if axis.removesuffix("_alone") in PCT else " 倍"
    return ("≥" if lower else "") + (f"+{v:g}" if v > 0 else f"{v:g}") + u


def verdict(g, ref_g):
    v, lower = g
    r, _ = ref_g
    if v == "…" or r == "…":
        return "…"
    if v == "?" or r == "?":
        return "不知道"
    if v is None or r is None:
        return "—"
    if v >= r - 1e-9:
        return "相加" + ("(至少)" if lower else "")
    if v > 1e-9:
        return "部分相加" + ("(至少这么多)" if lower else "")
    return "不相加"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/combo.md")
    args = ap.parse_args(argv)
    parts = ["# 组合:4 倍训练 / 加宽 / 三值 + 每个权重 2 对器件(experiments/combo4_tables.py 生成)", "",
             "每格是三个种子都过判据(以基准计)的最后一档,之前的档也都过;\"→\" 左边不加器件,右边每个权重 2 对器件;\"≥\" = 网格最高一档也过;"
             "\"<x\" = 第一档就不过;\"—\" = 没跑。所有误差一起放大的网格到 3 倍,编程误差到 10%,RRAM 1 天曲线到 1 倍(曲线本身)。", ""]
    for d, title, axes in SETS:
        lines = load(d)
        missing = [k for k, _ in LINES + [(REF, "")] if k not in lines or f"{k}.pairs2" not in lines]
        if missing:
            parts += [f"({title}:缺 {', '.join(missing)} 或它的 pairs2)", ""]
        parts += [f"## {title}:上限,不加器件 → 2 对器件", "", "| 线 | " + " | ".join(axes) + " |", "|" + "---|" * (1 + len(axes))]
        for k, label in [(REF, "现在最好的:二值 T = 8,8000 步,注入 2%(参照)")] + LINES:
            if k not in lines or f"{k}.pairs2" not in lines:
                continue
            a, b = lines[k], lines[f"{k}.pairs2"]
            parts.append(f"| {label} | " + " | ".join(f"{limit_cell(a, x)} → {limit_cell(b, x)}" for x in axes) + " |")
        parts += ["", f"## {title}:2 对器件带来的提高,和 8000 步模型上的比", "",
                  "| 线 | " + " | ".join(VERDICT) + " |", "|" + "---|" * (1 + len(VERDICT))]
        if REF in lines and f"{REF}.pairs2" in lines:
            ref_g = {x: gain(lim(lines[REF], x), lim(lines[f"{REF}.pairs2"], x), x) for x in VERDICT}
            parts.append("| 参照:8000 步模型 | " + " | ".join(gtxt(ref_g[x], x) for x in VERDICT) + " |")
            for k, label in LINES:
                if k not in lines or f"{k}.pairs2" not in lines:
                    continue
                g = {x: gain(lim(lines[k], x), lim(lines[f"{k}.pairs2"], x), x) for x in VERDICT}
                parts.append(f"| {label} | " + " | ".join(f"{gtxt(g[x], x)}:{verdict(g[x], ref_g[x])}" for x in VERDICT) + " |")
        parts += ["", f"## {title}:越过判据的位置(插值,种子间最先越过的;只作参考)", "",
                  "| 线 | " + " | ".join(VERDICT) + " |", "|" + "---|" * (1 + len(VERDICT))]
        for k, label in [(REF, "参照:8000 步模型")] + LINES:
            if k not in lines or f"{k}.pairs2" not in lines:
                continue
            parts.append(f"| {label} | " + " | ".join(f"{crossing(lines[k], x)} → {crossing(lines[f'{k}.pairs2'], x)}" for x in VERDICT) + " |")
        parts.append("")
    Path(args.out).write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
