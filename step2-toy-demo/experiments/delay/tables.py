"""延迟的结果表:每条线在每条轴上的上限(设计 2026-12-29-delay-design.md 的规则)。

    .venv/bin/python experiments/delay/tables.py [--root results/delay] [--out results/delay/tables.md]

上限:从最松的一档往严走,三个种子都过(以基准计)、并且更松的档也都过的最后一档;芯片 100–109 和复核的 1300–1319 取差的。第一档就不过写"不过",走到头还过写 "≥" / "≤"。
"…" = 还没跑完。括号里是两批芯片各自的(一样时不写)。
"""
import argparse
import json
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.stress4_tables import axis_values, limit, load, ran      # noqa: E402

LINES = {"TC4W_abs4r5x4": "三值加宽 T=4,注入 4% + 读噪声 5%(推荐)", "TC4W_abs6r5x4": "三值加宽 T=4,注入 6% + 读噪声 5%", "TC4W_abs2x4": "三值加宽 T=4,注入 2%",
         "TC4_abs2x4": "三值 T=4,注入 2%", "BR8W_abs2x4": "二值加宽 T=8,注入 2%", "BR8_8k_abs2": "二值 T=8,注入 2%(最早过关的)"}
PART = lambda v: f"{v:g}"
PCT = lambda v: f"{100 * v:g}%"
TABLES = [
    ("位线到膜电容的时间常数(以读窗为 1)", PART, [("late", "读完马上比较"), ("latx", "神经元里晚到的也丢掉"), ("lateg", "停 1 个读窗再比较"), ("late4", "嵌入表的比较器阈值不调"), ("late1", "嵌入表也只用 1 个普通读窗")]),
    ("脉冲宽度的误差(以读窗为 1)", PART, [("wid_lo", "都短"), ("wid_hi", "都长"), ("wid_r", "每行随机"), ("wid1_lo", "都短,嵌入表 1 个窗"), ("wid1_r", "每行随机,嵌入表 1 个窗")]),
    ("每条位线(64 行)的电流上限(mA)", PART, [("imax", "至少要")]),
    ("比较和减阈值", PCT, [("cmpn", "每次比较的随机噪声"), ("rst", "每次少减")]),
    ("泄漏窗的误差(以 RC 为 1)", PCT, [("leakn_hi", "神经元,长"), ("leakn_lo", "神经元,短"), ("leakm_hi", "记忆表,长"), ("leakm_lo", "记忆表,短")]),
    ("最短读窗(ns),膜电容跟着读窗缩", PART, [("tw_slow", "省电的放大器"), ("tw_mid", "快的放大器"), ("tw_fast", "文献里的运放")]),
    ("最短读窗(ns),膜电容固定在 100 ns 那么大", PART, [("twf_slow", "省电的放大器"), ("twf_mid", "快的放大器"), ("twf_fast", "文献里的运放")]),
]


def both(ev, re, line, axis):
    """-> (合起来的上限的位置或 None = 第一档就不过, 两批各自的上限, 是否跑完)。"""
    vals, got, done = axis_values(axis), [], True
    for d in (ev, re):
        if line not in d or len(d[line]) < 3 or not ran(d[line], axis):
            got.append("…")
            done = False
            continue
        lim, complete, _ = limit(d[line], axis)
        got.append("…" if lim is None and not complete else lim)
        done &= complete
    pos = [-1 if g is None else vals.index(g) for g in got if g != "…"]
    return (min(pos) if pos else None), got, done


def cell(ev, re, line, axis, fmt):
    vals = axis_values(axis)
    pos, got, done = both(ev, re, line, axis)
    if pos is None:
        return "…"
    down = vals[0] > vals[-1]
    txt = "不过" if pos < 0 else ("≤ " if down else "≥ ") * (pos == len(vals) - 1) + fmt(vals[pos])
    if len({str(g) for g in got}) > 1:
        txt += "(" + " / ".join("…" if g == "…" else "不过" if g is None else fmt(g) for g in got) + ")"
    return txt + ("" if done else "…")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="results/delay")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ev, re = (load(Path(args.root) / d) for d in ("eval", "recheck"))
    out, data = [], {}
    for title, fmt, axes in TABLES:
        out += [f"### {title}", "", "| 模型 | " + " | ".join(n for _, n in axes) + " |", "|" + "---|" * (len(axes) + 1)]
        for line, name in LINES.items():
            out.append(f"| {name} | " + " | ".join(cell(ev, re, line, a, fmt) for a, _ in axes) + " |")
            for a, _ in axes:
                pos, got, done = both(ev, re, line, a)
                data.setdefault(line, {})[a] = dict(limit=None if pos is None or pos < 0 else axis_values(a)[pos], batches=got, done=done)
        out.append("")
    print("\n".join(out))
    if args.out:
        Path(args.out).write_text("\n".join(out), encoding="utf-8")
        Path(args.out).with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
