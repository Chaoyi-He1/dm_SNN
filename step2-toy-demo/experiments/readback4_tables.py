"""逐芯片读回再微调的表(设计 docs/superpowers/specs/2026-12-19-readback-4bit-design.md)。

    .venv/bin/python experiments/readback4_tables.py --root results/readback/pilot --pilot
    .venv/bin/python experiments/readback4_tables.py --root results/readback/eval --stress results/stress/eval

读 --root/<tag>/meta.json 与 --root/<tag>/<点>/chip<c>.json。掉幅都以基准计(meta 的 ref_ideal),芯片平均;
过 = token 准确率掉 ≤ 0.5 且整句背对率掉 ≤ 2 个百分点。
正式表:tag = <线>_s<种子>(与压力测试的结果文件同名);--stress 给出时核对"不微调"那次评估与压力测试同一芯片的结果逐项相同,
并列出压力测试原来的上限。上限 = 三个种子都过的最后一档,且从原上限那一档起各档都过(原上限以下的档没跑,当作照旧过)。
"""
import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP2))

from experiments.stress4 import AXES                                          # noqa: E402

ACC_PT, RECALL_PT = 0.5, 2.0
LABELS = {"none": "不微调", "after_emb": "嵌入表后", "after_blocks.0": "第 1 块后", "final": "最终"}


def load(root):
    """{tag: dict(meta=..., points={点: {芯片: 结果}})}"""
    out = {}
    for meta in sorted(Path(root).glob("*/meta.json")):
        tag = meta.parent.name
        pts = {}
        for f in sorted(meta.parent.glob("*/chip*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            pts.setdefault(f.parent.name, {})[r["chip"]] = r
        out[tag] = dict(meta=json.loads(meta.read_text(encoding="utf-8")), points=pts)
    return out


def summary(chips, label, ref):
    ev = [c["evals"][label] for c in chips.values() if label in c["evals"]]
    if not ev:
        return None
    acc, rec = st.mean(e["token_acc"] for e in ev), st.mean(e["recall"] for e in ev)
    da, dr = 100 * (ref["token_acc"] - acc), 100 * (ref["recall"] - rec)
    return dict(n=len(ev), acc=acc, recall=rec, acc_drop=da, recall_drop=dr, meets=da <= ACC_PT and dr <= RECALL_PT,
                recall_min=min(e["recall"] for e in ev))


def cell(s):
    if s is None:
        return "—"
    return f"{s['acc_drop']:.2f} / {s['recall_drop']:.2f} {'过' if s['meets'] else '不过'}"


def ft_minutes(chips):
    return st.mean(sum(f["seconds"] for f in c["ft"]) for c in chips.values()) / 60


def point_value(p):
    return float(p.split("=")[1])


def pilot_table(data):
    lines = ["# 逐芯片读回再微调:试跑(芯片 200–203,二值 T = 8 种子 0、8000 步注入 2%)", "",
             "格子:以基准计的 token 准确率掉 / 整句背对率掉(百分点),芯片平均;过 = ≤ 0.5 且 ≤ 2。"
             "\"嵌入表后\"\"第 1 块后\"是那一段微调完、后面的段按当时的码编程时的芯片;\"最终\"是输出头也编程之后。", "",
             "| 设置 | 点 | 芯片数 | 不微调 | 嵌入表后 | 第 1 块后 | 最终 | 每块芯片微调(分钟) |", "|---|---|---|---|---|---|---|---|"]
    for tag, d in data.items():
        ref = d["meta"]["ref_ideal"]
        for p in sorted(d["points"], key=point_value):
            ch = d["points"][p]
            row = [tag, p, str(len(ch))] + [cell(summary(ch, k, ref)) for k in LABELS] + [f"{ft_minutes(ch):.1f}"]
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "每块芯片的整句背对率(最终 / 不微调):", ""]
    for tag, d in data.items():
        for p in sorted(d["points"], key=point_value):
            ch = d["points"][p]
            lines.append(f"- {tag} {p}: " + ", ".join(f"{c}: {r['evals']['final']['recall']:.4f} / {r['evals']['none']['recall']:.4f}"
                                                     for c, r in sorted(ch.items())))
    return "\n".join(lines) + "\n"


def split_tag(tag):
    m = re.fullmatch(r"(.+?)_s(\d+)_(.+)", tag)
    return (f"{m.group(1)}_{m.group(3)}", int(m.group(2))) if m else (tag, 0)


def stress_check(data, stress_dir):
    """"不微调"那次评估与压力测试同一芯片的结果逐项相同吗。返回 (核对的个数, 不同的列表)。"""
    n, bad = 0, []
    for tag, d in data.items():
        f = Path(stress_dir) / f"{tag}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        for p, ch in d["points"].items():
            row = s["rows"].get(p)
            if row is None:
                continue
            for c, r in ch.items():
                i = c - s["chip_seed"]
                if 0 <= i < len(row["chips"]):
                    n += 1
                    if row["chips"][i] != r["evals"]["none"]:
                        bad.append(f"{tag} {p} 芯片 {c}")
    return n, bad


def stress_limit(stress_dir, line, seeds):
    """压力测试里这条线 prog 轴的上限(三个种子都过的最后一档,前面各档都过)。"""
    files = [Path(stress_dir) / f"{line.replace('_', f'_s{s}_', 1)}.json" for s in seeds]
    if not all(f.exists() for f in files):
        return None
    rows = [json.loads(f.read_text(encoding="utf-8"))["rows"] for f in files]
    best = None
    for v in AXES["prog"][0]:
        key = f"prog={v}"
        if not all(key in r for r in rows):
            break
        if not all(r[key]["summary"]["ref_meets"] for r in rows):
            break
        best = v
    return best


def formal_tables(data, stress_dir):
    lines_ = {}
    for tag, d in data.items():
        line, seed = split_tag(tag)
        lines_.setdefault(line, {})[seed] = d
    out = ["# 逐芯片读回再微调:正式结果(芯片 100–109)", "",
           "格子:以基准计的 token 准确率掉 / 整句背对率掉(百分点),10 块芯片平均;过 = ≤ 0.5 且 ≤ 2。"
           "\"不微调\"是同一批芯片、同一模型不读回(就是压力测试的数)。", ""]
    if stress_dir:
        n, bad = stress_check(data, stress_dir)
        out += [f"核对:\"不微调\"的评估与压力测试同一芯片的结果逐项相同 {n - len(bad)}/{n}" + (f",不同的:{bad}" if bad else "") + "。", ""]
    out += ["## 上限(编程误差,其余误差 N1_full)", "", "| 线 | 种子 | 原上限 | 读回微调后的上限 | 跑了的档 |", "|---|---|---|---|---|"]
    detail = []
    for line, seeds in sorted(lines_.items()):
        old = stress_limit(stress_dir, line, sorted(seeds)) if stress_dir else None
        pts = sorted({p for d in seeds.values() for p in d["points"]}, key=point_value)
        best, failed, note = None, False, ""
        for p in pts:
            sums = [summary(d["points"].get(p, {}), "final", d["meta"]["ref_ideal"]) for d in seeds.values()]
            complete = all(s is not None and s["n"] == 10 for s in sums)
            if not complete:
                note = f"(从 {p} 起没跑完)"
                break
            if all(s["meets"] for s in sums) and not failed:
                best = p
            else:
                failed = True
        top = point_value(pts[-1]) if pts else None
        lim = "—" if best is None else (f"≥ {point_value(best):.1%}" if best == pts[-1] and not note else f"{point_value(best):.1%}")
        out.append(f"| {line} | {','.join(map(str, sorted(seeds)))} | {'—' if old is None else f'{old:.1%}'} | {lim}{note} | "
                   f"{', '.join(f'{point_value(p):.1%}' for p in pts)} |")
        detail += [f"### {line}", "", "| 点 | " + " | ".join(f"种子 {s} 最终" for s in sorted(seeds)) + " | "
                   + " | ".join(f"种子 {s} 不微调" for s in sorted(seeds)) + " | 微调(分钟/芯片) |",
                   "|---|" + "---|" * (2 * len(seeds) + 1)]
        for p in pts:
            fin = [cell(summary(seeds[s]["points"].get(p, {}), "final", seeds[s]["meta"]["ref_ideal"])) for s in sorted(seeds)]
            non = [cell(summary(seeds[s]["points"].get(p, {}), "none", seeds[s]["meta"]["ref_ideal"])) for s in sorted(seeds)]
            mins = [ft_minutes(seeds[s]["points"][p]) for s in sorted(seeds) if seeds[s]["points"].get(p)]
            detail.append(f"| {point_value(p):.1%} | " + " | ".join(fin + non) + f" | {st.mean(mins):.1f} |")
        detail.append("")
    return "\n".join(out + ["", "## 每条线逐档", ""] + detail) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None, help="默认 <root>/tables.md")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--stress", default=None, help="压力测试的结果目录(results/stress/eval),用来核对和取原上限")
    args = ap.parse_args(argv)
    data = load(STEP2 / args.root)
    text = pilot_table(data) if args.pilot else formal_tables(data, args.stress and STEP2 / args.stress)
    out = Path(args.out) if args.out else STEP2 / args.root / "tables.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
