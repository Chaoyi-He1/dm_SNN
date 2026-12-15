"""参数 4 bit 量化的结果表。每行一个起点(C 检查点),并排列出:起点(浮点)、直接量化、int4 微调、同步数浮点对照。

在 step2-toy-demo 目录执行:
    .venv/bin/python experiments/quant4_tables.py --runs results/quant4/BR8_s0,results/quant4/BR8_s1 --beam results/quant4/beam/a.json \
        --save results/quant4/tables.json
--runs 给的是不带后缀的前缀:<前缀>_int4 是量化微调,<前缀>_float 是同步数的浮点对照(没有对照就不给判定)。
判据(设计稿):与同一种子、同步数的浮点对照比,token 准确率低不超过 0.5 个百分点、整句贪心背对率低不超过 2 个百分点,
且 demo 5/5、最后 10 次评估至少 5 次 5/5。
"""
import argparse
import json
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
ACC_MARGIN_PT = 0.5
RECALL_MARGIN_PT = 2.0
MIN_LAST10 = 5
DASH = "—"


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def last10_exact(history, n_demo=5):
    return sum(h["n_exact"] == n_demo for h in history[-10:])


def beam_index(paths):
    """beam_eval 的结果 -> {规范化的模型路径: {K: 整句背对率}}(alpha = 0)。"""
    out = {}
    for p in paths:
        for rec in load_json(p)["models"].values():
            dst = out.setdefault(os.path.normpath(rec["path"]), {})
            dst.update({r["K"]: r["unique_exact"] for r in rec["runs"] if r["alpha"] == 0.0})
    return out


def read_row(prefix, beams):
    """一个起点的全部数字;缺的运行对应的字段为 None。差值单位是百分点。"""
    prefix = Path(prefix)
    q, f = load_json(f"{prefix}_int4/result.json"), load_json(f"{prefix}_float/result.json")
    if q is None:
        raise FileNotFoundError(f"{prefix}_int4/result.json")
    a = q["args"]
    beam = lambda path: beams.get(os.path.normpath(str(path)), {})
    acc = q["final"]["token_acc"]
    row = dict(name=prefix.name, init=a["init"], residual=a.get("residual") or "real", levels=a["levels"], seed=a["seed"],
               lr=a["lr"], steps=a["steps"], start_acc=q["start"]["token_acc"], ptq_acc=q["ptq"]["token_acc"], int4_acc=acc,
               int4_ppl=q["final"]["ppl"], n_exact=q["final"]["n_exact"], last10=last10_exact(q["history"]),
               float_acc=None if f is None else f["final"]["token_acc"],
               float_last10=None if f is None else last10_exact(f["history"]),
               recall_start=beam(a["init"]), recall_int4=beam(f"{prefix}_int4/model.pt"), recall_float=beam(f"{prefix}_float/model.pt"),
               check=load_json(f"{prefix}_int4/check.json"))
    row["vs_start_pt"] = round(100 * (acc - row["start_acc"]), 2)
    row["vs_float_pt"] = None if f is None else round(100 * (acc - row["float_acc"]), 2)
    rq, rf = row["recall_int4"].get(1), row["recall_float"].get(1)
    row["recall_vs_float_pt"] = None if rq is None or rf is None else round(100 * (rq - rf), 2)
    row["meets"] = meets(row)
    return row


def meets(row):
    """True / False;缺浮点对照或整句背对率时为 None。"""
    if row["vs_float_pt"] is None or row["recall_vs_float_pt"] is None:
        return None
    return (row["vs_float_pt"] >= -ACC_MARGIN_PT and row["recall_vs_float_pt"] >= -RECALL_MARGIN_PT
            and row["n_exact"] == 5 and row["last10"] >= MIN_LAST10)


HEADERS = ("模型", "种子", "起点(浮点)", "直接量化", "**4 bit 微调**", "浮点对照(同步数)", "4 bit 比对照", "demo", "最后 10 次 5/5",
           "整句贪心:起点 / 4 bit / 对照", "整句比对照", "整句 K=4:起点 / 4 bit / 对照", "每 token 脉冲:起点 / 4 bit", "达到判据")


def fmt_row(r):
    n = lambda x, s=".3f": DASH if x is None else format(x, s)
    tri = lambda k: " / ".join(n(r[c].get(k)) for c in ("recall_start", "recall_int4", "recall_float"))
    kind = {"binary": "二值", "ternary": "三值", "real": "实值"}[r["residual"]]
    sp = (r["check"] or {}).get("spikes") or {}
    return [f"{kind} T={r['levels']}", str(r["seed"]), n(r["start_acc"], ".4f"), n(r["ptq_acc"]), f"**{n(r['int4_acc'], '.4f')}**",
            n(r["float_acc"], ".4f"), n(r["vs_float_pt"], "+.2f"), f"{r['n_exact']}/5", str(r["last10"]),
            tri(1), n(r["recall_vs_float_pt"], "+.1f"), tri(4), f"{n(sp.get('start'), '.0f')} / {n(sp.get('int4'), '.0f')}",
            {True: "是", False: "否", None: DASH}[r["meets"]]]


def render(rows):
    lines = ["| " + " | ".join(HEADERS) + " |", "|" + "---|" * len(HEADERS)]
    return "\n".join(lines + ["| " + " | ".join(fmt_row(r)) + " |" for r in rows])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--beam", default="")
    ap.add_argument("--save", default="results/quant4/tables.json")
    args = ap.parse_args(argv)
    os.chdir(STEP2)
    beams = beam_index([x for x in args.beam.split(",") if x])
    rows = [read_row(p, beams) for p in args.runs.split(",")]
    text = render(rows)
    print(text)
    if args.save:
        Path(args.save).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        Path(args.save).with_suffix(".md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
