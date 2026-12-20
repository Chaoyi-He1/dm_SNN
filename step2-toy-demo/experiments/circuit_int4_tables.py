"""results/circuit4/*.json → 几张 markdown 表(results/circuit4/tables.md)。在 step2-toy-demo 目录执行,无参数。"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, ENERGY = ROOT / "results/circuit4", ROOT / "results/quant4/energy.json"
MODELS = [("二值 T=8", "BR8", (0, 1, 2)), ("三值 T=4", "TC4", (0,)), ("实值 T=4", "T4", (0, 1, 2)), ("二值 T=4", "BR4", (0, 1, 2)),
          ("实值 T=2", "T2", (0, 1, 2))]


def load(name):
    p = OUT / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rng(xs, f):
    """最小到最大;四舍五入后相同就只写一个。"""
    a, b = f"{min(xs) + 0.0:{f}}", f"{max(xs) + 0.0:{f}}"
    a, b = ("0" + a[2:] if a.startswith("-0") and float(a) == 0 else a), ("0" + b[2:] if b.startswith("-0") and float(b) == 0 else b)
    return a if a == b else f"{a} 到 {b}"


def cell(ds, row):
    s = [d["rows"][row]["summary"] for d in ds]
    return (f"{rng([x['acc_drop_pt'] for x in s], '.2f')} / {rng([x['recall_drop_pt'] for x in s], '.1f')}"
            f"({sum(x['meets'] for x in s)}/{len(s)})")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def main():
    en = json.loads(ENERGY.read_text(encoding="utf-8"))
    parts = []
    cols = ["N0", "N1_full", "N1_short", "N1_low", "N1_low_rel", "PCM", "RRAM_1s", "RRAM_1d"]
    rows = []
    for label, key, seeds in MODELS:
        ds = [load(f"{key}_s{s}_int4.configs") for s in seeds]
        rows.append([f"{label}({len(seeds)})"] + [cell(ds, c) for c in cols])
    parts.append("**表 1 各配置的掉幅**(准确率 / 整句,百分点;括号里是达到判据的种子数)\n\n" + table(["4 bit 模型(种子数)"] + cols, rows))

    rows = []
    for label, key, seeds in MODELS:
        e = [en[f"{key}_s{s}_int4"] for s in seeds]
        rows.append([label] + [rng([x[m]["total_nJ"] for x in e], ".0f") for m in ("full", "short", "low")])
    parts.append("**表 2 三种读法的估算能量**(nJ/token)\n\n" + table(["4 bit 模型", "满窗 full", "满窗 + 短读窗 short", "低 7 级 low"], rows))

    rows = []
    for label, key, seeds in [("二值 T=8", "BR8", (0, 1, 2)), ("三值 T=4", "TC4", (0,)), ("实值 T=4", "T4", (0,))]:
        for kind, pat in (("浮点,满量程 max|W|", "{}_s{}_float.configs"), ("浮点,裁剪量程", "{}_s{}_float_clip.configs"), ("4 bit", "{}_s{}_int4.configs")):
            ds = [load(pat.format(key, s)) for s in seeds]
            rows.append([label, kind, cell(ds, "N0"), cell(ds, "N1_full")])
    d = load("BR8_s0_pair16.configs")
    rows.append(["二值 T=8(种子 0)", "16 级微调", cell([d], "N0"), cell([d], "N1_full")])
    parts.append("**表 3 权重量程的作用**(掉幅,口径同表 1)\n\n" + table(["模型", "权重", "N0", "N1_full"], rows))

    for base in ("N1_full", "N1_low"):
        on, off = ([load(f"BR8_s{s}_int4.{m}.{base}") for s in range(3)] for m in ("only", "without"))
        names = [k[2:] for k in on[0]["rows"]]
        rows = [["全部", cell(off, "全部"), DASH]] + [[n, cell(on, f"只有{n}"), cell(off, f"去掉{n}")] for n in names]
        parts.append(f"**表 4 误差来源,二值 T=8,{base}**(掉幅,口径同表 1)\n\n" + table(["误差项", "只有这一项", "只去掉这一项"], rows))

    ds = [load(f"BR8_s{s}_int4.knobs") for s in range(3)]
    parts.append("**表 5 单项逐级加大,其余理想,二值 T=8**(掉幅,口径同表 1)\n\n"
                 + table(["误差项 = 大小", "掉幅"], [[k, cell(ds, k)] for k in ds[0]["rows"]]))
    text = "\n\n".join(parts) + "\n"
    (OUT / "tables.md").write_text(text, encoding="utf-8")
    print(text)


DASH = "—"
if __name__ == "__main__":
    sys.exit(main())
