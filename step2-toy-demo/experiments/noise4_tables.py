"""带误差微调的结果表(results/noise4/tables.md)。在 step2-toy-demo 目录执行,无参数。
掉幅一律以同一种子、4000 步、不注入误差的 4 bit 模型在理想电路上的成绩为基准(设计稿的判据),不是模型自己的理想电路。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.circuit_int4 import ACC_MARGIN_PT, RECALL_MARGIN_PT           # noqa: E402
from experiments.circuit_int4_tables import rng, table                        # noqa: E402

N4, C4 = ROOT / "results/noise4", ROOT / "results/circuit4"
COLS = ("N0", "N1_full", "N1_short", "N1_low", "PCM", "RRAM_1s", "RRAM_1d")
VARIANTS = [("4000 步,不注入", None), ("4000 步,注入 2%", "abs2"), ("8000 步,不注入", "none_8k"), ("**8000 步,注入 2%**", "abs2_8k"),
            ("8000 步,注入 3%", "abs3_8k"), ("8000 步,注入 RRAM_1s", "rram1s_8k")]


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def result(model, variant, mode="configs"):
    return load(C4 / f"{model}_int4.{mode}.json") if variant is None else load(N4 / f"circuit/{model}_{variant}.{mode}.json")


def drops(d, ref, row=None):
    """(准确率, 整句)相对 ref 的掉幅,百分点;row=None 是模型自己的理想电路。"""
    a, r = ((d["ideal"]["token_acc"], d["ideal"]["recall"]) if row is None else
            (d["rows"][row]["summary"]["acc_mean"], d["rows"][row]["summary"]["recall_mean"]))
    return 100 * (ref["token_acc"] - a), 100 * (ref["recall"] - r)


def ok(x):
    return x[0] <= ACC_MARGIN_PT and x[1] <= RECALL_MARGIN_PT


def cell(xs):
    return f"{rng([x[0] for x in xs], '.2f')} / {rng([x[1] for x in xs], '.1f')}({sum(map(ok, xs))}/{len(xs)})"


def main():
    parts = []
    ref = {m: result(m, None)["ideal"] for m in [f"BR8_s{s}" for s in range(3)] + ["TC4_s0"] + [f"T4_s{s}" for s in range(3)]}
    rows = []
    for s in range(3):
        for label, v in VARIANTS:
            d = result(f"BR8_s{s}", v)
            x = [drops(d, ref[f"BR8_s{s}"])] + [drops(d, ref[f"BR8_s{s}"], c) for c in ("N1_full",)]
            n1 = d["rows"]["N1_full"]["summary"]
            rows.append([str(s), label, f"{d['ideal']['token_acc']:.4f} / {d['ideal']['recall']:.3f}",
                         f"{n1['acc_mean']:.4f} / {n1['recall_mean']:.3f}", f"{x[1][0]:.2f} / {x[1][1]:.1f}", "是" if all(map(ok, x)) else "否"])
    parts.append("**表 1 二值 T=8 的判定**(准确率 / 整句;掉幅以基准计;判据要求理想电路与 N1_full 都过)\n\n"
                 + table(["种子", "训练", "理想电路", "N1_full", "N1_full 掉幅", "达到判据"], rows))
    rows = []
    for label, v in VARIANTS:
        ds = [(result(f"BR8_s{s}", v), ref[f"BR8_s{s}"]) for s in range(3)]
        rows.append([label] + [cell([drops(d, r, c) for d, r in ds]) for c in COLS])
    parts.append("**表 2 二值 T=8 在各配置下的掉幅**(准确率 / 整句,三个种子的范围;括号里是过判据的种子数)\n\n" + table(["训练"] + list(COLS), rows))
    rows = []
    for m, seeds, name in (("TC4", (0,), "三值 T=4"), ("T4", (0, 1, 2), "实值 T=4")):
        for label, v in VARIANTS[:2]:
            ds = [(result(f"{m}_s{s}", v), ref[f"{m}_s{s}"]) for s in seeds]
            rows.append([name, label, cell([drops(d, r) for d, r in ds])] + [cell([drops(d, r, c) for d, r in ds]) for c in ("N0", "N1_full", "PCM", "RRAM_1s")])
    parts.append("**表 3 对照模型,4000 步**(口径同表 2)\n\n" + table(["模型", "训练", "理想电路", "N0", "N1_full", "PCM", "RRAM_1s"], rows))
    ks = [result(f"BR8_s{s}", "abs2_8k", "knobs") for s in range(3)]
    rf = [ref[f"BR8_s{s}"] for s in range(3)]
    old = [result(f"BR8_s{s}", None, "knobs") for s in range(3)]
    rows = [[k, cell([drops(d, r, k) for d, r in zip(old, rf)]), cell([drops(d, r, k) for d, r in zip(ks, rf)])] for k in ks[0]["rows"]]
    parts.append("**表 4 单项逐级加大,其余理想**(口径同表 2)\n\n" + table(["误差项 = 大小", "4000 步,不注入", "8000 步,注入 2%"], rows))
    en, e0 = load(N4 / "energy.json"), load(ROOT / "results/quant4/energy.json")
    rows = [["4000 步,不注入"] + [rng([e0[f"BR8_s{s}_int4"][m]["total_nJ"] for s in range(3)], ".0f") for m in ("full", "short")]]
    for label, v in (("8000 步,不注入", "none_8k"), ("8000 步,注入 2%", "abs2_8k")):
        rows.append([label] + [rng([en[f"BR8_s{s}_{v}"][m]["total_nJ"] for s in range(3)], ".0f") for m in ("full", "short")])
    parts.append("**表 5 二值 T=8 的估算能量**(nJ/token)\n\n" + table(["训练", "满窗", "满窗 + 短读窗"], rows))
    text = "\n\n".join(parts) + "\n"
    (N4 / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
