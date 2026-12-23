"""漂移和温度:每个权重 1 对和 2 对器件比,以及 HERMES 的几种算法(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-23 13:10 PT 补充)。

    .venv/bin/python experiments/stress4_pairs_aging_tables.py [--out results/stress/aging4/compare.md]

1 对器件的数取自 aging/、aging2/、aging3/(和它们的 _recheck),2 对和 HERMES 新加的轴取自 aging4/、aging4_rram/(和 _recheck)。
"""
import argparse
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_aging_tables import cell as limit_txt, star                                     # noqa: E402
from experiments.stress4_tables import axis_values, crossing, fmt, limit, limit_cell, load, point, ran   # noqa: E402

S = Path("results/stress")
NAMES = {"TC4W_abs4r5x4": "三值加宽,注入 4% + 读噪声 5%(推荐)", "TC4W_abs6x4": "三值加宽,注入 6%", "TC4W_abs2r5x4": "三值加宽,注入 2% + 读噪声 5%", "TC4W_abs2x4": "三值加宽,注入 2%",
         "BR8W_abs6x4": "二值加宽,注入 6%", "BR8W_abs2x4": "二值加宽,注入 2%", "TC4_abs2r5x4": "三值,注入 2% + 读噪声 5%", "TC4_abs2x4": "三值,注入 2%", "BR8_8k_abs2": "现在最好的:二值 T = 8"}
PAIRED = ("TC4W_abs4r5x4", "BR8W_abs6x4", "TC4_abs2r5x4", "TC4_abs2x4", "BR8_8k_abs2")
PCM = [("pcmfa", "90 nm PCM,刚测过增益"), ("pcmi20", "增益用到 2t"), ("pcmi15", "用到 1.5t"), ("pcmi12", "用到 1.2t"), ("hermf", "HERMES,不算放大"), ("hermfa", "HERMES,算上放大"), ("hermi20", "HERMES,增益用到 2t")]
HERM = [("hermf", "一个器件,不算放大"), ("hermfa", "一个器件,算上放大"), ("hermi20", "一个器件,增益用到 2t")]
RRAM = [("cmo", "RRAM 漂移,按原样"), ("cmoz", "G_off 的不整体移"), ("cmop", "这种器件自己的编程误差"), ("rtmp", "RRAM 升温"), ("rtmpb", "第二张图的系数"), ("rtmpx", "G_off 的每 K 涨 3%"),
        ("rtmpr", "RRAM 升温,重测增益"), ("rtmprb", "重测,第二张图"), ("rtmprx", "重测,G_off 的涨 3%"), ("ptmp", "PCM 升温"), ("ptmpg", "PCM 升温,重测增益")]
OTHER = [("thr", "阈值失配"), ("state", "gain cell"), ("offset", "比较器失调"), ("gain_lo", "增益偏低"), ("gain_hi", "增益偏高"), ("adc", "ADC")]


def pool(*folders):
    """几个文件夹里同一条线、同一个种子的点放到一起;芯片、模型、基准必须一样,同名的点必须逐位相同。"""
    out = {}
    for folder in folders:
        for line, seeds in load(S / folder).items():
            for s, r in seeds.items():
                have = out.setdefault(line, {}).get(s)
                if have is None:
                    out[line][s] = r
                    continue
                assert all(have[k] == r[k] for k in ("chips", "chip_seed", "run", "ref_run")) and have.get("variant") == r.get("variant"), (line, s)
                assert all(have["rows"].get(k, v) == v for k, v in r["rows"].items()), (line, s)
                have["rows"].update(r["rows"])
                have["axes"] = sorted({*have["axes"], *r["axes"]})
    return out


def has(D, k, a):
    return k in D and ran(D[k], a)


def cell(P, Q, k, a, key="ref_meets"):
    """报告用芯片 / 新芯片;一样或没复核的只写一个数,没复核的加 °。"""
    if not has(P, k, a):
        return "—"
    p = limit_txt(P[k], a, key)
    if not has(Q, k, a):
        return p + "°"
    q = limit_txt(Q[k], a, key)
    return p if p == q else f"{p} / {q}"


def rank(D, k, a):
    """上限在网格里是第几档(0 = 第一档就不过);None = 没跑或没跑完。"""
    if not has(D, k, a):
        return None
    lim, complete, _ = limit(D[k], a)
    return None if not complete else 0 if lim is None else axis_values(a).index(lim) + 1


def verdict(P, Q, k, a):
    """事先定的读法 1:2 对器件和 1 对比,两批芯片都高一档以上 = 有用。"""
    pair, got, top = f"{k}.pairs2", [], len(axis_values(a))
    for D in (P, Q):
        one, two = rank(D, k, a), rank(D, pair, a)
        if one is None or two is None:
            continue
        got.append("比不出" if one == two == top else "高" if two > one else "低" if two < one else "不变")
    if not got:
        return "—"
    s = got[0] if len(set(got)) == 1 else " / ".join(got)
    return {"高": "有用", "不变": "没有用", "低": "**变低**", "比不出": "都到网格最高"}.get(s, s) + ("" if len(got) == 2 else "°")


def drops(D, k, a, v):
    """某一档的整句掉幅,三个种子的范围。"""
    if not has(D, k, a):
        return "—"
    xs = [point(r, a, v) for r in D[k].values()]
    if any(x is None for x in xs):
        return "—"
    z = [x["summary"]["ref_recall_drop_pt"] for x in xs]
    return f"{min(z):.2f}–{max(z):.2f}"


def table(rows, axes):
    return ["| 线 | " + " | ".join(t for _, t in axes) + " |", "|" + "---|" * (1 + len(axes)), *rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/aging4/compare.md")
    args = ap.parse_args(argv)
    P = pool("aging", "aging2", "aging3", "aging4", "aging4_rram")
    Q = pool("aging_recheck", "aging2_recheck", "aging3_recheck", "aging4_recheck", "aging4_rram_recheck")
    E = pool("eval")
    p = ["# 漂移和温度:1 对和 2 对器件,HERMES 的几种算法(experiments/stress4_pairs_aging_tables.py 生成)", "",
         "上限 = 三个种子都过判据(以基准计)的最后一档,且之前的档都过。每格:芯片 100–109 / 新芯片 760–779,一样的只写一个数;° = 没有复核。\"≥\" = 网格最高一档也过。其余误差在 N1 值。\\* = 外推(PCM 超过 1 天,HERMES 全部,CMO 超过 1 小时,PCM 升温超过 43 K)。",
         "\"增益用到 2t\"(1.5t、1.2t)写的是测增益的时刻 t 最大能到多少。", ""]
    for title, axes in (("PCM", PCM), ("RRAM 和温度", RRAM)):
        p += [f"## {title}:每个权重 1 对 → 2 对器件", ""]
        rows = []
        for k in PAIRED:
            if f"{k}.pairs2" not in P:
                continue
            rows += [f"| {NAMES[k]},1 对 | " + " | ".join(cell(P, Q, k, a) for a, _ in axes) + " |", "| 2 对 | " + " | ".join(cell(P, Q, f"{k}.pairs2", a) for a, _ in axes) + " |",
                     "| 比较 | " + " | ".join(verdict(P, Q, k, a) for a, _ in axes) + " |"]
        p += [*table(rows, axes), "", "网格最高一档的整句掉幅(个百分点,三个种子的范围,报告用芯片;新芯片):", ""]
        rows = []
        for k in PAIRED:
            for tail, t in (("", ",1 对"), (".pairs2", ",2 对")):
                if f"{k}.pairs2" in P:
                    rows.append(f"| {NAMES[k]}{t} | " + " | ".join(f"{drops(P, k + tail, a, axis_values(a)[-1])};{drops(Q, k + tail, a, axis_values(a)[-1])}" for a, _ in axes) + " |")
        p += [*table(rows, axes), "", "越过判据的位置(插值,最先越过的种子):", ""]
        rows = []
        for k in PAIRED:
            for tail, t in (("", ",1 对"), (".pairs2", ",2 对")):
                if f"{k}.pairs2" in P:
                    rows.append(f"| {NAMES[k]}{t} | " + " | ".join((crossing(P[k + tail], a) if has(P, k + tail, a) else "—") + (f" / {crossing(Q[k + tail], a)}" if has(Q, k + tail, a) else "") for a, _ in axes) + " |")
        p += [*table(rows, axes), "", "以自己的理想电路计(只作参考):", ""]
        rows = [f"| {NAMES[k]}{t} | " + " | ".join(cell(P, Q, k + tail, a, "meets") for a, _ in axes) + " |" for k in PAIRED for tail, t in (("", ",1 对"), (".pairs2", ",2 对")) if f"{k}.pairs2" in P]
        p += [*table(rows, axes), ""]
    head = [*HERM, ("pairs", "一个器件的参数 + 2 对取平均"), ("pairs_i", "同左,增益用到 2t"), ("herm2fa", "**两个器件的拟合**"), ("herm2i20", "同左,增益用到 2t")]
    for key, t in (("ref_meets", "以基准计"), ("meets", "以自己的理想电路计,只作参考")):
        rows = []
        for k, name in NAMES.items():
            c = [cell(P, Q, k, a, key) for a, _ in HERM] + [cell(P, Q, f"{k}.pairs2", a, key) for a in ("hermfa", "hermi20")] + [cell(P, Q, k, a, key) for a in ("herm2fa", "herm2i20")]
            rows.append(f"| {name} | " + " | ".join(c) + " |")
        p += [f"## HERMES,全部外推({t})", "", *table(rows, head), ""]
    T = [0.0, 3600.0, 86400.0, 604800.0, 2592000.0, 31536000.0]
    p += ["HERMES 各时刻的整句掉幅(个百分点,三个种子的范围,报告用芯片;新芯片):", "", "| 线 | 算法 | " + " | ".join("刚编程完" if t == 0 else fmt("hermfa", t) for t in T) + " |", "|" + "---|" * (2 + len(T))]
    for k, name in NAMES.items():
        for kk, a, t in ((k, "hermfa", "一个器件"), (f"{k}.pairs2", "hermfa", "一个器件的参数 + 2 对"), (k, "herm2fa", "两个器件的拟合")):
            if has(P, kk, a):
                p.append(f"| {name} | {t} | " + " | ".join(f"{drops(P, kk, a, v)};{drops(Q, kk, a, v)}" for v in T) + " |")
    p += ["", "## 其他轴:加 2 对器件以后(芯片 100–109)", ""]
    rows = [f"| {NAMES[k]}{t} | " + " | ".join(limit_cell(E[k + tail], a) for a, _ in OTHER) + " |" for k in PAIRED for tail, t in (("", ",1 对"), (".pairs2", ",2 对")) if k + tail in E]
    p += table(rows, OTHER)
    Path(args.out).write_text("\n".join(p) + "\n", encoding="utf-8")
    print("\n".join(p))


if __name__ == "__main__":
    main()
