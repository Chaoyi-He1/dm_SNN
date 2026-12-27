"""漂移和温度:每个权重 1 对和 2 对器件比,以及 HERMES 的几种算法(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-23 13:10 和 13:35 PT 两次补充)。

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

from experiments.stress4_aging_tables import cell as limit_txt                                           # noqa: E402
from experiments.stress4_tables import axis_values, crossing, fmt, limit, limit_cell, load, point, ran   # noqa: E402

S = Path("results/stress")
NAMES = {"TC4W_abs4r5x4": "三值加宽,注入 4% + 读噪声 5%(推荐)", "TC4W_abs6x4": "三值加宽,注入 6%", "TC4W_abs6r5x4": "三值加宽,注入 6% + 读噪声 5%", "TC4W_abs2r5x4": "三值加宽,注入 2% + 读噪声 5%", "TC4W_abs2x4": "三值加宽,注入 2%",
         "BR8W_abs6x4": "二值加宽,注入 6%", "BR8W_abs2x4": "二值加宽,注入 2%", "TC4_abs2r5x4": "三值,注入 2% + 读噪声 5%", "TC4_abs2x4": "三值,注入 2%", "BR8_8k_abs2": "现在最好的:二值 T = 8"}
PAIRED = tuple(NAMES)
PCM = [("pcmfa", "90 nm PCM,刚测过增益"), ("pcmi20", "增益用到 2t"), ("pcmi15", "用到 1.5t"), ("pcmi12", "用到 1.2t"), ("hermf", "HERMES,不算放大"), ("hermfa", "HERMES,算上放大"), ("hermi20", "HERMES,增益用到 2t")]
HERM = [("hermf", "一个器件,不算放大"), ("hermfa", "一个器件,算上放大"), ("hermi20", "一个器件,增益用到 2t")]
RRAM = [("cmo", "RRAM 漂移,按原样"), ("cmoz", "G_off 的不整体移"), ("cmop", "这种器件自己的编程误差"), ("rtmp", "RRAM 升温"), ("rtmpb", "第二张图的系数"), ("rtmpx", "G_off 的每 K 涨 3%"),
        ("rtmpr", "RRAM 升温,重测增益"), ("rtmprb", "重测,第二张图"), ("rtmprx", "重测,G_off 的涨 3%"), ("ptmp", "PCM 升温"), ("ptmpr", "PCM 升温,重测增益")]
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


def both(P, k, axes):
    """这条线加 2 对器件后跑过这一组轴里的任何一条。"""
    return any(has(P, f"{k}.pairs2", a) for a, _ in axes)


def by_hermf(D, k, a):
    """没有单独跑 1 对的 hermfa、hermi20 的线按 hermf 算(设计 13:35 PT 补充,判法 1):时间 0 时误差设置完全一样,已经不过,hermfa 就是刚编程完就不过;
    hermf 在 1000 秒和 1 小时都不过的,hermi20(1000 秒测、用到 2000 秒,电路误差还放大)就是 1000 秒就不过。"""
    if a not in ("hermfa", "hermi20") or has(D, k, a) or not has(D, k, "hermf"):
        return False
    bad = lambda v: any(not point(r, "hermf", v)["summary"]["ref_meets"] for r in D[k].values())
    return bad(0.0) if a == "hermfa" else bad(1000.0) and bad(3600.0)


def cell(P, Q, k, a, key="ref_meets"):
    """报告用芯片 / 新芯片;一样或没复核的只写一个数,没复核的加 °。"""
    if key == "ref_meets" and by_hermf(P, k, a) and by_hermf(Q, k, a):
        return ("刚编程完" if a == "hermfa" else "1000 秒") + "就不过(按不算放大的)"
    if not has(P, k, a):
        return "—"
    p = limit_txt(P[k], a, key)
    if not has(Q, k, a):
        return p + "°"
    q = limit_txt(Q[k], a, key)
    return p if p == q else f"{p} / {q}"


def rank(D, k, a):
    """上限在网格里是第几档(0 = 第一档就不过);None = 没跑或没跑完。"""
    if by_hermf(D, k, a):
        return 0
    if not has(D, k, a):
        return None
    lim, complete, _ = limit(D[k], a)
    return None if not complete else 0 if lim is None else axis_values(a).index(lim) + 1


def verdict(P, Q, k, a):
    """事先定的读法 1:2 对器件和 1 对比,两批芯片都高一档以上 = 有用;两边都到网格最高、都从第一档就不过的比不出。"""
    pair, got, top = f"{k}.pairs2", [], len(axis_values(a))
    for D in (P, Q):
        one, two = rank(D, k, a), rank(D, pair, a)
        if one is None or two is None:
            continue
        got.append("都到网格最高" if one == two == top else "都从第一档就不过" if one == two == 0 else "高" if two > one else "低" if two < one else "不变")
    if not got:
        return "—"
    s = got[0] if len(set(got)) == 1 else " / ".join(got)
    return {"高": "**有用**", "不变": "没有用", "低": "**变低**"}.get(s, s) + ("" if len(got) == 2 else "°")


def shared(P, Q, k, key="ref_meets"):
    """hermfa 只看 hermf 有的 8 个时刻的上限(读法 3)。"""
    out = []
    for D in (P, Q):
        if not has(D, k, "hermfa"):
            return "—"
        lim = None
        for v in axis_values("hermf"):
            if not all(point(r, "hermfa", v)["summary"][key] for r in D[k].values()):
                break
            lim = v
        out.append("刚编程完就不过" if lim is None else fmt("hermfa", lim) + "\\*")
    return out[0] if out[0] == out[1] else " / ".join(out)


def interval(P, Q, k, a, just):
    """读法 5:t = 增益用到 2t 过的最后一档,L = 刚测过增益时的上限(两批芯片取低的)。"""
    if not all(has(D, k, x) for D in (P, Q) for x in (a, just)):
        return "—"
    v, low = axis_values(a), lambda x: min(limit(D[k], x)[0] or 0 for D in (P, Q))
    L, t = low(just), low(a)
    if not L:
        return "刚测过增益也不过"
    i = v.index(t) if t else -1
    nxt = v[i + 1] if i + 1 < len(v) else None                              # 下一档在 t 低的那批芯片上已经不过
    return "每过一倍重测一次就够" if 2 * t >= L else "不够" if nxt is not None and 2 * nxt <= L else "网格上判不出"


def drops(D, k, a, v):
    """某一档的整句掉幅,三个种子的范围。"""
    if a == "hermfa" and v == 0.0 and by_hermf(D, k, a):                   # 时间 0 时和 hermf 的误差设置完全一样
        a = "hermf"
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
            if not both(P, k, axes):
                continue
            rows += [f"| {NAMES[k]},1 对 | " + " | ".join(cell(P, Q, k, a) for a, _ in axes) + " |", "| 2 对 | " + " | ".join(cell(P, Q, f"{k}.pairs2", a) for a, _ in axes) + " |",
                     "| 比较 | " + " | ".join(verdict(P, Q, k, a) for a, _ in axes) + " |"]
        p += [*table(rows, axes), "", "\"比较\"一行:两批芯片都高一档以上 = 有用;一批一个样的两个都写;° = 只在芯片 100–109 上比,没有复核。", ""]
        for i, t0 in ((0, "第一档"), (-1, "网格最高一档")):
            p += [f"{t0}的整句掉幅(个百分点,三个种子的范围,报告用芯片;新芯片):", ""]
            rows = []
            for k in PAIRED:
                for tail, t in (("", ",1 对"), (".pairs2", ",2 对")):
                    if both(P, k, axes):
                        rows.append(f"| {NAMES[k]}{t} | " + " | ".join(f"{drops(P, k + tail, a, axis_values(a)[i])};{drops(Q, k + tail, a, axis_values(a)[i])}" for a, _ in axes) + " |")
            p += [*table(rows, axes), ""]
        p += ["越过判据的位置(插值,最先越过的种子):", ""]
        rows = []
        for k in PAIRED:
            for tail, t in (("", ",1 对"), (".pairs2", ",2 对")):
                if both(P, k, axes):
                    rows.append(f"| {NAMES[k]}{t} | " + " | ".join((crossing(P[k + tail], a) if has(P, k + tail, a) else "—") + (f" / {crossing(Q[k + tail], a)}" if has(Q, k + tail, a) else "") for a, _ in axes) + " |")
        p += [*table(rows, axes), "", "以自己的理想电路计(只作参考):", ""]
        rows = [f"| {NAMES[k]}{t} | " + " | ".join(cell(P, Q, k + tail, a, "meets") for a, _ in axes) + " |" for k in PAIRED for tail, t in (("", ",1 对"), (".pairs2", ",2 对")) if both(P, k, axes)]
        p += [*table(rows, axes), ""]
    head = [HERM[0], ("s", "一个器件,算上放大,只看左边有的时刻"), *HERM[1:], ("pairs", "**两对各自独立编程取平均**"), ("pairs_i", "同左,增益用到 2t"), ("herm2fa", "**两个器件一起编程(两器件拟合)**"), ("herm2i20", "同左,增益用到 2t")]
    for key, t in (("ref_meets", "以基准计"), ("meets", "以自己的理想电路计,只作参考")):
        rows = []
        for k, name in NAMES.items():
            c = [cell(P, Q, k, a, key) for a, _ in HERM]
            c = [c[0], shared(P, Q, k, key), *c[1:]] + [cell(P, Q, f"{k}.pairs2", a, key) for a in ("hermfa", "hermi20")] + [cell(P, Q, k, a, key) for a in ("herm2fa", "herm2i20")]
            rows.append(f"| {name} | " + " | ".join(c) + " |")
        p += [f"## HERMES,全部外推({t})", "", *table(rows, head), ""]
    p += ["## 增益每过一倍的时间重测一次够不够(两个上限都先按两批芯片取低的)", "", "| 线 | 90 nm,1 对 | 90 nm,2 对 | HERMES,1 对 | HERMES,2 对取平均 | HERMES,两器件拟合 |", "|---|---|---|---|---|---|"]
    for k, name in NAMES.items():
        p.append(f"| {name} | " + " | ".join(interval(P, Q, kk, a, j) for kk, a, j in ((k, "pcmi20", "pcmfa"), (f"{k}.pairs2", "pcmi20", "pcmfa"), (k, "hermi20", "hermfa"), (f"{k}.pairs2", "hermi20", "hermfa"), (k, "herm2i20", "herm2fa"))) + " |")
    p.append("")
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
