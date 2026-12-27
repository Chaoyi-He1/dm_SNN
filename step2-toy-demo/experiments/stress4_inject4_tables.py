"""三值加宽注入 6% + 读噪声 5% 和推荐的(注入 4% + 读噪声 5%)、只注入 6% 的并排,按事先定的读法(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-27 的两次补充)。

    .venv/bin/python experiments/stress4_inject4_tables.py [--out results/stress/inject4.md]

每格:芯片 100–109 / 复核的新芯片;一样的只写一个数,° = 没有复核。上限的定法同 stress4_tables.py。
"""
import argparse
import json
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_aging_tables import cell as limit_txt                                    # noqa: E402
from experiments.stress4_pairs_aging_tables import OTHER, RRAM, drops, has, interval, pool        # noqa: E402
from experiments.stress4_tables import axis_values, crossing, limit, point                        # noqa: E402
from experiments.stress4_wire_amp import KINDS, amp_limit, collect, curve                         # noqa: E402

REC, NEW, OLD = "TC4W_abs4r5x4", "TC4W_abs6r5x4", "TC4W_abs6x4"
NAMES = {REC: "注入 4% + 读噪声 5%(推荐)", NEW: "**注入 6% + 读噪声 5%**", OLD: "只注入 6%"}
MONTH = 2592000.0
HERM = [("hermfa.pairs2", "两对各自独立编程取平均"), ("herm2fa", "两个器件一起编程")]
JOINT = {"hermfa.pairs2": ("hermr7.pairs2", "hermr30.pairs2"), "herm2fa": ("herm2r7", "herm2r30")}
TILES = ("w32co", "w64co", "w128co", "w256co")
WIRES = [("w64o", "64 见方不校准"), ("w32co", "32 见方加校准"), ("w64co", "64 见方加校准"), ("w128co", "128 见方加校准"), ("w256co", "256 见方加校准")]
READOUT = [("adcm", "固定参考、留 20% 的 ADC"), ("read_m6", "它用 6 位时的读噪声"), ("read_m5", "它用 5 位时的读噪声"), ("wta", "赢者通吃的失调"), ("treeq", "比较器树,传电压 + 失调"), ("hgain", "每一路增益不同")]
BASIC = [("prog", "编程误差"), ("all", "所有误差一起放大"), ("read", "读噪声"), ("rram1d", "RRAM 1 天曲线"), *OTHER, ("adct", "ADC,满量程取最大 logit")]


def only(axes):
    return [(f"{a}_alone", f"{t},只开这一项") for a, t in axes]


# (标题, 报告用文件夹, 复核文件夹, 轴)。没列的坏点、PCM 和 RRAM 1 秒曲线(加 2 对器件时还有 RRAM 1 天曲线),推荐的和新的两条都到网格最高
GROUPS = [
    ("基本的几条", ["eval"], ["recheck"], BASIC + only([x for x in BASIC if x[0] not in ("all", "rram1d")])),
    ("导线电阻(Ω / 单元;带校准的格子没有算放大的电路误差,\"对推荐的\"一栏算了)", ["wire"], ["wire_open_recheck"], WIRES + only(WIRES)),
    ("输出头读出", ["readout2"], ["readout2_recheck"], READOUT + only([x for x in READOUT if not x[0].startswith("read_")])),
    ("漂移,1 对器件", ["aging3", "aging4"], ["aging3_recheck", "aging4_recheck"], [("pcmfa", "90 nm PCM,刚测过增益"), ("pcmi20", "增益用到 2t"), ("pcmi15", "用到 1.5t"), ("pcmi12", "用到 1.2t"), ("hermf", "HERMES,不算放大"), ("hermfa", "HERMES,算上放大"), ("hermi20", "HERMES,增益用到 2t")]),
    ("RRAM 漂移、升温和状态保持,1 对器件", ["aging3"], ["aging3_recheck"], [*RRAM, ("hold", "状态保持"), *only([("cmo", "RRAM 漂移"), ("rtmp", "RRAM 升温"), ("ptmp", "PCM 升温"), ("hold", "状态保持")])]),
    ("漂移,2 对器件(最后两行本来就是每个权重 4 个器件;取平均、一起编程两行的\"对推荐的\"看三批芯片)", ["aging3", "aging4"], ["aging3_recheck", "aging4_recheck"],
     [("pcmfa.pairs2", "90 nm PCM,刚测过增益"), ("pcmi20.pairs2", "增益用到 2t"), ("hermf.pairs2", "HERMES,取平均,不算放大"), ("hermfa.pairs2", "HERMES,取平均"), ("hermi20.pairs2", "取平均,增益用到 2t"), ("herm2fa", "HERMES,一起编程"), ("herm2i20", "一起编程,增益用到 2t")]),
    ("RRAM 漂移和升温,2 对器件", ["aging4_rram"], ["aging4_rram_recheck"], [(f"{a}.pairs2", t) for a, t in RRAM]),
    ("其他轴,2 对器件", ["eval"], ["recheck"], [(f"{a}.pairs2", t) for a, t in (("prog", "编程误差"), ("all", "所有误差一起放大"), ("read", "读噪声"), *OTHER)]),
]


def split(k, a):
    """轴名后面的 .pairs2 挪到线名上。"""
    return (f"{k}.pairs2", a.removesuffix(".pairs2")) if a.endswith(".pairs2") else (k, a)


def cell(D, k, a, key="ref_meets"):
    k, a = split(k, a)
    out = [limit_txt(X[k], a, key) if has(X, k, a) else None for X in D]
    if out[0] is None:
        return "—"
    return out[0] + "°" if len(out) < 2 or out[1] is None else out[0] if len(set(out)) == 1 else " / ".join(x or "—" for x in out)


def rank(X, k, a):
    """上限在网格里是第几档(0 = 第一档就不过);None = 没跑。"""
    k, a = split(k, a)
    if not has(X, k, a):
        return None
    lim, complete, _ = limit(X[k], a)
    if not complete:
        raise ValueError(f"{k} {a} 没有跑完")
    return 0 if lim is None else axis_values(a).index(lim) + 1


def amp_rank(amp, X, tag, k, a):
    """带校准的导线:原来的上限和放大重算后的上限取低的。重算的最低一档也不过时是它下面那一档(再下面没有算过)。"""
    r = rank(X, k, a)
    c = curve(amp[tag], k, a)
    if r is None or not c:
        return r
    lim, low = amp_limit(c)
    v = [float(x) for x in axis_values(a)]
    return min(r, v.index(lim) + 1 if lim is not None else v.index(low))


def judge(pairs, top):
    """读法 3:两批(三批)都高一档以上 = 高;任何一批低 = 低;两边都到网格一头的比不出。pairs = 每批芯片的 (新的第几档, 推荐的第几档)。"""
    got = ["都到网格最高" if n == b == top else "都从第一档就不过" if n == b == 0 else "高" if n > b else "低" if n < b else "一样" for n, b in pairs if n is not None and b is not None]
    if not got:
        return "—"
    s = "**低**" if "低" in got else got[0] if len(set(got)) == 1 else "、".join(got)
    if "低" in got and len(set(got)) > 1:
        s += f"({' / '.join(got)})"
    return s + ("" if len(got) == len(pairs) else "°")


def versus(D, a, amp=None, new=NEW, base=REC):
    get = (lambda X, tag, k: amp_rank(amp, X, tag, k, a)) if amp and a in TILES else (lambda X, tag, k: rank(X, k, a))
    return judge([(get(X, t, new), get(X, t, base)) for X, t in zip(D, ("report", "recheck", "third"))], len(axis_values(split(new, a)[1])))


def pooled(Ds, k, a, v):
    """几批芯片合起来,每个种子的平均掉幅(token, 整句),以基准计。"""
    k, a = split(k, a)
    out = []
    for s in sorted(Ds[0][k]):
        c = [x for X in Ds for x in point(X[k][s], a, v)["chips"]]
        ref = Ds[0][k][s]["ref_ideal"]
        out.append(tuple(100 * (ref[q] - sum(x[q] for x in c) / len(c)) for q in ("token_acc", "recall")))
    return out


def month_status(D3, k, a):
    """2026-12-27 更正的读法 1:(写法, 三批里低的上限, 50 块芯片的平均掉幅)。"""
    kk, aa = split(k, a)
    lims = [limit(X[kk], aa)[0] or 0.0 for X in D3]
    z = pooled(D3, k, a, MONTH)
    ok, near = all(t <= 0.5 and r <= 2.0 for t, r in z), any(t >= 0.45 or r >= 1.8 for t, r in z)
    if min(lims) >= MONTH:
        return ("1 个月,离线很近" if near else "1 个月"), min(lims), z
    return ("离线很近:有一批不到,50 块芯片平均过" if ok else "不到 1 个月"), min(lims), z


def joint_limit(J, k, i):
    """放 7 天(i = 0)或 30 天(i = 1)时读噪声的上限:两种编程方法、两批芯片里最低的,0 = 1% 就不过。"""
    return min(limit(X[kk], aa)[0] or 0.0 for X in J for kk, aa in (split(k, JOINT[a][i]) for a, _ in HERM))


def wire_ok(amp, W, a, tag_folders=("report", "recheck")):
    """(c):导线上限不低于 1 Ω;重算的最低一档不过、又比 1 Ω 大时要补算。"""
    out = []
    for X, tag in zip(W, tag_folders):
        if not has(X, NEW, a):
            continue
        lim = limit(X[NEW], a)[0] or 0.0
        c = curve(amp[tag], NEW, a) if a in TILES else None
        if c:
            al, low = amp_limit(c)
            if al is None and low > 1.0:
                return "要补算 1 Ω"
            lim = min(lim, al or 0.0)
        out.append(lim >= 1.0)
    return "满足" if all(out) else "不满足"


def table(head, rows):
    return ["| | " + " | ".join(head) + " |", "|" + "---|" * (1 + len(head)), *rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/inject4.md")
    args = ap.parse_args(argv)
    p = ["# 三值加宽注入 6% + 读噪声 5%:和推荐的、只注入 6% 的并排(experiments/stress4_inject4_tables.py 生成)", "",
         "上限 = 三个种子都过判据(以基准计)的最后一档。每格:芯片 100–109 / 复核的新芯片,一样的只写一个数,° = 没有复核。\\* = 外推。其余误差在 N1 值,\"只开这一项\"的除外。",
         "\"对推荐的\":两批都高一档以上写\"高\",任何一批低写\"低\"(括号里按批写);带校准的导线取原来的和全部电路误差放大之后的上限里低的。",
         "没列的坏点、PCM 和 RRAM 1 秒曲线(加 2 对器件时还有 RRAM 1 天曲线),推荐的和新的两条都到网格最高。", ""]
    logs, sets, tiles = KINDS["inject2"]
    amp = {tag: collect(logs, f"amp_{tag}") for tag, *_ in sets}
    D3 = [pool("aging4"), pool("aging4_recheck"), pool("aging4_third")]
    J = [D3[0], D3[2]]
    low = []
    for title, rep, new, axes in GROUPS:
        D = [pool(*rep), pool(*new)]
        vs = {a: versus(D3 if a in JOINT and "2 对" in title else D, a, amp) for a, _ in axes}
        for key, t in (("ref_meets", ""), ("meets", ",以自己的理想电路计(只作参考)")):
            rows = [f"| {t2} | " + " | ".join(cell(D, k, a, key) for k in NAMES) + (f" | {vs[a]} |" if key == "ref_meets" else " |") for a, t2 in axes]
            p += [f"## {title}{t}", "", *table([*NAMES.values()] + (["对推荐的"] if key == "ref_meets" else []), rows), ""]
        rows = [f"| {t2} | " + " | ".join(" / ".join(crossing(X[kk], aa) if has(X, kk, aa) else "—" for X in D) for kk, aa in (split(k, a) for k in NAMES)) + " |" for a, t2 in axes]
        p += ["越过判据的位置(插值,最先越过的种子):", "", *table([*NAMES.values()], rows), ""]
        low += [f"{title.split('(')[0]}:{t2}" for a, t2 in axes if "低" in vs[a]]
    rows = []
    for a, t in tiles:
        top, c = axis_values(a)[-1], []
        for k in NAMES:
            got = [amp_limit(x) if (x := curve(amp[tag], k, a)) else None for tag, *_ in sets]
            c.append(" / ".join("—" if x is None else f"<{x[1]:g}" if x[0] is None else f"{'≥' if x[0] == top else ''}{x[0]:g}" for x in got))
        rows.append(f"| {t} | " + " | ".join(c) + " |")
    p += ["## 导线,带校准的切法,全部电路误差放大之后(Ω;芯片 100–109 / 720–739,— = 没有复核)", "", *table([*NAMES.values()], rows), ""]
    p += ["## HERMES 能放多久,三批芯片(100–109 / 760–779 / 1200–1219),全部外推", "", "| | " + " | ".join(t for _, t in HERM) + " |", "|---|---|---|"]
    for key, t in (("ref_meets", ""), ("meets", ",以自己的理想电路计")):
        for k, name in NAMES.items():
            p.append(f"| {name}{t} | " + " | ".join(" / ".join(limit_txt(X[kk], aa, key) for X in D3) for kk, aa in (split(k, a) for a, _ in HERM)) + " |")
    st = {(k, a): month_status(D3, k, a) for k in NAMES for a, _ in HERM}
    p += ["", "放 1 个月,50 块芯片合起来每个种子的平均掉幅(token 准确率 / 整句,百分点;线是 0.5 / 2.0),和事先定的写法:", "", "| | " + " | ".join(t for _, t in HERM) + " |", "|---|---|---|"]
    for k, name in NAMES.items():
        p.append(f"| {name} | " + " | ".join("、".join(f"{x:.2f}/{y:.2f}" for x, y in st[k, a][2]) + f";**{st[k, a][0]}**" for a, _ in HERM) + " |")
    p += ["", "1 个月和 3 个月时的整句掉幅(个百分点,三个种子的范围,按批写):", "", "| | 时刻 | " + " | ".join(t for _, t in HERM) + " |", "|---|---|---|---|"]
    for k, name in NAMES.items():
        for v, t in ((MONTH, "1 个月"), (7776000.0, "3 个月")):
            p.append(f"| {name} | {t} | " + " | ".join(" / ".join(drops(X, *split(k, a), v) for X in D3) for a, _ in HERM) + " |")
    p += ["", "## HERMES 放一段时间以后,读噪声还能多大(两样同时有;芯片 100–109 / 1200–1219,全部外推)", "", "读噪声是放大之前的大小;不漂移时的上限:推荐的和新的 ≥ 10%,只注入 6% 的 5%。", "",
          "| | " + " | ".join(f"放 {d},{t}" for d in ("7 天", "30 天") for _, t in HERM) + " |", "|" + "---|" * 5]
    for key, t in (("ref_meets", ""), ("meets", ",以自己的理想电路计")):
        for k, name in NAMES.items():
            p.append(f"| {name}{t} | " + " | ".join(cell(J, k, JOINT[a][i], key) for i in (0, 1) for a, _ in HERM) + " |")
    p += ["", "每一档的整句掉幅(个百分点,三个种子的范围,芯片 100–109;1200–1219):", "", "| | | " + " | ".join(f"{100 * v:g}%" for v in axis_values("hermr30")) + " |", "|" + "---|" * (2 + len(axis_values("hermr30")))]
    for k, name in NAMES.items():
        for i, d in ((0, "7 天"), (1, "30 天")):
            for a, t in HERM:
                p.append(f"| {name} | {d},{t} | " + " | ".join(";".join(drops(X, *split(k, JOINT[a][i]), v) for X in J) for v in axis_values("hermr30")) + " |")
    P, Q = pool("aging3", "aging4"), pool("aging3_recheck", "aging4_recheck")
    p += ["", "## 增益每过一倍的时间重测一次够不够(只看芯片 100–109 和 760–779,第三批没有跑旧增益)", "", "| | 90 nm,1 对 | 90 nm,2 对 | HERMES,1 对 | HERMES,2 对取平均 | HERMES,一起编程 |", "|" + "---|" * 6]
    for k, name in NAMES.items():
        p.append(f"| {name} | " + " | ".join(interval(P, Q, kk, a, j) for kk, a, j in ((k, "pcmi20", "pcmfa"), (f"{k}.pairs2", "pcmi20", "pcmfa"), (k, "hermi20", "hermfa"), (f"{k}.pairs2", "hermi20", "hermfa"), (k, "herm2i20", "herm2fa"))) + " |")
    # 事先定的第 1 条(2026-12-27 的更正)
    reach = {k: [t for a, t in HERM if st[k, a][0] != "不到 1 个月"] for k in NAMES}
    jn, jo = joint_limit(J, NEW, 1), joint_limit(J, OLD, 1)
    W = [pool("wire"), pool("wire_open_recheck")]
    w = {a: wire_ok(amp, W, a) for a in ("w64o", "w64co", "w128co")}
    if len(reach[NEW]) < 2:
        verdict = "两种编程方法都不到 1 个月,不写" if not reach[NEW] else f"只有{reach[NEW][0]}时到 1 个月,点名写明编程方法"
    elif "不满足" in (w["w64co"], w["w128co"]):
        verdict = "带校准的导线不够,不写"
    elif "要补算 1 Ω" in w.values():
        verdict = "导线要补算 1 Ω 才能定"
    else:
        verdict = ("两条都写,它用在读噪声更大时" if jn > jo else "只留只注入 6% 的,它只在结论里提") + (",注明 64 见方要加校准" if w["w64o"] != "满足" else "")
    words = "可以写\"读噪声又大\"" if jn >= 0.05 else f"只写\"读噪声到 {100 * jn:g}%\"" if jn >= 0.02 else "不能拿读噪声当理由"
    p += ["", "## 事先定的第 1 条", "", f"- 到 1 个月的编程方法:" + ";".join(f"{NAMES[k]}:{'、'.join(reach[k]) or '没有'}" for k in NAMES),
          f"- 放 30 天时读噪声的上限(两种方法、两批芯片取最低):新的 {100 * jn:g}%,只注入 6% 的 {100 * jo:g}%({words})",
          f"- 导线(不校准的 64 见方,加校准的 64、128 见方,都要到 1 Ω):{'、'.join(w.values())}", f"- 结论:{verdict}", "",
          "比推荐的低一档以上的轴:" + (";".join(low) or "没有") + "。", ""]
    Path(args.out).write_text("\n".join(p), encoding="utf-8")
    print(json.dumps(dict(status={f"{k} {a}": [s[0], s[1] / 86400] for (k, a), s in st.items()}, joint={"new": jn, "old": jo}, wires=w, verdict=verdict, words=words, low=low), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
