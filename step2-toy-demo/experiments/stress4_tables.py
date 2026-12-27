"""压力测试的表:每条线(同一种模型、同一种训练、同一种硬件改法,跨种子)在每条轴上的上限(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md)。

    .venv/bin/python experiments/stress4_tables.py [--eval results/stress/eval] [--out results/stress/tables.md]

上限:沿加大误差的方向,所有种子都过判据(以基准计)的最后一档,且之前的档也都过;第一档就不过记为 "<第一档"。
参考值:每个种子 max(整句掉幅/2, 准确率掉幅/0.5)(以基准计)第一次超过 1 的位置,在相邻两档之间按这个比值线性插值,
取种子间最先越过的一个(沿加大误差的方向:增益偏低和 ADC 是数值越小误差越大,取最大)。
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4 import AXES  # noqa: E402

NAME = re.compile(r"^(?P<model>[A-Za-z0-9]+)_s(?P<seed>\d+)_(?P<train>[^.]+)(\.(?P<variant>.+))?\.json$")
ORDER = ["all", "prog", "prog_alone", "read", "read_alone", "thr", "thr_alone", "state", "state_alone", "offset", "offset_alone",
         "stuck", "stuck_alone", "gain_lo", "gain_lo_alone", "gain_hi", "gain_hi_alone", "adc", "adc_alone", "pcm", "rram1s", "rram1d"]
SHOW = ["all", "prog", "prog_alone", "read", "thr", "state", "offset", "stuck", "gain_lo", "gain_hi", "adc", "pcm", "rram1s", "rram1d"]
ALONE = ["prog_alone", "read_alone", "thr_alone", "state_alone", "offset_alone", "stuck_alone", "gain_lo_alone", "gain_hi_alone", "adc_alone"]
# 2026-12-21 加的两条输出头的轴和导线电阻的轴(w<S>、w<S>c、末尾再带 o 的,单位 Ω / 单元),只在 --show 点名时列出(默认的表不变)
READOUT = ["read_a8", "read_a7", "read_a6", "read_a5", "read_t7", "read_t5", "read_t4", "read_w", "hgain", "adcf", "adcu", "tree", "treen"]      # 输出头读出(2026-12-21 17:25 PT 补充)
READOUT2 = ["adcm", "read_m7", "read_m6", "read_m5", "treep", "treeq"]     # 2026-12-22 01:45 PT 补充
WIRE = [f"w{n}{c}{o}" for o in ("", "o") for c in ("", "c") for n in (32, 64, 128, 256)] \
    + ["l32o", "l64o", "l64co", "l128co", "l256co"] + [f"{e}64{c}o" for e in ("drv", "clp", "end") for c in ("", "c")] + ["end32o", "end32co"]      # 版图的线、驱动器和钳位(2026-12-22 14:40、2026-12-23 04:10 PT 补充)
AGE_T = ["pcmt", "pcmtg", "pcmtc", "pcmtm", "pcmi", "pcmf", "pcms", "hermr", "hermg", "hermc", "hermm", "hermf", "cmo", "cmoz", "cmop",      # 漂移(秒),2026-12-21 21:10 和 23:30 PT 补充
         "pcmn", "hermn", "pcmfs", "pcmfi",                                 # 2026-12-22 05:30 PT 补充(温差的 rtmpgb 到 ptmpr 也是)
         "pcmfa", "pcmi20", "pcmi15", "pcmi12",                             # 2026-12-22 10:10 PT 补充(温差的最后两条也是)
         "hermfa", "hermi20", "herm2fa", "herm2i20"]                        # 2026-12-23 13:10 PT 补充
AGE_K = ["rtmp", "rtmpg", "rtmpb", "rtmpx", "ptmp", "ptmpg", "rtmpgb", "rtmpgx", "rtmpr", "ptmpr", "rtmprb", "rtmprx"]                # 温差(K)
JOINT = ["hermr7", "hermr30", "herm2r7", "herm2r30"]                      # HERMES 放 7 天、30 天时的读噪声,2026-12-27 补充
AGING = AGE_T + AGE_K + ["hold"] + JOINT
TIMES = {0.0: "0", 100.0: "100 秒", 1000.0: "1000 秒", 3600.0: "1 小时", 7200.0: "2 小时", 21600.0: "6 小时", 43200.0: "12 小时", 86400.0: "1 天", 172800.0: "2 天",
         604800.0: "1 周", 1209600.0: "2 周", 2592000.0: "1 个月", 7776000.0: "3 个月", 31536000.0: "1 年", 315360000.0: "10 年"}
EXTRA_SHOW, EXTRA_ALONE = ["adct", "wta"] + READOUT + READOUT2 + WIRE + AGING, ["adct_alone", "wta_alone"] + [f"{a}_alone" for a in READOUT[8:] + ["adcm", "treep", "treeq"] + WIRE + AGING]
PCT = {"prog", "read", "thr", "state", "offset", "stuck", "wta", "hgain", "tree", "treen", "treep", "treeq", "hold", *JOINT} | {f"read_{x}" for x in ("a8", "a7", "a6", "a5", "t7", "t5", "t4", "w", "m7", "m6", "m5")}
DECREASING = {"gain_lo", "adc", "adct", "adcf", "adcu", "adcm"}         # 数值越小误差越大的轴


def load(eval_dir):
    """{线名: {种子: 结果}};线名 = 模型_训练[.改法]。"""
    lines = defaultdict(dict)
    for f in sorted(Path(eval_dir).glob("*.json")):
        m = NAME.match(f.name)
        if not m:
            continue
        key = f"{m['model']}_{m['train']}" + (f".{m['variant']}" if m["variant"] else "")
        lines[key][int(m["seed"])] = json.loads(f.read_text(encoding="utf-8"))
    return lines


def axis_values(axis):
    return AXES[axis.removesuffix("_alone")][0]


def point(res, axis, v):
    return res["rows"].get(f"{axis}={v}")


def ran(seeds, axis):
    """这条线有没有(或会不会)跑这条轴。文件里记了 axes(stress4.py 的 --axes,None = 全部)就按它;
    没记的旧文件:不带改法的是全轴运行(还没跑到的轴算"…"),带改法的只跑了部分轴,按有没有这条轴的行判断。"""
    base = axis.removesuffix("_alone")
    for r in seeds.values():
        if "axes" in r:
            if r["axes"] is None or base in r["axes"]:
                have = {k.split("=")[0] for k in r["rows"]}
                if axis != base and base in have and axis not in have:       # 用 --no-alone 跑的:这条轴有数,"只开"的没有跑
                    continue
                return True
        elif not r.get("variant") or any(k.split("=")[0] == axis for k in r["rows"]):
            return True
    return False


def no_effect(seeds, axis):
    """这条轴的每一档在每个种子上都给出完全一样的逐芯片结果:这项误差对这条线不起作用(例如嵌入表改数字查表后的比较器失调)。"""
    for r in seeds.values():
        rows = [point(r, axis, v) for v in axis_values(axis)]
        if any(x is None for x in rows):
            return False
        if any(x["chips"] != rows[0]["chips"] for x in rows[1:]):
            return False
    return True


# 以自己的理想电路计(key="meets")的上限用的是按基准判据加长的网格:按基准在 5% 不过、按自己在 5% 还过的线没有 6% 以上的档,
# 会显示 "5%…"。现在没有这样的线(2026-12-18 审计)。
def limit(seeds, axis, key="ref_meets"):
    """-> (上限或 None, 是否完整, 第一档)。缺点(还没跑完)时只看到缺的那档之前。key = ref_meets(以基准计)或 meets(以自己的理想电路计)。"""
    vals, last, complete = axis_values(axis), None, True
    for v in vals:
        rows = [point(r, axis, v) for r in seeds.values()]
        if any(x is None for x in rows):
            complete = False
            break
        if not all(x["summary"][key] for x in rows):
            return last, True, vals[0]
        last = v
    return last, complete, vals[0]


def crossing(seeds, axis):
    """每个种子越过判据的位置(插值),取最先越过的;所有种子都没越过时返回 "没越过",还没跑完返回 "…"。"""
    if not ran(seeds, axis):
        return "—"
    out, done = [], True
    for r in seeds.values():
        prev = None
        for v in axis_values(axis):
            x = point(r, axis, v)
            if x is None:
                done = False
                break
            s = x["summary"]
            over = max(s["ref_recall_drop_pt"] / 2.0, s["ref_acc_drop_pt"] / 0.5)   # > 1 即不过
            if over > 1:
                if prev is None:
                    out.append(float(v))
                else:
                    pv, po = prev
                    f = (1 - po) / (over - po) if over != po else 1.0
                    out.append(pv * (v / pv) ** f if axis.removesuffix("_alone") in AGE_T and pv > 0 else pv + (v - pv) * f)   # 时间按对数插值
                break
            prev = (v, over)
    if out:
        v = max(out) if axis.removesuffix("_alone") in DECREASING else min(out)   # 沿加大误差的方向最先越过的种子
        if axis.removesuffix("_alone") in AGE_T:
            u, n = next((u, n) for u, n in ((31536000, "年"), (86400, "天"), (3600, "小时"), (1, "秒")) if v >= u or u == 1)
            return (f"{v / u:.0f} {n}" if v >= 10 * u else f"{v / u:.1f} {n}") + ("" if done else "…")
        return (f"{100 * v:.2f}%" if axis.removesuffix("_alone") in PCT else f"{v:.2f}") + ("" if done else "…")
    return "没越过" if done else "…"


def fmt(axis, v):
    if v is None:
        return "—"
    base = axis.removesuffix("_alone")
    if base in PCT:
        return f"{100 * v:g}%"
    if base in ("adc", "adct", "adcf", "adcu", "adcm"):
        return f"{v:g} 位"
    if base in WIRE:
        return f"{v:g} Ω"
    if base in AGE_T:
        return TIMES[v]
    if base in AGE_K:
        return f"{v:g} K"
    return f"{v:g}"


def limit_cell(seeds, axis, key="ref_meets"):
    if not ran(seeds, axis):
        return "—"
    lim, complete, first = limit(seeds, axis, key)
    if lim is None and not complete:
        return "…"
    if complete and no_effect(seeds, axis):
        return "不起作用"
    top = complete and lim == axis_values(axis)[-1]
    txt = f"<{fmt(axis, first)}" if lim is None else ("≥" if top else "") + fmt(axis, lim)
    return txt + ("" if complete else "…")


def ideal_ok(seeds):
    ok = []
    for r in seeds.values():
        i, ref = r["ideal"], r["ref_ideal"]
        ok.append(100 * (ref["token_acc"] - i["token_acc"]) <= 0.5 and 100 * (ref["recall"] - i["recall"]) <= 2.0)
    return f"{sum(ok)}/{len(ok)}"


def table_limits(lines, keys, show=None, key="ref_meets"):
    show = show or SHOW
    head = "| 线 | 种子 | 理想电路过(以基准计) | " + " | ".join(show) + " |"
    rows = [head, "|" + "---|" * (3 + len(show))]
    for k in keys:
        seeds = lines[k]
        rows.append(f"| {k} | {len(seeds)} | {ideal_ok(seeds)} | " + " | ".join(limit_cell(seeds, a, key) for a in show) + " |")
    return "\n".join(rows)


def table_refs(lines, keys):
    """每条线的基准和它自己在理想电路上的准确率、整句背对率(种子间范围)。掉幅以基准计,所以自己高出基准的部分也算余量。"""
    rng = lambda z, d: f"{min(z):.{d}f}" if round(min(z), d) == round(max(z), d) else f"{min(z):.{d}f}–{max(z):.{d}f}"
    rows = ["| 线 | 基准准确率 | 基准整句 | 理想电路准确率 | 理想电路整句 |", "|---|---|---|---|---|"]
    for k in keys:
        rs = list(lines[k].values())
        rows.append(f"| {k} | " + " | ".join(rng([r[a][b] for r in rs], 4) for a, b in
                                             [("ref_ideal", "token_acc"), ("ref_ideal", "recall"), ("ideal", "token_acc"), ("ideal", "recall")]) + " |")
    return "\n".join(rows)


def table_axis(lines, keys, axis):
    """一条轴上每一档的掉幅(以基准计,种子间范围)与过判据的种子数。"""
    vals = axis_values(axis)
    rows = ["| 线 | " + " | ".join(fmt(axis, v) for v in vals) + " |", "|" + "---|" * (1 + len(vals))]
    for k in keys:
        if not ran(lines[k], axis):
            continue
        # 表要在所有运行结束后生成:运行中还没算到的档,在已经不过的线上也会显示成 "·"
        cells, failed = [], False
        for v in vals:
            xs = [point(r, axis, v) for r in lines[k].values()]
            have = [x for x in xs if x is not None]
            if not have or (len(have) < len(xs) and not failed):
                cells.append("·" if failed else "…")
                continue
            a = [x["summary"]["ref_acc_drop_pt"] for x in have]
            c = [x["summary"]["ref_recall_drop_pt"] for x in have]
            n = sum(x["summary"]["ref_meets"] for x in have)
            rng = lambda z, d: f"{min(z):.{d}f}" if len(z) == 1 or round(min(z), d) == round(max(z), d) else f"{min(z):.{d}f}–{max(z):.{d}f}"
            miss = len(xs) - len(have)
            cells.append(f"{rng(a, 2)} / {rng(c, 1)} ({n}/{len(have)}" + (f",另 {miss} 个种子没跑)" if miss else ")"))
            failed = failed or n < len(xs)
        rows.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", default="results/stress/eval")
    ap.add_argument("--out", default="results/stress/tables.md")
    ap.add_argument("--show", default=None, help="只列这些轴(逗号分隔),例如复核只跑了 all,prog,prog_alone")
    ap.add_argument("--title", default="压力测试的表")
    args = ap.parse_args(argv)
    lines = load(args.eval)
    keys = sorted(lines)
    pick = args.show.split(",") if args.show else None
    show = [a for a in SHOW if not pick or a in pick] + [a for a in EXTRA_SHOW if pick and a in pick]
    alone = [a for a in ALONE if not pick or a in pick] + [a for a in EXTRA_ALONE if pick and a in pick]
    per_axis = [a for a in ["all", "prog", "prog_alone", "pcm", "rram1s", "rram1d", "stuck"] if not pick or a in pick] + \
        [a for a in EXTRA_SHOW + EXTRA_ALONE if pick and a in pick]
    parts = [f"# {args.title}(experiments/stress4_tables.py 生成)", "",
             "上限 = 所有种子都过判据(以基准计)的最后一档,且之前的档都过;\"<x\" = 第一档就不过;\"≥x\" = 网格最高一档也过,真上限更高;\"不起作用\" = 这条轴的每一档逐芯片结果完全一样(这项误差在这条线上不存在,或整个网格都没到它起作用的大小,例如 T = 4 只开比较器失调时取整阈值 0.5/4 = 12.5% 在 8% 之上);\"…\" = 还没跑完;\"—\" = 这条线没跑这条轴;逐档的表里 \"·\" = 前面已经不过,这一档没跑(报告用芯片上编程误差 6% 以上的档是后加的,只给 prog 或 prog_alone 在 5% 还过的文件跑,所以有的线只有部分种子有这几档,格子里注明;复核时 4 倍训练和新模型的文件跑了整个网格)。", "",
             "## 各条线的上限(其余误差在 N1 值;prog_alone 一列除外,它只开编程误差)", "", table_limits(lines, keys, show), ""]
    if [a for a in alone if a not in show]:                  # 只开一项的轴都已在上一张表里(例如复核的 prog_alone)就不重复
        parts += ["## 各条线的上限(只开这一项,其余误差全关)", "", table_limits(lines, keys, alone), ""]
    own = [a for a in ["all", "prog", "prog_alone", "adct", "wta"] + READOUT + READOUT2 + WIRE + AGING if a in show or a in alone]
    parts += ["## 基准和理想电路(种子间范围)", "", table_refs(lines, keys), ""]
    if own:
        parts += ["## 以自己的理想电路计的上限(只作参考;判据的数字不变,只是掉幅从这条线自己在理想电路上的结果算起)", "",
                  table_limits(lines, keys, own, key="meets"), ""]
    parts += ["## 越过判据的位置(插值,种子间最先越过的;只作参考)", "",
              "每个种子 max(整句掉幅/2, 准确率掉幅/0.5) 第一次超过 1 的位置,相邻两档之间按这个比值线性插值。" + ("时间的轴按对数插值。" if any(a in AGE_T for a in show) else ""), "",
              "| 线 | " + " | ".join(show) + " |", "|" + "---|" * (1 + len(show))]
    for k in keys:
        parts.append(f"| {k} | " + " | ".join(crossing(lines[k], a) for a in show) + " |")
    for axis in per_axis:
        parts += ["", f"## {axis} 轴每一档的掉幅(准确率 / 整句,百分点,以基准计;括号里是过判据的种子数)", "", table_axis(lines, keys, axis)]
    Path(args.out).write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\n".join(parts[:8 + len(keys)]))


if __name__ == "__main__":
    main()
