"""导线电阻带校准的切法:校准把变小的信号放大,读噪声、阈值失配、比较器的失调也跟着放大之后的上限(设计 2026-12-22 10:10 PT 补充第 4 条)。

    .venv/bin/python experiments/stress4_wire_amp.py                    # 表 6 的切法
    .venv/bin/python experiments/stress4_wire_amp.py --kind inject2     # 表 6 的切法,加宽、注入 4%、6% 和同时注入 5% 读噪声的六条线(同日 14:10、次日 04:45 和 2026-12-27 补充),写 amp_inject.md、amp_scaled_inject.json
    .venv/bin/python experiments/stress4_wire_amp.py --kind layout      # 版图量出来的线、驱动器和钳位的电阻(设计 2026-12-22 14:40、15:10 PT 补充)

把 logs 里 amp_<批>_<线>_s<种子>.json(experiments/diag/wire_noise.py --scale all)合成 wire/amp_scaled.json(芯片 100–109)和 wire_open_recheck/amp_scaled.json(720–739),
并排的比较写 wire/amp.md(--kind layout 时是 wire_layout/、wire_layout_recheck/、wire_layout/amp.md)。每条线只重算了原来的上限和上下各一档:重算的最低一档不过时,上限写成"低于"它。
"""
import argparse
import json
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4_readout_tables import NAMES               # noqa: E402
from experiments.stress4_tables import axis_values, limit, load                 # noqa: E402

INJECT = {"BR8W_abs4x4": "二值加宽,注入 4%", "BR8W_abs6x4": "二值加宽,注入 6%", "TC4W_abs4x4": "三值加宽,注入 4%", "TC4W_abs6x4": "三值加宽,注入 6%", "TC4W_abs4r5x4": "三值加宽,注入 4% + 读噪声 5%", "TC4W_abs6r5x4": "三值加宽,注入 6% + 读噪声 5%"}
LAYOUT = {**NAMES, **{k: INJECT[k] for k in ("TC4W_abs4r5x4", "TC4W_abs6r5x4")}}          # 版图的导线:6 条主要的线、后来推荐的这条(2026-12-23 04:45 PT 补充)和 HERMES 上的可选项(2026-12-27 补充)
KINDS = {
    "table6": ("results/stress/logs/aging3", [("report", "results/stress/wire", "芯片 100–109"), ("recheck", "results/stress/wire_open_recheck", "新芯片 720–739")],
               [("w32co", "32 见方"), ("w64co", "64 见方"), ("w128co", "128 见方"), ("w256co", "256 见方")]),
    "layout": ("results/stress/logs/wire_layout_amp", [("report", "results/stress/wire_layout", "芯片 100–109"), ("recheck", "results/stress/wire_layout_recheck", "新芯片 820–839")],
               [("l64co", "64 见方,位线电阻"), ("l128co", "128 见方,位线电阻"), ("l256co", "256 见方,位线电阻"), ("end64co", "64 见方,驱动器和钳位"), ("drv64co", "64 见方,驱动器"), ("clp64co", "64 见方,钳位"), ("end32co", "32 见方,驱动器和钳位")]),
}


KINDS["inject2"] = ("results/stress/logs/inject2_amp", *KINDS["table6"][1:])


def collect(logs, tag):
    """合并 logs/<tag>_*.json(tag 例如 amp_report)。"""
    out = {}
    for f in sorted(Path(logs).glob(f"{tag}_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        assert not out.keys() & d.keys(), f
        out.update(d)
    return out


def curve(amp, line, axis):
    """-> {大小: [三个种子的行]},按大小排。"""
    model, train = line.split("_", 1)
    pts = {}
    for k, r in amp.items():
        stem, pt = k.split(" ")
        a, v = pt.split("=")
        m, s, t = stem.split("_", 2)
        if (m, t, a) == (model, train, axis):
            pts.setdefault(float(v), {})[s] = r
    return {v: [x for _, x in sorted(rows.items())] for v, rows in sorted(pts.items())}


def amp_limit(c, side="noise_scaled"):
    """-> (上限或 None, 最低一档);所有种子都过、之前的档也都过的最后一档。"""
    last = None
    for v, rows in c.items():
        assert len(rows) == 3, "三个种子没有齐"
        if not all(r[side]["ref_meets"] for r in rows):
            break
        last = v
    return last, min(c)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", choices=list(KINDS), default="table6")
    ap.add_argument("--logs", default=None)
    args = ap.parse_args(argv)
    logs, SETS, TILES = KINDS[args.kind]
    logs, lines, tail = args.logs or logs, {"inject2": INJECT, "layout": LAYOUT}.get(args.kind, NAMES), "_inject" if args.kind == "inject2" else ""
    p = ["# 导线电阻,带校准:电路误差跟着放大之后(experiments/stress4_wire_amp.py 生成)", "",
         "嵌入表没有输入的行断开,其余误差在 N1 值。\"原来\" = 只有信号变小,读噪声按变小后的输出的 1% 算;\"全放大\" = 每个输出的读噪声、它驱动的神经元的阈值失配、嵌入表后面比较器的失调都乘 1 / 斜率(校准的放大倍数)。",
         "只重算了原来的上限和上下各一档。掉幅是准确率 / 整句,百分点,以基准计,三个种子;粗体 = 判定变了。", ""]
    out = {}
    for tag, folder, chips in SETS:
        amp = collect(logs, f"amp_{tag}")
        out[Path(folder, f"amp_scaled{tail}.json")] = amp
        R = load(folder)
        p += [f"## {chips}:上限(Ω),原来 → 全放大", "", "| 线 | " + " | ".join(t for _, t in TILES) + " |", "|" + "---|" * (1 + len(TILES))]
        detail = []
        for line, name in lines.items():
            cells = []
            for a, t in TILES:
                c = curve(amp, line, a) if line in R else {}
                if not c:
                    cells.append("—")
                    continue
                was, (now, low) = limit(R[line], a)[0], amp_limit(c)
                v = [x for x in axis_values(a) if f"{a}={x}" in R[line][0]["rows"]]
                i = -1 if was is None else v.index(was)
                assert all(len(c.get(float(x), [])) == 3 for x in v[max(i, 0):i + 2]), f"上限和下一档的重算没有齐:{line} {a}"
                assert amp_limit(c, "as_run")[0] == was, (line, a)
                last = axis_values(a)[-1]
                top = lambda v: f"<{axis_values(a)[0]:g}" if v is None else f"{'≥' if v == last else ''}{v:g}"
                cells.append(top(was) if now == was else f"{top(was)} → **{f'<{low:g}' if now is None else f'{now:g}'}**")
                f = lambda r, side: f"{r[side]['ref_acc_drop_pt']:.2f}/{r[side]['ref_recall_drop_pt']:.2f}"
                for v, rows in c.items():
                    flip = any(r["as_run"]["ref_meets"] != r["noise_scaled"]["ref_meets"] for r in rows)
                    detail.append(f"| {name} | {t} | {v:g} | " + "、".join(f(r, "as_run") for r in rows) + " | " + ("**" if flip else "") + "、".join(f(r, "noise_scaled") for r in rows) + ("**" if flip else "") + " |")
            if any(c != "—" for c in cells):
                p.append(f"| {name} | " + " | ".join(cells) + " |")
        p += ["", f"### {chips}:逐点", "", "| 线 | 切法 | Ω | 原来 | 全放大 |", "|---|---|---|---|---|", *detail, ""]
    noise = collect(logs, "noise")          # 不校准的切法:只有读噪声按每个输出剩下几成放大(--scale read)
    if noise:
        out[Path(SETS[0][1], "noise_scaled.json")] = noise
        p += ["## 不校准的切法:读噪声不随信号变小(芯片 100–109)", "", "只重算了上限和下一档(第一档就不过的只算第一档)。判定变了的点:", ""]
        flips = [(k, r) for k, r in noise.items() if r["as_run"]["ref_meets"] != r["noise_scaled"]["ref_meets"]]
        p += [f"- {k}:整句掉 {r['as_run']['ref_recall_drop_pt']:.2f} → {r['noise_scaled']['ref_recall_drop_pt']:.2f}" for k, r in flips] or ["- 没有"]
        d = [r["noise_scaled"]["ref_recall_drop_pt"] - r["as_run"]["ref_recall_drop_pt"] for r in noise.values() if r["as_run"]["ref_recall_drop_pt"] < 5]
        p += ["", f"共 {len(noise)} 个点;原来整句掉幅小于 5 的 {len(d)} 个点里,掉幅变了 {min(d):+.2f} 到 {max(d):+.2f} 个百分点。", ""]
    for f, d in out.items():                 # 全部齐了才写,免得把没跑完的数写进去
        f.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path(SETS[0][1], f"amp{tail}.md").write_text("\n".join(p), encoding="utf-8")
    print("\n".join(p))


if __name__ == "__main__":
    main()
