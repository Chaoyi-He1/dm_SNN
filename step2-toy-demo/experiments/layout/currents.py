"""小块里每条位线、行线的真实电流:6 条主要的线 × 3 个种子,芯片上的全部 crossbar(7 个突触矩阵 × 2 个块、两个门的权重、输出头、嵌入表)的全部小块,
256 个句子里全部有目标的位置的全部读窗。理想导线、没有误差。门的偏置只有一行,一条位线最多一个单元的电流(0.02 mA),没有算。

    CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/layout/currents.py --out results/layout/currents.json [--pos 1000000]

电流 = 0.2 V × Σ 有输入的行的电导(带输入的符号)。一个权重占相邻两条位线(正、负)。小块 = 64 行 × 64 条位线;另算位线只有 32 行的。
    peak 最大的瞬时 |I|;mean 一条位线 |I| 在读窗上的平均,取最大的一条(直流上限管的是平均;只算这个矩阵有输入的读窗);
    lines_over 平均超过某个电流的位线有几条(每个种子),lines 位线总数。
行线电流 = 那一行有输入时 64 个单元电导之和 × 0.2 V(和读窗无关);平均再乘上这一行有输入的读窗占多少。
"""
import argparse
import json
import sys
from pathlib import Path

import torch

CWD, STEP2 = Path.cwd(), Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.diag.wire_check import sample, windows              # noqa: E402  (导入时会切到 step2-toy-demo 目录)
from experiments.spice.crossbar import V_READ                        # noqa: E402
from experiments.stress4_readout_tables import NAMES                 # noqa: E402
from snn_spec.circuit import G_OFF_RATIO, G_WINDOW                   # noqa: E402

COLS = 32                                                            # 一个小块的一行放几个权重(64 个单元)
TOP = ("bit_peak", "bit_mean", "row_peak", "row_mean")


def tile_currents(win, codes, full, marks, rows=64):
    """win [读窗, 行] ∈ {−1, 0, 1},codes [输出, 行] → 这个矩阵全部小块的位线、行线电流(mA)。"""
    dG, g0 = G_WINDOW / full * V_READ * 1e3, full * G_OFF_RATIO
    out = dict(windows=len(win), lines=0, lines_over=[0] * len(marks), bit_peak=0.0, bit_peak_codes=0, bit_mean=0.0, row_peak=0.0, row_mean=0.0)
    for r0 in range(0, codes.shape[1], rows):
        w, c = win[:, r0:r0 + rows], codes[:, r0:r0 + rows]
        for s in (1, -1):
            x = (s * c).clamp(min=0)
            a = ((w @ (x + g0).T) * dG).abs()                       # [读窗, 输出]
            peak, mean = a.max(0).values, a.mean(0)
            if peak.max().item() > out["bit_peak"]:
                out.update(bit_peak=peak.max().item(), bit_peak_codes=int(x[peak.argmax()].sum()))
            out["bit_mean"] = max(out["bit_mean"], mean.max().item())
            out["lines"] += len(mean)
            out["lines_over"] = [n + int((mean > m).sum()) for n, m in zip(out["lines_over"], marks)]
    on = win.abs().mean(0)                                          # 每行有输入的读窗占多少
    for o0 in range(0, codes.shape[0], COLS):
        c = codes[o0:o0 + COLS]
        row = (c.abs().sum(0) + 2 * g0 * len(c)) * dG
        out["row_peak"] = max(out["row_peak"], (row * (on > 0)).max().item())
        out["row_mean"] = max(out["row_mean"], (row * on).max().item())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pos", type=int, default=10 ** 6, help="最多抽多少个位置(默认全部)")
    ap.add_argument("--marks", default="0.1876,0.2948", help="lines_over 用的电流(mA),默认是双指单元最小、最宽位线的直流上限")
    args = ap.parse_args()
    marks = [float(m) for m in args.marks.split(",")]
    out = dict(marks_mA=marks, lines={})
    for line, name in NAMES.items():
        model, train = line.split("_", 1)
        seeds = []
        for s in range(3):
            run = json.loads((STEP2 / f"results/stress/eval/{model}_s{s}_{train}.json").read_text(encoding="utf-8"))["run"]
            T, mats, emb, tok = sample(STEP2 / run, args.pos, more=True)
            todo = {n: (windows(x, T, n), c, 7) for n, (x, c) in mats.items()}
            hot = tok[:args.pos]                                    # 嵌入表一次一行有输入:每个位置一个读窗,行 = token
            todo["emb"] = (torch.nn.functional.one_hot(hot.long(), len(emb)).double(), emb.T, T)
            seeds.append({n: {f"rows{k}": tile_currents(w, c, f, marks, k) for k in (64, 32)} for n, (w, c, f) in todo.items()})
        res = dict(name=name, positions=len(hot))
        for k in ("rows64", "rows32"):
            res[k] = {t: max(m[k][t] for r in seeds for m in r.values()) for t in TOP}
            res[k]["by_seed"] = [dict({t: max(m[k][t] for m in r.values()) for t in TOP}, bit_peak_at=max(r, key=lambda n: r[n][k]["bit_peak"]), bit_mean_at=max(r, key=lambda n: r[n][k]["bit_mean"]),
                                      bit_peak_codes=max((m[k] for m in r.values()), key=lambda m: m["bit_peak"])["bit_peak_codes"],
                                      lines=sum(m[k]["lines"] for m in r.values()), lines_over=[sum(m[k]["lines_over"][i] for m in r.values()) for i in range(len(marks))]) for r in seeds]
        out["lines"][line] = dict(res, matrices=seeds)
        print(line, json.dumps({k: v for k, v in res.items()}, ensure_ascii=False), flush=True)
    (CWD / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
