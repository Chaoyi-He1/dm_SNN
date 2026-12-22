"""64 见方小块里每条位线、行线的真实电流:6 条主要的线 × 3 个种子,全部矩阵的全部小块,抽样位置上的全部读窗。理想导线、没有误差。

    CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/layout/currents.py --out results/layout/currents.json [--pos 200]

电流 = 0.2 V × Σ 有输入的行的电导(带输入的符号)。一个权重占相邻两条位线(正、负)。只看有输入的读窗。
    peak 最大的瞬时 |I|;mean 一条位线 |I| 在读窗上的平均,取最大的一条(直流上限管的是平均);share_over 超过某个电流的 (读窗, 位线) 占多少。
行线电流 = 那一行有输入时 64 个单元电导之和 × 0.2 V(和读窗无关),平均再乘上这一行有输入的读窗占多少。
"""
import argparse
import json
import sys
from pathlib import Path

CWD, STEP2 = Path.cwd(), Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.diag.wire_check import sample, windows              # noqa: E402  (导入时会切到 step2-toy-demo 目录)
from experiments.spice.crossbar import V_READ                        # noqa: E402
from experiments.stress4_readout_tables import NAMES                 # noqa: E402
from snn_spec.circuit import G_OFF_RATIO, G_WINDOW                   # noqa: E402

TILE = 64


def tile_currents(win, codes, full, mark):
    """win [读窗, 行] ∈ {−1, 0, 1},codes [输出, 行] → 这个矩阵全部小块的位线、行线电流(mA)。"""
    dG, g0 = G_WINDOW / full * V_READ * 1e3, full * G_OFF_RATIO
    out = dict(bit_peak=0.0, bit_mean=0.0, bit_net_mean=0.0, row_peak=0.0, row_mean=0.0, over=0, total=0)
    for r0 in range(0, codes.shape[1], TILE):
        w, c = win[:, r0:r0 + TILE], codes[:, r0:r0 + TILE]
        g = [(s * c).clamp(min=0) + g0 for s in (1, -1)]
        for x in g:
            cur = (w @ x.T) * dG                                    # [读窗, 输出]
            a = cur.abs()
            if a.max().item() > out["bit_peak"]:
                out.update(bit_peak=a.max().item(), bit_peak_codes=int((c * (1 if x is g[0] else -1)).clamp(min=0)[a.max(0).values.argmax()].sum()))
            out["bit_mean"] = max(out["bit_mean"], a.mean(0).max().item())
            out["bit_net_mean"] = max(out["bit_net_mean"], cur.mean(0).abs().max().item())
            out["over"] += int((a > mark).sum())
            out["total"] += a.numel()
        on = w.abs().mean(0)                                        # 每行有输入的读窗占多少
        for o0 in range(0, codes.shape[0], TILE // 2):
            row = sum(x[o0:o0 + TILE // 2].sum(0) for x in g) * dG
            out["row_peak"] = max(out["row_peak"], (row * (on > 0)).max().item())
            out["row_mean"] = max(out["row_mean"], (row * on).max().item())
    out["share_over"] = out.pop("over") / out.pop("total")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pos", type=int, default=200, help="抽样多少个位置")
    ap.add_argument("--mark", type=float, default=0.2948, help="share_over 用的电流(mA),默认是双指最宽位线的直流上限")
    args = ap.parse_args()
    out = dict(positions=args.pos, mark_mA=args.mark, tile=TILE, lines={})
    for line, name in NAMES.items():
        model, train = line.split("_", 1)
        rows = []
        for s in range(3):
            run = json.loads((STEP2 / f"results/stress/eval/{model}_s{s}_{train}.json").read_text(encoding="utf-8"))["run"]
            T, mats, emb, tok = sample(STEP2 / run, args.pos)
            res = {n: tile_currents(windows(x, T, n), c, 7, args.mark) for n, (x, c) in mats.items()}
            hot = tok[:args.pos]                                    # 嵌入表一次一行有输入:每个 token 一个读窗,行 = token
            use = hot.unique()
            one = (use[None, :] == hot[:, None]).double()
            res["emb"] = tile_currents(one, emb[use].T, T, args.mark)
            res["emb"]["note"] = "只算抽到的 token 的行"
            rows.append(res)
        top = {k: max(m[k] for r in rows for m in r.values()) for k in ("bit_peak", "bit_mean", "bit_net_mean", "row_peak", "row_mean")}
        top["bit_peak_seeds"] = [max(m["bit_peak"] for m in r.values()) for r in rows]
        top["bit_peak_matrix"] = [max(r, key=lambda n: r[n]["bit_peak"]) for r in rows]
        top["bit_mean_matrix"] = [max(r, key=lambda n: r[n]["bit_mean"]) for r in rows]
        out["lines"][line] = dict(name=name, top=top, seeds=rows)
        print(line, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in top.items()}, flush=True)
    (CWD / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
