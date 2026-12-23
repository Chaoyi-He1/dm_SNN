"""导线电阻的增益校准要多大的增益:每一块每个输出的信号剩下几成(不校准时实际对名义的回归斜率,校准的增益 = 1 / 斜率)。
只算电路,不评估模型:种子 0、器件没有误差,嵌入表一次只有一行有输入。门的偏置只有一行,不算在内。

    .venv/bin/python experiments/diag/wire_gain.py --out results/stress/wire/gain.json
    .venv/bin/python experiments/diag/wire_gain.py --points l64co=0.55,end64co=500 --out results/stress/wire_layout/gain.json      # stress4.py 里的轴,只取导线那几项
"""
import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[2]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.stress4 import AXES, IDEAL, Int4CircuitLM, get_device, load_env, load_model  # noqa: E402


def matrices(ckt):
    """(名字, 等效权重 [输出, 输入]);嵌入表转成 [输出, token]。"""
    for i, s in enumerate(ckt.sims):
        for k, x in s.xb.items():
            yield f"synapse {i}.{k}", x.W_eff
    yield "head", ckt.head_xb.W_eff
    yield "embedding", ckt.emb_xb.W_eff.T


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/wire/gain.json")
    ap.add_argument("--points", default=None, help="<轴>=<大小>,逗号分隔;不给时是 32、64、128 见方 × 1、3 Ω")
    args = ap.parse_args()
    if args.points:
        pts = {}
        for q in args.points.split(","):
            a, v = q.split("=")
            f = AXES[a][1](float(v))
            pts[q] = {k: getattr(f, k) for k in ("r_wire", "wire_row", "wire_drive", "wire_clamp", "tile", "emb_open")}
    else:
        pts = {f"S={S} r={r}": dict(r_wire=r, tile=S, emb_open=True) for S in (32, 64, 128) for r in (1.0, 3.0)}
    dev, out = get_device(), {}
    _, sl, _, _ = load_env()
    for line, run in (("BR8_8k_abs2", "results/noise4/BR8_s0_abs2_8k"), ("TC4_abs2x4", "results/stress/train/TC4_s0_abs2_x4_b64"),
                      ("TC4W_abs2x4", "results/stress/train/TC4W_s0_abs2_x4_b64"), ("BR8W_abs2x4", "results/stress/train/BR8W_s0_abs2_x4_b64")):
        m, _, _ = load_model(Path(run) / "model.pt", sl, dev)
        packed = torch.load(Path(run) / "int4.pt", map_location="cpu")
        for name, kw in pts.items():
            e, S = replace(IDEAL, side=True, **kw), kw["tile"]
            raw, cal = (dict(matrices(Int4CircuitLM(m, packed, replace(e, tile_cal=c), 0))) for c in (False, True))
            sl_all, rows = [], {}
            for k in raw:
                a, b = raw[k].double(), cal[k].double()
                s = [torch.where(b[:, i:i + S].abs() > 1e-9, a[:, i:i + S] / b[:, i:i + S], torch.nan).nanmedian(1).values
                     for i in range(0, a.shape[1], S)]
                s = torch.cat(s); s = s[~s.isnan()]
                rows[k] = dict(min=s.min().item(), median=s.median().item(), max=s.max().item(), n=len(s))
                sl_all.append(s)
            s = torch.cat(sl_all)
            q = torch.quantile(s, torch.tensor([0.001, 0.01, 0.5], dtype=s.dtype, device=s.device)).tolist()
            out[f"{line} {name}"] = dict(n=len(s), min=s.min().item(), q001=q[0], q01=q[1], median=q[2], max=s.max().item(), by_matrix=rows)
            print(f"{line} {name}: 剩下 {s.min():.2f} / {q[1]:.2f} / {q[2]:.2f}(最小 / 1% / 中位),增益最大 {1 / s.min():.2f} 倍", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
