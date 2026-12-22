"""导线电阻让信号变小时,读噪声的相对大小要跟着变大:N1 的读噪声是输出的 1%,线电阻的评估里仍按变小后的输出的 1% 算。
这里改成每个输出的读噪声标准差 = 1% / 斜率(斜率 = 不校准时这个输出实际对名义的回归斜率,即信号剩下几成),其余(同一块芯片、同一批随机数)不变,重算指定的点。
--scale all(2026-12-22 10:10 PT 补充,只用于带校准的切法):校准把信号放大 1 / 斜率 倍,由这个输出驱动的神经元的阈值失配、嵌入表后面比较器的失调也放大同样的倍数。

    .venv/bin/python experiments/diag/wire_noise.py --eval results/stress/wire --points w64o=1.0,w128co=0.5 [--lines TC4_abs2x4,...] [--out ...]

运行、基准、芯片从 --eval 里同名结果文件读;原来的数也取自那里。一行 = 一个种子的一个点。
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

from experiments.stress4 import (AXES, IDEAL, Int4CircuitLM, eval_sets, evaluate_chip, get_device, load_env, load_model,  # noqa: E402
                                 summarise, with_ref)
from snn_spec.circuit import CrossbarModel                         # noqa: E402
from toy_demo.circuit_int4 import Errors                           # noqa: E402


DRIVES = dict(Wq="q", Wk="k", Wv="v", Wo="out", W1="g", W3="u", W2="y2")          # 突触矩阵 → 它驱动的神经元(注意力读出的 pre 由 gain cell 驱动,不经过校准)


def crossbars(ckt):
    """芯片上所有 crossbar,顺序固定。"""
    out = []
    for s in ckt.sims:
        out += list(s.xb.values()) + [x for pair in s.gates.xb.values() for x in pair]
    return out + [ckt.head_xb, ckt.emb_xb]


def noisy(self, y):
    if self.read_noise:
        y = y * (1.0 + self.read_noise * getattr(self, "noise_scale", 1.0) * torch.randn(y.shape, generator=self.gen, device=y.device))
    return y


@torch.no_grad()
def scaled_chip(m, packed, e, seed, ideal, scale="read"):
    if scale == "all" and not e.tile_cal:
        raise ValueError("--scale all 只用于带校准的切法:不校准时信号没有放大")
    ckt = Int4CircuitLM(m, packed, e, seed)
    raw = Int4CircuitLM(m, packed, replace(e, tile_cal=False), seed) if e.tile_cal else ckt
    for x, r, n in zip(crossbars(ckt), crossbars(raw), crossbars(ideal)):
        dim = 0 if x is ckt.emb_xb else 1                         # 嵌入表 [token, 输出],其余 [输出, 输入]
        a, b = r.W_eff.double(), n.W_eff.double()
        p = (b * b).sum(dim)
        slope = torch.where(p > 0, (a * b).sum(dim) / p.clamp(min=1e-30), torch.ones_like(p)).clamp(min=0.05, max=1.0)
        x.noise_scale = (1.0 / slope).float()
    if scale == "all":
        for sim in ckt.sims:
            for w, n in DRIVES.items():
                nn, k = sim.neu[n], sim.xb[w].noise_scale
                if getattr(nn, "sigma", 0.0):
                    nn.init_state((1, k.numel()), k.device)             # 先抽好这块芯片的失配(按同一个种子,只抽一次),再放大
                    nn.th = nn.thr * (1.0 + (nn.th / nn.thr - 1.0) * k)
        ckt.errors = replace(ckt.errors, offset=e.offset * ckt.emb_xb.noise_scale)      # 每个输出一个倍数
    return ckt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", default="results/stress/wire")
    ap.add_argument("--points", required=True, help="<轴>=<大小>,逗号分隔(其余误差在 N1 值)")
    ap.add_argument("--lines", default="", help="线名(模型_训练),逗号分隔;默认全部")
    ap.add_argument("--chips", type=int, default=None, help="默认同结果文件")
    ap.add_argument("--scale", choices=("read", "all"), default="read", help="read = 只放大读噪声;all = 阈值失配和比较器的失调也放大")
    ap.add_argument("--seeds", default="", help="只算这些种子,逗号分隔;默认全部")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    CrossbarModel.noisy = noisy
    dev = get_device()
    _, sl, demo, tokens = load_env()
    out = json.loads(Path(args.out).read_text(encoding="utf-8")) if args.out and Path(args.out).exists() else {}
    want = [w for w in args.lines.split(",") if w]
    for f in sorted(Path(args.eval).glob("*_s?_*.json")):
        model, seed_name, train = f.stem.split("_", 2)
        line = f"{model}_{train}"
        if (want and line not in want) or (args.seeds and seed_name[1:] not in args.seeds.split(",")):
            continue
        old = json.loads(f.read_text(encoding="utf-8"))
        m, cfg, _ = load_model(Path(old["run"]) / "model.pt", sl, dev)
        packed = torch.load(Path(old["run"]) / "int4.pt", map_location="cpu")
        sets, ideal = eval_sets(sl, cfg), Int4CircuitLM(m, packed, Errors(side=True), 0)
        n = args.chips or old["chips"]
        for pt in args.points.split(","):
            axis, v = pt.split("=")
            key = f"{f.stem} {axis}={float(v)}"
            if key in out:
                continue
            row = old["rows"][f"{axis}={float(v)}"]
            e = AXES[axis][1](float(v))
            chips = [evaluate_chip(scaled_chip(m, packed, e, old["chip_seed"] + s, ideal, args.scale), sl, cfg, demo, sets, tokens) for s in range(n)]
            new = with_ref(summarise(chips, old["ideal"]), old["ref_ideal"])
            was = with_ref(summarise(row["chips"][:n], old["ideal"]), old["ref_ideal"])
            keep = ("ref_acc_drop_pt", "ref_recall_drop_pt", "ref_meets")
            out[key] = dict(chips=n, as_run={k: was[k] for k in keep}, noise_scaled={k: new[k] for k in keep})
            print(key, f"掉 {was['ref_acc_drop_pt']:.2f} / {was['ref_recall_drop_pt']:.2f} → {new['ref_acc_drop_pt']:.2f} / {new['ref_recall_drop_pt']:.2f}",
                  "过" if new["ref_meets"] else "不过", "" if new["ref_meets"] == was["ref_meets"] else "  ← 判定变了", flush=True)
            if args.out:
                Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
