"""赢者通吃输出头的摆幅:理想电路上每次读出的最大绝对值和最大的 logit 的分布(平均、99%、99.9%、最大),用来把失调的上限换算成电压。

在 step2-toy-demo 目录执行:
    .venv/bin/python experiments/diag/wta_swing.py --runs <运行目录> ... --out results/stress/wta/swing.json
失调在压力测试里以"每次读出最大绝对值的平均"(wta_ref.fs_mean)为单位;若积分器的摆幅要装下几乎所有读数,摆幅按 99.9% 或最大值设计,
同样的失调占摆幅的比例就小这么多倍。赢者通吃不在乎输的那些,比最低的赢家(每次读出最大 logit 的最小值,top1.min)还低的部分可以饱和,
电压范围只要从最低的赢家装到最大的 logit(top1.max − min(top1.min, 0));二值的线上赢家有时也是负的,所以不能只装正的一端。
都只按理想电路上最后的读数算:有误差的芯片和积分途中(T 个读窗逐步累加)的部分和没有看。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[2]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.beam_eval import load_model                                   # noqa: E402
from experiments.convert_lab import get_device, load_env                       # noqa: E402
from experiments.diag.adc_margin import head_logits                            # noqa: E402
from toy_demo.circuit_int4 import IDEAL, Int4CircuitLM                         # noqa: E402


def dist(x):
    x = x.double()
    return dict(mean=x.mean().item(), min=x.min().item(), p001=torch.quantile(x, 0.001).item(), p99=torch.quantile(x, 0.99).item(),
                p999=torch.quantile(x, 0.999).item(), max=x.max().item())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = get_device()
    _, sl, _, tokens = load_env()
    res = {}
    for run in args.runs:
        m, cfg, info = load_model(Path(run) / "model.pt", sl, dev)
        packed = torch.load(Path(run) / "int4.pt", map_location="cpu")
        y, _ = head_logits(Int4CircuitLM(m, packed, IDEAL, 0), tokens)
        res[run] = dict(amax=dist(y.abs().amax(-1)), top1=dist(y.amax(-1)), top1_pos_share=(y.amax(-1) > 0).float().mean().item(), n=y.shape[0])
        a, t = res[run]["amax"], res[run]["top1"]
        print(f"{run}: |y|max mean {a['mean']:.2f} p99.9 {a['p999']:.2f} max {a['max']:.2f} | top1 mean {t['mean']:.2f} min {t['min']:.2f} "
              f"p99.9 {t['p999']:.2f} max {t['max']:.2f} | winners <= 0: {1 - res[run]['top1_pos_share']:.3f}", flush=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
