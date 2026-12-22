"""PCM 漂移补偿之后还剩多少权重误差,来自哪里:只算电导,不评估模型。4 个模型的种子 0,各矩阵(含嵌入表、输出头、门)的全部权重合在一起,
误差 = 补偿后的有效码 − 名义码,占电导窗的百分比,均方根。每个矩阵一个增益(PCM 用绝对值的平均,HERMES 用对名义码的回归斜率,和电路评估的主要结果相同)。
三种:只有均值随电导变(器件间没有差异)、只有器件间差异(所有器件的漂移指数均值相同)、两者都有;再加带 2% 编程误差的、整套公开模型的。
设计 2026-12-21 23:30 PT 补充。

    .venv/bin/python experiments/diag/aging_rms.py --out results/stress/aging/rms.json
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

import toy_demo.circuit_int4 as ci                                            # noqa: E402  先导入 toy_demo,snn_spec 才来自同一代码树
import snn_spec.circuit as sc                                                 # noqa: E402
from experiments.stress4 import IDEAL, get_device, load_env, load_model       # noqa: E402
from snn_spec.aging import PCM_T, aged, drift_exponent                        # noqa: E402

TIMES = (("1 小时", 3600.0), ("1 天", 86400.0), ("1 周", 604800.0), ("30 天", 2592000.0), ("1 年", 31536000.0))
CASES = ("state", "device", "both", "both+2%", "full")


def codes(m, packed):
    """[(名义码, 电导窗的级数)]:电路里每一个按器件建模的 crossbar。"""
    got = []

    class Rec(sc.CrossbarModel):
        def __init__(self, W, **kw):
            if kw.get("step") is not None:
                got.append((W.detach().float() / kw["step"], float(kw["n_full"])))
            super().__init__(W, **kw)

    old = sc.CrossbarModel
    sc.CrossbarModel = ci.CrossbarModel = Rec
    try:
        ci.Int4CircuitLM(m, packed, replace(IDEAL, side=True), 0)
    finally:
        sc.CrossbarModel = ci.CrossbarModel = old
    return got


def residual(n, n_full, chip, case, x, gen):
    """补偿后的误差(占电导窗的比例)。"""
    g_off = n_full * sc.G_OFF_RATIO
    g_on = n_full + g_off
    rn = lambda: torch.randn(n.shape, generator=gen, device=n.device)
    if case == "both+2%":
        prog = sc.program_pair(n, n_full, 0.02, "abs", gen=gen, split=True)
    elif case == "full":
        prog = sc.program_pair(n, n_full, 1.0, chip, gen=gen, split=True)
    else:
        prog = (n.clamp(min=0) + g_off, (-n).clamp(min=0) + g_off)
    now = []
    for g, s in zip(prog, (n, -n)):
        g, t = g / g_on, (s.clamp(min=0) + g_off) / g_on
        if case == "device":                                                  # 均值用按 |码| 加权的平均,所有器件相同
            mu, sd = drift_exponent(chip, t)
            mu = (drift_exponent(chip, (n.abs() + g_off) / g_on)[0] * n.abs()).sum() / n.abs().sum()
            t0 = PCM_T[chip][0]
            now.append(g * ((x + t0) / t0) ** -(mu + sd * rn()).abs() * g_on)
        else:
            now.append(aged(g, t, chip + {"state": "_mean", "full": "_full"}.get(case, ""), x, rn(), rn()) * g_on)
    w = now[0] - now[1]
    if chip == "pcm":
        k = (prog[0] - prog[1]).abs().sum() / w.abs().sum()
    else:
        k = (n * n).sum() / (w * n).sum()
    return (w * k - n) / n_full, k.item()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/aging/rms.json")
    args = ap.parse_args()
    dev, out = get_device(), {}
    _, sl, _, _ = load_env()
    for line, run in (("BR8_8k_abs2", "results/noise4/BR8_s0_abs2_8k"), ("TC4_abs2x4", "results/stress/train/TC4_s0_abs2_x4_b64"),
                      ("TC4W_abs2x4", "results/stress/train/TC4W_s0_abs2_x4_b64"), ("BR8W_abs2x4", "results/stress/train/BR8W_s0_abs2_x4_b64")):
        m, _, _ = load_model(Path(run) / "model.pt", sl, dev)
        mats = [(n, f) for n, f in codes(m, torch.load(Path(run) / "int4.pt", map_location="cpu")) if n.abs().sum() > 0]
        for chip in PCM_T:
            for case in CASES:
                row = {}
                for name, x in TIMES:
                    gen = torch.Generator(device=dev).manual_seed(0)
                    r = [residual(n, f, chip, case, x, gen) for n, f in mats]
                    e = torch.cat([a.flatten() for a, _ in r])
                    row[name] = dict(rms=100 * e.pow(2).mean().sqrt().item(), gain_max=max(k for _, k in r))
                out[f"{line} {chip} {case}"] = row
                print(f"{line:12s} {chip:6s} {case:8s} " + "  ".join(f"{k} {v['rms']:5.2f}%" for k, v in row.items()), flush=True)
        out[f"{line} n_weights"] = sum(n.numel() for n, _ in mats)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
