"""几个用公式就能算的要求:一个阈值合多少电荷、膜电容要多大、把运放接成积分器要多大带宽(设计 2026-12-29-delay-design.md 改正第 4 条)。

    .venv/bin/python experiments/delay/requirements.py --out results/delay/requirements.json

一级 ΔG 在 0.2 V 下是 2.83 µA。输入 1 = N 个脉冲(N 是这一级的读窗数:T,W2 是 T²),一个脉冲在一级 ΔG 上放 2.83 µA·t_w,所以一个阈值的电荷 Q = (θ/step)·N·2.83 µA·t_w。
运放积分器的钳位电阻 R = V_θ / (2π·f·Q)(f 是单位增益带宽,V_θ 是阈值的电压),要不超过表 6 下半"64,只有钳位"的上限,取三个种子里阈值最小(要求最高)的神经元。
没算:几个小块共用一个积分器(要求再乘小块数)、阵列的寄生电容。
"""
import argparse
import json
import sys
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.beam_eval import load_model                         # noqa: E402
from experiments.convert_lab import get_device, load_env             # noqa: E402
from snn_spec.circuit import G_WINDOW, BehavioralBlock               # noqa: E402
from snn_spec.delay import V_READ                                    # noqa: E402
from toy_demo.circuit_int4 import code_steps                         # noqa: E402

MATRIX = dict(q="attn.Wq", k="attn.Wk", v="attn.Wv", out="attn.Wo", g="ffn.W1", u="ffn.W3", y2="ffn.W2")
# 钳位电阻的上限(Ω):results/stress/README.md 表 6 下半,"64,只有钳位" / "64 + 校准,只有钳位"
CLAMP = {"TC4W_abs4r5x4": (50, 500), "TC4W_abs6r5x4": (50, 500), "TC4W_abs2x4": (50, 500), "TC4_abs2x4": (20, 500), "BR8W_abs2x4": (20, 200), "BR8_8k_abs2": (None, 50)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--v-theta", type=float, default=0.5, help="阈值的电压(V)")
    args = ap.parse_args()
    dev, (_, sl, _, _) = get_device(), load_env()
    lines = {}
    for line in CLAMP:
        model, train = line.split("_", 1)
        q = {}
        for s in range(3):
            run = Path(json.loads((STEP2 / f"results/stress/eval/{model}_s{s}_{train}.json").read_text(encoding="utf-8"))["run"])
            m = load_model(run / "model.pt", sl, dev)[0]
            steps = code_steps(m, torch.load(run / "int4.pt", map_location="cpu"))
            for i, b in enumerate(m.blocks):
                sim = BehavioralBlock(b)
                for n, w in MATRIX.items():
                    top = sim.levels["g"] * sim.levels["u"] if n == "y2" else sim.levels["pre"] if n == "out" else sim.levels["m1" if n in "qkv" else "m2"] if sim.digital_residual \
                        else sim.levels["q_in1" if n in "qkv" else "q_in2"]
                    # 输入 1 = top 个脉冲,一个脉冲在一级 ΔG 上放 2.83 µA × t_w;mA = 一个阈值的电荷 / 读窗
                    q.setdefault(w, []).append(sim.neu[n].thr / steps[f"blocks.{i}.{w}.weight"][0] * top * V_READ * G_WINDOW / 7 * 1e3)
        lo, hi = min(min(v) for v in q.values()), max(max(v) for v in q.values())
        need = lambda r, tw: None if r is None else args.v_theta / (2 * torch.pi * r * lo * 1e-3 * tw) / 1e6
        lines[line] = dict(charge_per_threshold_over_window_mA={k: [round(min(v), 3), round(max(v), 3)] for k, v in q.items()}, range_mA=[lo, hi],
                           by_window=[dict(t_read_ns=tw, charge_pC=[lo * tw, hi * tw], cap_pF_1to1=[lo * tw / args.v_theta, hi * tw / args.v_theta],
                                           opamp_MHz_uncalibrated=need(CLAMP[line][0], tw * 1e-9), opamp_MHz_calibrated=need(CLAMP[line][1], tw * 1e-9)) for tw in (100, 50, 20, 10)])
        print(line, "Q/t_w (mA)", round(lo, 3), round(hi, 3), [{k: (v if v is None else [round(x, 1) for x in v] if isinstance(v, list) else round(v, 1)) for k, v in r.items()} for r in lines[line]["by_window"]])
    Path(args.out).write_text(json.dumps(dict(v_theta=args.v_theta, clamp_limits_ohm=CLAMP, lines=lines), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
