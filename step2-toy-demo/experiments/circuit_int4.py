"""4 bit 模型在器件误差下的评估(设计 docs/superpowers/specs/2026-12-15-circuit-4bit-design.md,电路 toy_demo/circuit_int4.py)。

在 step2-toy-demo 目录执行(任意 cwd 也可,脚本自行切换):
    .venv/bin/python experiments/circuit_int4.py --run results/quant4/BR8_s1_int4 --mode configs --chips 10  # CONFIGS 里的全部配置
    .venv/bin/python experiments/circuit_int4.py --run results/quant4/BR8_s1_int4 --mode only    # 每次只开一项(N1_low 的值)
    .venv/bin/python experiments/circuit_int4.py --run results/quant4/BR8_s1_int4 --mode without # 每次只关一项(N1_low)
    .venv/bin/python experiments/circuit_int4.py --run results/quant4/BR8_s1_int4 --mode knobs   # 其余理想,单项逐级加大
运行目录里有 int4.pt 时按整数码编程,没有时(浮点对照)电导连续可调、满量程 max|W|。
每个配置、每块芯片(种子)报:token 准确率(整份切片,电路自己算门)、整句贪心背对率(3277 句)、demo。结果写 --out/<运行名>.<模式>.json。
"""
import argparse
import json
import os
import statistics as st
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.beam_eval import beam_by_length, eval_sets, load_model       # noqa: E402
from experiments.convert_lab import get_device, load_env                      # noqa: E402
from toy_demo import weight_quant as wq                                       # noqa: E402
from toy_demo.circuit_int4 import CONFIGS, IDEAL, Int4CircuitLM               # noqa: E402
from toy_demo.train import teacher_forced_metrics                             # noqa: E402

ACC_MARGIN_PT, RECALL_MARGIN_PT = 0.5, 2.0
# 误差项:名字 -> 这一项涉及的字段
PARTS = {"编程误差": ("sigma_g", "prog"), "读噪声": ("read_noise", "emb_read_noise"), "状态阵列": ("write_err", "read_err", "eps_hold"),
         "比较器失调": ("offset",), "神经元阈值失配": ("thr_sigma",)}
# 单项扫描(其余理想)。编程误差按整个电导窗的比例,两种映射各扫一遍;读噪声、阈值失配直接给相对信号的值
KNOBS = {"sigma_g_full": [0.01, 0.02, 0.04, 0.06, 0.08, 0.12], "sigma_g_low": [0.01, 0.02, 0.03, 0.04, 0.06, 0.08],
         "read_noise": [0.01, 0.02, 0.05, 0.10, 0.20], "thr_sigma": [0.01, 0.02, 0.05, 0.10, 0.15],
         "state": [0.01, 0.02, 0.05, 0.10, 0.20], "offset": [0.02, 0.04, 0.06, 0.08, 0.12],
         "stuck": [0.0002, 0.0005, 0.001, 0.002, 0.005], "gain": [0.90, 0.95, 0.98, 1.02, 1.05], "adc_bits": [8, 7, 6, 5]}


def knob_errors(knob, v):
    if knob.startswith("sigma_g"):
        return replace(IDEAL, sigma_g=v, prog="abs", mapping=knob.rsplit("_", 1)[1], side=True)
    if knob == "state":
        return replace(IDEAL, write_err=v, read_err=v)
    return replace(IDEAL, **{knob: v}, side=knob in ("read_noise", "stuck", "gain"))


def only(base, part):
    return replace(IDEAL, mapping=base.mapping, side=base.side, **{f: getattr(base, f) for f in PARTS[part]})


def without(base, part):
    return replace(base, **{f: getattr(IDEAL, f) for f in PARTS[part] if f != "prog"})


def jobs(mode, base_name):
    base = CONFIGS[base_name]
    if mode == "configs":
        return dict(CONFIGS)
    if mode == "only":
        return {f"只有{p}": only(base, p) for p in PARTS}
    if mode == "without":
        return {"全部": base, **{f"去掉{p}": without(base, p) for p in PARTS}}
    return {f"{k}={v}": knob_errors(k, v) for k, vs in KNOBS.items() for v in vs}


def evaluate_chip(ckt, sl, cfg, demo, sets, tokens):
    r = teacher_forced_metrics(ckt, tokens, chunk=1024)
    n, idx = cfg.demo_prefix_len, sets["unique"]
    out = beam_by_length(ckt, [sl.ids[i][:n] for i in idx], 1, cfg.max_new_tokens, 0.0, 2048)
    d = beam_by_length(ckt, [x["prefix"] for x in demo], 1, cfg.max_new_tokens, 0.0, 64)
    return dict(token_acc=r["token_acc"], ppl=r["ppl"], recall=sum(o == sl.ids[i][n:] for i, o in zip(idx, out)) / len(idx),
                demo=sum(o == list(x["target"]) for o, x in zip(d, demo)))


def summarise(chips, ideal):
    acc, rec = [c["token_acc"] for c in chips], [c["recall"] for c in chips]
    s = dict(acc_mean=st.mean(acc), acc_min=min(acc), acc_sd=st.stdev(acc) if len(acc) > 1 else 0.0,
             recall_mean=st.mean(rec), recall_min=min(rec), demo_all=sum(c["demo"] == 5 for c in chips), n_chips=len(chips))
    if ideal:
        s["acc_drop_pt"] = 100 * (ideal["token_acc"] - s["acc_mean"])
        s["recall_drop_pt"] = 100 * (ideal["recall"] - s["recall_mean"])
        s["meets"] = s["acc_drop_pt"] <= ACC_MARGIN_PT and s["recall_drop_pt"] <= RECALL_MARGIN_PT
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--mode", default="configs", choices=["configs", "only", "without", "knobs"])
    ap.add_argument("--base", default="N1_low", choices=list(CONFIGS), help="only / without 以哪个配置的值为准")
    ap.add_argument("--chips", type=int, default=5)
    ap.add_argument("--chip-seed", type=int, default=100, help="第一块芯片的种子;100 起用于报告,200 起只用于选超参")
    ap.add_argument("--only-configs", default=None, help="configs 模式只跑这些配置,逗号分隔")
    ap.add_argument("--clip", action="store_true", help="浮点模型先裁剪权重的量程再编程(对照)")
    ap.add_argument("--out", default="results/circuit4")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    dev = get_device()
    _, sl, demo, tokens = load_env()
    run = Path(args.run)
    m, cfg, info = load_model(run / "model.pt", sl, dev)
    packed = torch.load(run / "int4.pt", map_location="cpu") if (run / "int4.pt").exists() else None
    if args.clip:                                          # 没量化的模型:每个张量裁到 ±7·(MSE 最优的 int4 步长),其余连续可调
        if packed is not None:
            raise ValueError("--clip 只用于没量化的模型")
        with torch.no_grad():
            for _, mod, attr in wq.weight_tensors(m):
                w = getattr(mod, attr)
                lim = 7 * wq.mse_step(w, 7)
                w.clamp_(-lim, lim)
    sets = eval_sets(sl, cfg)
    go = lambda e, seed: evaluate_chip(Int4CircuitLM(m, packed, e, seed), sl, cfg, demo, sets, tokens)
    ideal = go(IDEAL, 0)
    soft = teacher_forced_metrics(m, tokens, chunk=1024)["token_acc"]
    if abs(soft - ideal["token_acc"]) > 1e-4:
        raise RuntimeError(f"理想电路 {ideal['token_acc']} 与软件 {soft} 不一致")
    out = Path(args.out) / (f"{run.name}.{args.mode}.json" if args.mode in ("configs", "knobs") else f"{run.name}.{args.mode}.{args.base}.json")
    if args.clip:
        out = out.with_name(out.name.replace(run.name, run.name + "_clip", 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    res = dict(run=str(run), kind=info["kind"], levels=info["levels"], quantised=packed is not None, base=args.base,
               software_acc=soft, ideal=ideal, rows={})
    for name, e in jobs(args.mode, args.base).items():
        if name == "ideal" or (packed is None and name not in ("N0", "N1_full")):
            continue
        if args.mode == "configs" and args.only_configs and name not in args.only_configs.split(","):
            continue
        t0 = time.time()
        chips = [go(e, args.chip_seed + s) for s in range(args.chips)]
        res["rows"][name] = dict(errors=asdict(e), chips=chips, summary=summarise(chips, ideal), seconds=round(time.time() - t0, 1))
        s = res["rows"][name]["summary"]
        print(f"{run.name} {name}: acc {ideal['token_acc']:.4f} -> {s['acc_mean']:.4f} (min {s['acc_min']:.4f}, 掉 {s['acc_drop_pt']:.2f}) "
              f"整句 {ideal['recall']:.3f} -> {s['recall_mean']:.3f} (掉 {s['recall_drop_pt']:.1f}) demo {s['demo_all']}/{s['n_chips']} "
              f"{'过' if s['meets'] else '不过'}", flush=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
