"""读回微调的诊断 3(审计代理写的,原样收进来,只改了路径):输出头的编程误差占多少。
结果见 results/readback/pilot/diag.txt。在 step2-toy-demo 下:.venv/bin/python experiments/diag/readback4_head.py --chip 200

Pilot pipeline (S500, lr 1e-3, N1_full prog 0.04, pilot seeds) on one chip; then evaluate the final chip with the head's
programming error removed (head W_eff replaced by nominal codes x step), and the same for the un-fine-tuned chip."""
import argparse, json, sys, time
from pathlib import Path
import os
import torch
STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))
os.chdir(STEP2)
ap = argparse.ArgumentParser(); ap.add_argument("--chip", type=int, default=200); ap.add_argument("--point", default="prog=0.04")
a = ap.parse_args(); sys.argv = ["x"]
import experiments.readback4 as rb
from experiments.beam_eval import load_model, eval_sets
from experiments.circuit_int4 import evaluate_chip
from experiments.convert_lab import get_device, load_env
from experiments.stress4 import stress_jobs
from toy_demo.circuit_int4 import Int4CircuitLM, IDEAL
from toy_demo.data import split_inputs_targets
from toy_demo import weight_quant as wq
dev = get_device(); torch.set_num_threads(1)
RUN = Path("results/noise4/BR8_s0_abs2_8k")
_, sl0, _, _ = load_env()
m0, mcfg, info = load_model(RUN / "model.pt", sl0, dev)
cfg, sl, demo, tokens = load_env(**info["sizes"])
sets = eval_sets(sl, mcfg)
probe = split_inputs_targets(tokens[:64].to(dev))[0]
env = (cfg, sl, demo, tokens, probe)
e = stress_jobs()[a.point][2]
class A: pass
args = A(); args.steps, args.lr, args.reads, args.rb_shift, args.mode, args.run = 500, 1e-3, 16, 0, "progressive", str(RUN)
chip = a.chip
m, _, _ = load_model(RUN / "model.pt", sl, dev)
packed = torch.load(RUN / "int4.pt", map_location="cpu")
def ev(pk, head_nominal=False):
    ckt = Int4CircuitLM(m, pk, e, chip)
    if head_nominal:
        ckt.head_xb.W_eff = Int4CircuitLM(m, pk, IDEAL, 0).head_xb.W_eff
    return evaluate_chip(ckt, sl, mcfg, demo, sets, tokens)
out = {"none": ev(packed), "none_head_nominal": ev(packed, True)}
print("none", out["none"]["recall"], "none_head_nominal", out["none_head_nominal"]["recall"], flush=True)
gen = torch.Generator(device=dev).manual_seed(chip * 7919 + 17)
seen, rbv = {}, {}
sts = rb.stages(m)
for k, st in [(k, st) for k, st in enumerate(sts[:-1])]:
    real = rb.realized(Int4CircuitLM(m, packed, e, chip), m)
    names = [n for n in real if rb.stage_of(n) == st]
    rbv.update(rb.read_back(real, names, rb.code_steps(m, packed), e, gen, args.reads))
    seen.update({n: real[n] for n in names})
    packed, inf = rb.finetune(m, packed, rbv, set(sts[:k + 1]), e, args, seed=chip * 10 + k, env=env)
    r = ev(packed); out[f"after_{st}"] = r
    print(st, inf, r["recall"], flush=True)
out["final_head_nominal"] = ev(packed, True)
print("RESULT", json.dumps({k: (v["token_acc"], v["recall"]) for k, v in out.items()}), flush=True)
