"""读回微调的诊断 2:嵌入表编程后微调(其余段注入 sigma_inj),只看嵌入表的误差能被补回多少(其余段按码精确编程、没有其他误差)。
芯片 200、prog 4%。结果见 results/readback/pilot/diag.txt。
在 step2-toy-demo 下:.venv/bin/python experiments/diag/readback4_emb_ft.py --inj 0.0 --steps 2000"""
import argparse
import sys
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))
from dataclasses import replace
ap = argparse.ArgumentParser(); ap.add_argument("--inj", type=float); ap.add_argument("--steps", type=int, default=500)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--chip", type=int, default=200)
a = ap.parse_args(); sys.argv = ["x"]
sys.path.insert(0, str(STEP2))
import experiments.readback4 as rb
from experiments.beam_eval import load_model, eval_sets
from experiments.circuit_int4 import evaluate_chip
from experiments.convert_lab import get_device, load_env
from experiments.stress4 import stress_jobs
from toy_demo.circuit_int4 import Int4CircuitLM, IDEAL
from toy_demo.data import split_inputs_targets
from pathlib import Path
dev = get_device(); torch.set_num_threads(1)
run = Path("results/noise4/BR8_s0_abs2_8k")
cfg, sl, demo, tokens = load_env()
probe = split_inputs_targets(tokens[:64].to(dev))[0]
e = stress_jobs()["prog=0.04"][2]
m, mcfg, _ = load_model(run / "model.pt", sl, dev); sets = eval_sets(sl, mcfg)
packed = torch.load(run / "int4.pt", map_location="cpu")
real = rb.realized(Int4CircuitLM(m, packed, e, a.chip), m)
def emb_only_eval(m, packed):
    nom = rb.realized(Int4CircuitLM(m, packed, IDEAL, 0), m)
    w = {n: (real[n] if n == "emb.weight" else nom[n]) for n in nom}
    mm, _, _ = load_model(run / "model.pt", sl, dev)
    mm.load_state_dict(m.state_dict())
    rb.prepare(mm, packed, w, set(rb.stages(mm)), IDEAL, probe, thr_only=True); mm.eval()
    with torch.no_grad():
        return evaluate_chip(mm, sl, mcfg, demo, sets, tokens)
r0 = emb_only_eval(m, packed)
class A: pass
args = A(); args.lr, args.steps = a.lr, a.steps
e_inj = replace(e, sigma_g=a.inj)
rbk = rb.read_back(real, ["emb.weight"], rb.code_steps(m, packed), e, torch.Generator(device=dev).manual_seed(5), 16)
packed2, info = rb.finetune(m, packed, rbk, {"emb"}, e_inj, args, seed=1, env=(cfg, sl, demo, tokens, probe))
r1 = emb_only_eval(m, packed2)
full = evaluate_chip(Int4CircuitLM(m, packed2, e, a.chip), sl, mcfg, demo, sets, tokens)
print(f"inj {a.inj} steps {a.steps} lr {a.lr}: emb-only error recall before {r0['recall']:.4f} acc {r0['token_acc']:.4f} -> after FT recall {r1['recall']:.4f} acc {r1['token_acc']:.4f}; full chip after {full['recall']:.4f}; train {info}")
