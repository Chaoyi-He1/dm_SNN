"""读回微调的诊断 1:编程误差(prog_alone 4%,只有编程误差)只加在某几段上时的成绩,看哪一段最敏感。
结果见 results/readback/pilot/diag.txt。在 step2-toy-demo 下:.venv/bin/python experiments/diag/readback4_parts.py"""
import sys
from pathlib import Path
STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))
import os
os.chdir(STEP2)
import torch
sys.argv = ["x"]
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
e = stress_jobs()["prog_alone=0.04"][2]
for chip in (200, 201):
    m, mcfg, _ = load_model(run / "model.pt", sl, dev)
    sets = eval_sets(sl, mcfg)
    packed = torch.load(run / "int4.pt", map_location="cpu")
    real = rb.realized(Int4CircuitLM(m, packed, e, chip), m)
    nom = rb.realized(Int4CircuitLM(m, packed, IDEAL, 0), m)
    full = evaluate_chip(Int4CircuitLM(m, packed, e, chip), sl, mcfg, demo, sets, tokens)
    print(chip, "all parts (circuit)", round(full["token_acc"], 4), round(full["recall"], 4), flush=True)
    for parts in (["emb"], ["blocks.0"], ["blocks.1"], ["head"], ["emb", "blocks.0", "blocks.1"]):
        m, _, _ = load_model(run / "model.pt", sl, dev)
        w = {n: (real[n] if rb.stage_of(n) in parts else nom[n]) for n in real}
        rb.prepare(m, packed, w, set(rb.stages(m)), IDEAL, probe, thr_only=True)
        m.eval()
        with torch.no_grad():
            r = evaluate_chip(m, sl, mcfg, demo, sets, tokens)
        print(chip, parts, round(r["token_acc"], 4), round(r["recall"], 4), flush=True)
