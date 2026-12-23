"""三值加宽、注入 4% 的线,旧增益(t 时测、用到 2t)为什么反而比刚测过的增益好:把刚测过增益的那一点的增益再乘 0.966(= 2 的 −0.05 次方,旧增益在 2t 时偏低的倍数)。
设计 2026-12-23 04:45 PT 补充第 4 条:三个种子、芯片 100–109 都过,就说明"模型适应了偏低的增益"解释得通。90 nm PCM 整套公开模型,重测时放大的电路误差全算上。

    .venv/bin/python experiments/diag/stale_gain.py --out results/stress/aging/stale_gain.json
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

from experiments.stress4 import AXES, Int4CircuitLM, eval_sets, evaluate_chip, get_device, load_env, load_model, summarise, with_ref  # noqa: E402

YEAR = 31536000.0
LINES = ("TC4W_abs4x4", "TC4W_abs2r5x4")            # 第二条是对照:它的旧增益没有更好


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/aging/stale_gain.json")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    dev, out = get_device(), {}
    _, sl, demo, tokens = load_env()
    for line in LINES:
        model, train = line.split("_", 1)
        for s in range(3):
            old = json.loads(Path(f"results/stress/aging3/{model}_s{s}_{train}.json").read_text(encoding="utf-8"))
            m, cfg, _ = load_model(Path(old["run"]) / "model.pt", sl, dev)
            packed, sets = torch.load(Path(old["run"]) / "int4.pt", map_location="cpu"), eval_sets(sl, cfg)
            e, row = AXES["pcmfa"][1](YEAR), old["rows"][f"pcmfa={YEAR}"]
            go = lambda e, c: evaluate_chip(Int4CircuitLM(m, packed, e, c), sl, cfg, demo, sets, tokens)
            now = go(e, 100)
            assert abs(now["token_acc"] - row["chips"][0]["token_acc"]) < 1e-12 and now["recall"] == row["chips"][0]["recall"], "和存过的点不一样"
            for g in (1.0, 0.966, 0.93):
                r = row["summary"] if g == 1.0 else with_ref(summarise([go(replace(e, gain=g), 100 + c) for c in range(10)], old["ideal"]), old["ref_ideal"])
                out[f"{line} s{s} gain={g}"] = {k: r[k] for k in ("ref_acc_drop_pt", "ref_recall_drop_pt", "ref_meets")}
                print(line, s, g, f"{r['ref_acc_drop_pt']:.2f} / {r['ref_recall_drop_pt']:.2f}", "过" if r["ref_meets"] else "不过", flush=True)
            r = old["rows"][f"pcmi20={YEAR}"]["summary"]
            print(line, s, "存过的 pcmi20", f"{r['ref_acc_drop_pt']:.2f} / {r['ref_recall_drop_pt']:.2f}", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
