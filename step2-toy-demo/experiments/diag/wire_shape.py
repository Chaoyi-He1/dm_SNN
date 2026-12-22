"""256 见方加校准时,不加宽的三值为什么比加宽的能扛更大的线电阻:把三值加宽的小块改成 128 行 × 256 列(位线短一半,行线不变)再测一次。

    .venv/bin/python experiments/diag/wire_shape.py [--lines TC4W_abs2x4,TC4W_abs2r5x4] [--chips 4] [--out results/stress/wire/shape.json]

点是 w256co = 1 Ω(其余误差在 N1 值),芯片从 100 起;对照是同样几块芯片在 results/stress/wire/ 里的结果。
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

from experiments.stress4 import AXES, Int4CircuitLM, eval_sets, evaluate_chip, get_device, load_env, load_model, summarise, with_ref  # noqa: E402
import snn_spec.circuit as sc                                      # noqa: E402

SOLVE = sc.wired_codes


def short_bitlines(g_p, g_n, r, n_full, tile, codes=None, one_row=False, ends=(1.0, 0.0, 0.0)):
    """每 128 行单独求解,列仍按 tile 切。参数同 wired_codes。"""
    return torch.cat([SOLVE(g_p[:, i:i + 128], g_n[:, i:i + 128], r, n_full, tile, None if codes is None else codes[:, i:i + 128], one_row, ends)
                      for i in range(0, g_p.shape[1], 128)], 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lines", default="TC4W_abs2x4,TC4W_abs2r5x4")
    ap.add_argument("--chips", type=int, default=4)
    ap.add_argument("--out", default="results/stress/wire/shape.json")
    args = ap.parse_args(argv)
    sc.wired_codes, dev = short_bitlines, get_device()
    _, sl, demo, tokens = load_env()
    out, e = {}, AXES["w256co"][1](1.0)
    for line in args.lines.split(","):
        model, train = line.split("_", 1)
        for f in sorted(Path("results/stress/wire").glob(f"{model}_s?_{train}.json")):
            old = json.loads(f.read_text(encoding="utf-8"))
            m, cfg, _ = load_model(Path(old["run"]) / "model.pt", sl, dev)
            packed, sets = torch.load(Path(old["run"]) / "int4.pt", map_location="cpu"), eval_sets(sl, cfg)
            chips = [evaluate_chip(Int4CircuitLM(m, packed, e, old["chip_seed"] + c), sl, cfg, demo, sets, tokens) for c in range(args.chips)]
            pick = lambda c: {k: v for k, v in with_ref(summarise(c, old["ideal"]), old["ref_ideal"]).items() if k in ("ref_acc_drop_pt", "ref_recall_drop_pt", "ref_meets")}
            out[f.stem] = dict(chips=args.chips, rows256=pick(old["rows"]["w256co=1.0"]["chips"][:args.chips]), rows128=pick(chips))
            print(f.stem, out[f.stem], flush=True)
            Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
