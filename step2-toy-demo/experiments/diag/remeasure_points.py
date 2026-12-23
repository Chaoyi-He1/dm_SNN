"""多久重测一次增益:要用到"刚测过增益"时的上限,每过多久测一次够不够。时间网格上没有的几个点:在 t 时测的增益用到 2t、1.5t、1.2t 或 1.1t,正好用到那条线刚测过增益时的上限。
90 nm PCM 整套公开模型,重测时放大的电路误差全算上(stress4.py 的 loudest);其余误差在 N1 值。审查时发现要这样比之后补的(设计 2026-12-22 17:50、18:05 PT 补充)。

    .venv/bin/python experiments/diag/remeasure_points.py --lines TC4W_abs2x4 --out results/stress/logs/aging3/between_TC4W_abs2x4.json
    .venv/bin/python experiments/diag/remeasure_points.py --merge            # 把各条线的结果并成 results/stress/aging/between.json

两批芯片:100–109(10 块)和 760–779(20 块)。每批先用一个已经存过的点(pcmfa 在 1 小时、第一块芯片)核对,要逐位相同。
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

from experiments.stress4 import N1, Int4CircuitLM, eval_sets, evaluate_chip, get_device, load_env, load_model, loudest, summarise, with_ref  # noqa: E402

HOUR, DAY = 3600.0, 86400.0
POINTS = {                                                          # 线:(倍数, 用的那一刻 = 刚测过增益时的上限)
    "TC4_abs2x4": [(1.5, HOUR)], "TC4_abs2r5x4": [(1.5, 2 * HOUR)],
    "TC4W_abs2x4": [(2.0, 30 * DAY)], "TC4W_abs2r5x4": [(2.0, 90 * DAY)],
    "BR8W_abs2x4": [(1.2, 14 * DAY), (1.1, 14 * DAY)],                # 1.1 是 18:05 PT 补充加的
}
SETS = (("results/stress/aging3", 100, 10), ("results/stress/aging3_recheck", 760, 20))
PARTS = Path("results/stress/logs/aging3")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lines", default=",".join(POINTS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args(argv)
    if args.merge:
        out = {}
        for line in POINTS:
            out |= json.loads((PARTS / f"between_{line}.json").read_text(encoding="utf-8"))
        assert len(out) == 2 * 3 * sum(map(len, POINTS.values())), len(out)
        Path("results/stress/aging/between.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        for k, r in out.items():
            print(f"{k:60s} {r['ref_acc_drop_pt']:.3f} {r['ref_recall_drop_pt']:.3f} {'过' if r['ref_meets'] else '不过'} | 以自己的理想电路 {'过' if r['meets'] else '不过'}")
        return
    torch.set_num_threads(1)
    dev = get_device()
    _, sl, demo, tokens = load_env()
    out = {}
    for line in args.lines.split(","):
        model, train = line.split("_", 1)
        for folder, first, n in SETS:
            for s in range(3):
                old = json.loads((Path(folder) / f"{model}_s{s}_{train}.json").read_text(encoding="utf-8"))
                m, cfg, _ = load_model(Path(old["run"]) / "model.pt", sl, dev)
                packed, sets = torch.load(Path(old["run"]) / "int4.pt", map_location="cpu"), eval_sets(sl, cfg)
                go = lambda e, c: evaluate_chip(Int4CircuitLM(m, packed, e, c), sl, cfg, demo, sets, tokens)
                have, now = old["rows"][f"pcmfa={HOUR}"]["chips"][0], go(loudest(N1, HOUR), first)
                assert (have["token_acc"], have["recall"]) == (now["token_acc"], now["recall"]), (line, s, first)
                for mult, use in POINTS[line]:
                    chips = [go(loudest(N1, use / mult, use), first + c) for c in range(n)]
                    r = with_ref(summarise(chips, old["ideal"]), old["ref_ideal"])
                    key = f"{line} s{s} chips{first} x{mult:g} t={use / mult:g} use={use:g}"
                    out[key] = dict({k: r[k] for k in ("ref_acc_drop_pt", "ref_recall_drop_pt", "ref_meets", "meets")}, chips=[dict(token_acc=c["token_acc"], recall=c["recall"]) for c in chips])
                    print(key, {k: v for k, v in out[key].items() if k != "chips"}, flush=True)
                    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
