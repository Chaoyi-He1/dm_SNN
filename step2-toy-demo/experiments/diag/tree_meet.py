"""比较器树:最大的两个 logit 在第几级相遇,相遇时两边各累加了几份传电压的误差(理想电路,离线)。

在 step2-toy-demo 目录执行:
    .venv/bin/python experiments/diag/tree_meet.py [--out results/stress/readout2/tree_meet.json]

6 条主要的线 × 3 个种子,全部 4003 句里有目标的位置。树的接法同 Int4CircuitLM._tree:按 token 下标两两比较,多出来的一路轮空直接到下一级(不加误差)。
estimate = 假设输赢只由最大的两路决定时,传电压的误差能扛的大小对比较器失调能扛的大小的比值 √(1 / (两边份数之和的平均))。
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
from experiments.diag.readout_ties import LINES                                # noqa: E402
from toy_demo.circuit_int4 import IDEAL, Int4CircuitLM                         # noqa: E402


def paths(n):
    """(node, count):第 k 级比较之前每个 token 在第几路、路上累加了几份误差,各是 [级数, n]。"""
    node, cnt = [torch.arange(n)], [torch.zeros(n, dtype=torch.long)]
    width = n
    while width > 1:
        m, x = width // 2, node[-1]
        played = x < 2 * m
        node.append(torch.where(played, x // 2, x - m))
        cnt.append(cnt[-1] + played.long())
        width -= m
    return torch.stack(node[:-1]), torch.stack(cnt[:-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/readout2/tree_meet.json")
    args = ap.parse_args(argv)
    dev = get_device()
    _, sl, _, tokens = load_env()
    node, cnt = (x.to(dev) for x in paths(sl.vocab_size))
    levels = len(node)
    res = dict(levels=levels, last_level_counts=sorted(set(cnt[-1].tolist())))
    for line in LINES:
        for s in range(3):
            stem = line.format(s)
            r = json.loads(Path(f"results/stress/readout2/{stem}.json").read_text(encoding="utf-8"))
            m, _, _ = load_model(Path(r["run"]) / "model.pt", sl, dev)
            y, t = head_logits(Int4CircuitLM(m, torch.load(Path(r["run"]) / "int4.pt", map_location="cpu"), IDEAL, 0), tokens)
            (v, i), t = y.to(dev).topk(2, -1), t.to(dev)
            same = (node[:, i[:, 0]] // 2 == node[:, i[:, 1]] // 2) & (node[:, i[:, 0]] != node[:, i[:, 1]])
            k = same.long().argmax(0)                                          # 第一次成为同一个比较器的两路
            assert same.any(0).all()
            n1, n2 = cnt[k, i[:, 0]], cnt[k, i[:, 1]]
            close = (i[:, 0] == t) & (v[:, 0] - v[:, 1] < 1.0)                   # 本来对、又容易被翻的
            f = lambda q: dict(last=(k[q] == levels - 1).double().mean().item(), stages_6_11=((k[q] >= 5) & (k[q] <= 10)).double().mean().item(), median_stage=int(k[q].median()) + 1,
                               errors_per_side=((n1 + n2)[q].double().mean() / 2).item(), estimate=(n1 + n2)[q].double().mean().item() ** -0.5, n=int(q.sum()))
            res[stem] = dict(all=f(torch.ones_like(close)), close=f(close))
            print(stem, json.dumps(res[stem]), flush=True)
            del m, y
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(res["levels"], res["last_level_counts"])


if __name__ == "__main__":
    main()
