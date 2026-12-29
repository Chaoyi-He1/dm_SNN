"""每一级神经元、每个读出要几个读窗,每个读窗里位线电流多大(设计 docs/superpowers/specs/2026-12-29-delay-design.md)。

    .venv/bin/python experiments/delay/events.py --out results/delay/events.json

理想电路,整份切片里 256 个句子的全部有目标的位置。一行有 c 个脉冲就在前 c 个读窗里有输入(连着,等于一个 c 倍宽的脉冲)。
每个矩阵:
    max_win        允许的最多读窗(T;W2 是 T²)
    used_mean / used_max   每个 token 真正有输入的读窗数(脉冲最多的那一行有几个)
    last_share     最后一个读窗(第 max_win 个)里还有输入的行占有输入的行的比例
    peak_mA        64 行小块里每条位线、每个读窗的 |电流| 的分位数(50、90、99、99.9、100%);mean_mA 是平均(只算有输入的读窗)
记忆表(blocks.i.mem):k(检索和写入;输入带固定缩放 1/√d_k,先除掉)、q(读出)真正有输入的读窗数;leak = −ln α 是泄漏窗的长度(以 RC 为单位),每个 token 取各头里最长的(各头同时漏),
给平均、分位数,另给全部头的 α 的分位数。
"""
import argparse
import json
import sys
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.diag.wire_check import sample                       # noqa: E402  (导入时会切到 step2-toy-demo 目录)
from experiments.stress4_readout_tables import NAMES                 # noqa: E402
from experiments.spice.crossbar import V_READ                        # noqa: E402
from snn_spec.circuit import G_OFF_RATIO, G_WINDOW, GainCellArray    # noqa: E402
from experiments.convert_lab import load_env                         # noqa: E402
from toy_demo.data import split_inputs_targets                       # noqa: E402

LINES = NAMES | {"TC4W_abs4r5x4": "推荐的:三值加宽,4% + 读噪声 5%", "TC4W_abs6r5x4": "三值加宽,6% + 读噪声 5%"}
Q = (0.5, 0.9, 0.99, 0.999, 1.0)


@torch.no_grad()
def currents(count, sign, codes, top, rows=64, bins=4000, hi=1.4):
    """每条位线、每个有输入的读窗的 |电流|(mA)的直方图。count、sign [位置, 行];codes [输出, 行]。"""
    dG, g0 = G_WINDOW / 7 * V_READ * 1e3, 7 * G_OFF_RATIO
    h, total, n = torch.zeros(bins, dtype=torch.double, device=codes.device), 0.0, 0
    for t in range(top):
        x = (count > t).to(codes.dtype) * sign
        x = x[x.abs().sum(1) > 0]
        for part in x.split(4096):
            for r0 in range(0, codes.shape[1], rows):
                c = codes[:, r0:r0 + rows]
                for s in (1, -1):
                    i = (part[:, r0:r0 + rows] @ ((s * c).clamp(min=0) + g0).T).abs() * dG
                    h += torch.histc(i, bins, 0, hi).double()
                    total, n = total + i.double().sum().item(), n + i.numel()
    cum = h.cumsum(0) / h.sum()
    return dict(peak_mA=[round(((cum < q - 1e-12).sum().item() + 1) * hi / bins, 4) for q in Q], mean_mA=round(total / n, 5))


@torch.no_grad()
def one(run):
    seen, cycle = {}, GainCellArray.cycle

    def spy(self, k, v, q, alpha, beta):
        seen.setdefault(id(self), []).append((k.abs().amax((1, 2)) * k.shape[-1] ** 0.5, q.abs().amax((1, 2)), alpha.reshape(len(alpha), -1)))
        return cycle(self, k, v, q, alpha, beta)

    GainCellArray.cycle = spy
    try:
        T, mats, _, _ = sample(run, 10 ** 6, more=True)
    finally:
        GainCellArray.cycle = cycle
    _, sl, _, tokens = load_env()
    mask = split_inputs_targets(tokens[:256])[2]
    out = {}
    for i, rows in enumerate(seen.values()):
        k, q, a = (torch.stack(x, 1)[mask.to(rows[0][0].device)] for x in zip(*rows))
        pct = lambda x: [round(torch.quantile(x.double()[:10 ** 6], p).item(), 4) for p in (0.01, 0.1, 0.5, 0.9, 0.99)]
        leak = -a.amin(1).log()
        out[f"blocks.{i}.mem"] = dict(max_win=T, k_used_mean=torch.round(k * T).mean().item(), q_used_mean=(q * T).mean().item(),
                                      leak_mean=leak.mean().item(), leak_max=leak.max().item(), leak_q=pct(leak), alpha_q=pct(a.flatten()))
    for name, (x, codes) in mats.items():
        top = T * T if name.endswith("W2") else T
        cnt = torch.round(x.abs() * top)
        used = cnt.amax(1)
        on = (cnt > 0).sum().item()
        out[name] = dict(shape=list(codes.shape), max_win=top, used_mean=used.mean().item(), used_max=int(used.max()),
                         rows_on=on / len(x), last_share=(cnt == top).sum().item() / max(on, 1), pulses=cnt.sum(1).mean().item(),
                         **currents(cnt, x.sign(), codes, top))
    return T, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = dict(quantiles=Q, lines={})
    for line, name in LINES.items():
        model, train = line.split("_", 1)
        runs = []
        for s in range(3):
            hit = [f for f in Path("results/stress/eval").glob(f"{model}_s{s}_{train}.json")]
            runs.append(json.loads(hit[0].read_text(encoding="utf-8"))["run"])
        rows = []
        for r in runs:
            T, m = one(r)
            rows.append(m)
        out["lines"][line] = dict(name=name, T=T, runs=runs, seeds=rows)
        print(line, T, {k: (round(sum(q[k]["used_mean"] for q in rows) / 3, 2), max(q[k]["peak_mA"][-1] for q in rows)) for k in rows[0] if "mem" not in k}, {k: v for k, v in rows[0].items() if "mem" in k}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
