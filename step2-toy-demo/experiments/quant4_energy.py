"""4 bit 模型放到 1T1R 差分 crossbar 上的每 token 能量:电导直接由 int4.pt 的整数码决定,不经过 crossbar.quantize_weights 的再量化。

参数、事件计数与公式都沿用 experiments/energy_{params,events,model}.py(65 nm 主列、输出头 crossbar + ADC),只换电导的来历。码 n 的两种编程方式:
  full    G = G_off + |n|/7·(G_on - G_off):用满整个电导窗(器件只需 8 级)
  low     G = G_off + |n|/15·(G_on - G_off):放在 16 级器件的低 7 级。信号电流是 full 的 7/15,阈值(积分电容)按同样比例缩小,
          能量更低,但比较器失调、读噪声相对信号的比例是 full 的约 2.1 倍(没有仿真)
  short   电导同 full,读窗缩到 7/15(信号电荷与 low 相同,积分器偏置也只开这么久)
对照是微调起点的浮点模型按原来的估算方式(16 级、满量程取 max|W|,即 energy_estimate.py)算的能量,和这样映射之后的实际准确率。

在 step2-toy-demo 目录执行:
    .venv/bin/python experiments/quant4_energy.py --runs results/quant4/BR8_s1_int4,results/quant4/T4_s0_int4 --save results/quant4/energy.json
嵌入 crossbar 的导通项按同一 8 级近似(二值 T = 8 的计数码有 9 级),它只占合计的万分之一以下。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments import energy_model as em                                    # noqa: E402
from experiments.beam_eval import load_model                                  # noqa: E402
from experiments.energy_events import count_events, model_matrices            # noqa: E402
from experiments.energy_params import v                                       # noqa: E402
from experiments.spice import crossbar as xb                                  # noqa: E402
from toy_demo import weight_quant as wq                                       # noqa: E402
from toy_demo.config import ToyConfig                                         # noqa: E402
from toy_demo.data import all_sequences, load_slice                           # noqa: E402
from toy_demo.train import teacher_forced_metrics                             # noqa: E402

COL = "65nm"


def code_matrices(packed, n_blocks):
    """int4.pt → 整数码矩阵,拼法与 energy_events.model_matrices 相同。"""
    c = lambda name: wq.unpack4(packed[name]["packed"], packed[name]["shape"], packed[name]["signed"]).numpy().astype(float)
    mats = {}
    for i in range(n_blocks):
        a, f = f"blocks.{i}.attn", f"blocks.{i}.ffn"
        mats[f"blocks.{i}.qkv"] = np.concatenate([c(f"{a}.W{x}.weight") for x in "qkv"])
        mats[f"blocks.{i}.gates"] = np.concatenate([
            np.concatenate([c(f"{a}.gates.W{x}.weight") for x in "ab"]),
            np.concatenate([c(f"{a}.gates.W{x}.bias") for x in "ab"])[:, None]], axis=1)
        mats[f"blocks.{i}.o"] = c(f"{a}.Wo.weight")
        mats[f"blocks.{i}.ffn13"] = np.concatenate([c(f"{f}.W1.weight"), c(f"{f}.W3.weight")])
        mats[f"blocks.{i}.w2"] = c(f"{f}.W2.weight")
    mats["head"], mats["embed"] = c("head.weight"), c("emb.weight").T
    return mats


def int4_energy(events, codes, cfg, vocab, mapping):
    """整数码 → memristor_energy。levels = 8 时 quantize_weights 对 |n| <= 7、max = 7 的矩阵是恒等的。"""
    for name, W in codes.items():
        if name != "embed" and np.abs(W).max() != 7:
            raise ValueError(f"{name}: max|n| = {np.abs(W).max()},按 max 归一的 8 级映射不再是恒等的")
    g_on, g_off = v(COL, "G_on"), v(COL, "G_off")
    over = {"full": {}, "low": dict(G_on=g_off + (g_on - g_off) * 7 / 15), "short": dict(t_read=v(COL, "t_read") * 7 / 15)}[mapping]
    return em.memristor_energy(events, codes, cfg, vocab, COL, "crossbar_adc", overrides=dict(levels=8, **over))


def brief(e):
    c = e["by_component"]
    return dict(total_nJ=e["total"] * 1e9, blocks_nJ=c["crossbar_blocks"] * 1e9, head_nJ=c["crossbar_head"] * 1e9,
                rest_nJ=(e["total"] - c["crossbar_blocks"] - c["crossbar_head"]) * 1e9)


@torch.no_grad()
def max16_accuracy(m, tokens):
    """原来的估算方式隐含的权重(16 级、满量程 max|W|、qkv 等拼接后共用)实际能到的准确率;嵌入与阈值不动。改的是 m 自己。"""
    q = lambda *ws: [t.to(ws[0].device, ws[0].dtype) for t in torch.split(
        torch.from_numpy(xb.quantize_weights(torch.cat([w for w in ws]).cpu().double().numpy(), 16)[2]), [len(w) for w in ws])]
    for blk in m.blocks:
        a, f = blk.attn, blk.ffn
        for group in ((a.Wq, a.Wk, a.Wv), (a.Wo,), (f.W1, f.W3), (f.W2,)):
            for lin, w in zip(group, q(*[x.weight for x in group])):
                lin.weight.copy_(w)
    m.head.weight.copy_(q(m.head.weight)[0])
    return teacher_forced_metrics(m, tokens)["token_acc"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, help="int4 运行目录,逗号分隔")
    ap.add_argument("--save", default="results/quant4/energy.json")
    args = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sl = load_slice(ToyConfig().slice_dir)
    tokens = all_sequences(sl)
    out = {}
    for run in args.runs.split(","):
        run = Path(run)
        res = json.loads((run / "result.json").read_text(encoding="utf-8"))
        m, cfg, _ = load_model(run / "model.pt", sl, dev)
        ev = count_events(m, tokens, dev)
        codes = code_matrices(torch.load(run / "int4.pt", map_location="cpu"), cfg.n_blocks)
        start, _, _ = load_model(res["args"]["init"], sl, dev)
        e0 = em.memristor_energy(count_events(start, tokens, dev), model_matrices(start), cfg, sl.vocab_size, COL, "crossbar_adc")
        row = dict(init=res["args"]["init"], int4_acc=res["final"]["token_acc"], start_acc=res["start"]["token_acc"],
                   spikes_lif=ev["spikes_lif"], head_rows=float(np.sum(ev["rows"]["head"])),
                   full=brief(int4_energy(ev, codes, cfg, sl.vocab_size, "full")),
                   low=brief(int4_energy(ev, codes, cfg, sl.vocab_size, "low")),
                   short=brief(int4_energy(ev, codes, cfg, sl.vocab_size, "short")),
                   start_max16=dict(brief(e0), acc_of_that_mapping=max16_accuracy(start, tokens)))
        out[run.name] = row
        print(run.name, json.dumps({k: ({a: round(b, 4) for a, b in x.items()} if isinstance(x, dict) else x) for k, x in row.items()}), flush=True)
        Path(args.save).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
