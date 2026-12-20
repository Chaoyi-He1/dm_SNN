"""输出头 ADC 为什么在注入 5% 读噪声的模型上更差:在理想电路上看输出头读数(logits)的分布。

在 step2-toy-demo 目录执行:
    .venv/bin/python experiments/diag/adc_margin.py --runs results/stress/train/TC4_s0_abs2_x4_b64 ... --out results/stress/adc_margin.json

ADC 和压力测试一样(toy_demo/circuit_int4.py 的 _adc):满量程取每次读出(一个位置的整行 logits)的最大绝对值,
lsb = 满量程 / (2^(位数-1) - 1),四舍五入。这里在理想电路上取出 ADC 之前的 logits,自己做量化,
并核对量化后的 token 准确率和压力测试 adc_alone 那一行(若给了 --eval-dir)一致。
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
from toy_demo.circuit_int4 import IDEAL, Int4CircuitLM                         # noqa: E402
from toy_demo.data import split_inputs_targets                                 # noqa: E402

BITS = (4, 5, 6, 7, 8)


def quant(y, bits, kind="abs"):
    """abs = 压力测试的 ADC(满量程 = 最大绝对值,有符号);
    pos = 满量程取最大的 logit(正的一端),有符号,更负的截到 -满量程;
    uns = 满量程取最大的 logit,无符号,负的都截成 0(同样位数多一倍码)。最大的 logit ≤ 0 时 pos/uns 退回 abs。"""
    amax = y.abs().amax(-1, keepdim=True).clamp(min=1e-12)
    lsb = amax / (2 ** (bits - 1) - 1)
    q_abs = torch.round(y / lsb) * lsb
    if kind == "abs":
        return q_abs
    top = y.amax(-1, keepdim=True)
    fs = top.clamp(min=1e-12)
    if kind == "pos":
        n = 2 ** (bits - 1) - 1
        q = torch.clamp(torch.round(y / (fs / n)), -n, n) * (fs / n)
    else:
        n = 2 ** bits - 1
        q = torch.clamp(torch.round(y / (fs / n)), 0, n) * (fs / n)
    return torch.where(top > 0, q, q_abs)


@torch.no_grad()
def head_logits(ckt, tokens, chunk=1024):
    ys, ts = [], []
    for i in range(0, tokens.shape[0], chunk):
        inputs, targets, mask = split_inputs_targets(tokens[i:i + chunk].to(ckt.device))
        y = ckt(inputs)
        ys.append(y[mask].float().cpu())
        ts.append(targets[mask].cpu())
    return torch.cat(ys), torch.cat(ts)


def q(x, p):
    return torch.quantile(x, p).item() if x.numel() <= 16_000_000 else torch.quantile(x[torch.randperm(x.numel())[:1_000_000]], p).item()


def rand_tie_acc(y, t):
    """并列最大时随机取一个的期望 token 准确率(目标在并列里时记 1/并列数)。"""
    top = y == y.amax(-1, keepdim=True)
    return (top.gather(1, t[:, None])[:, 0].float() / top.sum(-1).float()).mean().item()


def stats(y, t, bias):
    top2 = y.topk(2, -1)
    top1v, top2v = top2.values[:, 0], top2.values[:, 1]
    pred = y.argmax(-1)                                          # 和评测一样用 argmax(并列取下标小的;topk 的并列规则不同)
    amax = y.abs().amax(-1)
    minv = y.amin(-1)
    ok = pred == t
    rel = (top1v - top2v) / amax                                 # 第一与第二的差,以满量程为单位
    tgt = y.gather(1, t[:, None])[:, 0]
    out = dict(n=int(t.numel()), acc=ok.float().mean().item(),
               amax_mean=amax.mean().item(), top1_mean=top1v.mean().item(), min_mean=minv.mean().item(),
               amax_from_negative=(minv.abs() >= top1v.abs()).float().mean().item(),   # 满量程由负的 logit 定
               top1_over_amax_med=q(top1v / amax, 0.5),
               rel_margin_med_correct=q(rel[ok], 0.5), rel_margin_p10_correct=q(rel[ok], 0.1),
               n_pos_mean=(y > 0).float().sum(-1).mean().item(),
               top2_mean=top2v.mean().item(), gap12_mean=(top1v - top2v).mean().item(),
               row_mean_mean=y.mean(-1).mean().item(), row_median_mean=y.median(-1).values.mean().item(),   # 整排 logit 的平均水平
               row_std_mean=y.std(-1).mean().item(), range_mean=(top1v - minv).mean().item(),
               top1_le0=(top1v <= 0).float().mean().item(),                        # 全排都不正:pos/uns 退回现在的 ADC
               top1_below_half_fs=(top1v < 0.5 * amax).float().mean().item(),
               log2_fs_over_top1_mean=torch.log2(amax[top1v > 0] / top1v[top1v > 0]).mean().item(),
               ideal_ties=((y == y.amax(-1, keepdim=True)).sum(-1) > 1).float().mean().item(),
               acc_randtie=rand_tie_acc(y, t),
               bias_absmax=bias.abs().max().item() if bias is not None else None,
               bias_min=bias.min().item() if bias is not None else None, bias_max=bias.max().item() if bias is not None else None)
    for b in BITS:
        lsb = amax / (2 ** (b - 1) - 1)
        yq = quant(y, b)
        pq = yq.argmax(-1)
        okq = pq == t
        tq = yq.gather(1, t[:, None])[:, 0]
        tie = (yq == yq.amax(-1, keepdim=True)).sum(-1) > 1
        lost = ok & ~okq
        out[f"b{b}"] = dict(
            acc=okq.float().mean().item(), drop_pt=100 * (ok.float().mean() - okq.float().mean()).item(),
            lost=lost.float().mean().item(), gained=(~ok & okq).float().mean().item(),
            lost_by_tie=(lost & tie & (tq == yq.amax(-1))).float().mean().item(),   # 目标和别的并列最大,argmax 取了下标小的
            margin_lt_1lsb_correct=((top1v - top2v)[ok] < lsb[ok]).float().mean().item(),
            top1_lt_half_lsb=(top1v.abs() < 0.5 * lsb).float().mean().item(),     # 最大的 logit 被量化成 0
            tgt_q_zero_correct=(tq[ok] == 0).float().mean().item())
        out[f"b{b}"]["randtie_drop_pt"] = 100 * (out["acc_randtie"] - rand_tie_acc(yq, t))
        for kind in ("pos", "uns"):                              # 换一种满量程的 ADC(只看 token 准确率)
            yk = quant(y, b, kind)
            okk = yk.argmax(-1) == t
            out[f"b{b}"][f"{kind}_drop_pt"] = 100 * (ok.float().mean() - okk.float().mean()).item()
            out[f"b{b}"][f"{kind}_randtie_drop_pt"] = 100 * (out["acc_randtie"] - rand_tie_acc(yk, t))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--eval-dir", default="results/stress/eval", help="核对用:压力测试的结果目录(文件名按 --names)")
    ap.add_argument("--names", nargs="*", default=None, help="每个运行在 --eval-dir 里的文件名(不含 .json),和 --runs 一一对应")
    ap.add_argument("--out", default="results/stress/adc_margin.json")
    args = ap.parse_args(argv)
    torch.set_num_threads(4)
    dev = get_device()
    _, sl, _, tokens = load_env()
    res = {}
    for k, run in enumerate(args.runs):
        m, cfg, info = load_model(Path(run) / "model.pt", sl, dev)
        packed = torch.load(Path(run) / "int4.pt", map_location="cpu")
        ckt = Int4CircuitLM(m, packed, IDEAL, 0)
        y, t = head_logits(ckt, tokens)
        bias = None if m.head.bias is None else m.head.bias.detach().float().cpu()
        s = stats(y, t, bias)
        if args.names:
            f = Path(args.eval_dir) / f"{args.names[k]}.json"
            if f.exists():
                d = json.loads(f.read_text(encoding="utf-8"))
                s["check_ideal"] = d["ideal"]["token_acc"]
                for b in BITS:
                    row = d["rows"].get(f"adc_alone={b}")
                    if row:
                        s[f"b{b}"]["check_eval"] = row["chips"][0]["token_acc"]
        res[run] = s
        print(run, json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in s.items() if not kk.startswith("b")}),
              flush=True)
        for b in BITS:
            print("   ", b, json.dumps({kk: round(v, 5) for kk, v in s[f"b{b}"].items()}), flush=True)
        del m, ckt, y, t
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
