"""脉冲语言模型的参数 4 bit 量化实验(量化规则见 toy_demo/weight_quant.py,设计见 docs/superpowers/specs/2026-12-15-weight-4bit-design.md)。

在 step2-toy-demo 目录执行(任意 cwd 也可,脚本自行切换):
    .venv/bin/python experiments/quant4.py scan --models BR8=results/improve/binres_src_T8_c/model.pt --save results/quant4/ptq_scan.json
    .venv/bin/python experiments/quant4.py qat  --name BR8_s0_int4  --init results/improve/binres_src_T8_c/model.pt --lr 1e-3 --steps 4000
    .venv/bin/python experiments/quant4.py qat  --name BR8_s0_float --init results/improve/binres_src_T8_c/model.pt --lr 1e-3 --steps 4000 --float-control
    .venv/bin/python experiments/quant4.py check --runs results/quant4/BR8_s0_int4

scan   直接量化、不训练:逐组(嵌入 / 输出头 / 门 / GDN / 前馈 / 阈值)与全部一起,int4 与"差分对 16 级"两种级数、两种步长取法,
       只算切片 teacher forcing 准确率。
qat    从训练好的 C 检查点出发,挂上假量化(LSQ)微调固定步数(余弦到 0,不提前停),取下后评估并存盘:
         model.pt     量化后的值,键与原模型相同,beam_eval / energy_estimate 直接可用
         int4.pt      打包的 4 bit 整数码 + 每张量一个缩放系数 + 阈值的 (尾数, 指数)
         result.json  args 沿用 init 的结构键(stage、residual、merge、levels、尺寸),另加 quant 一节
       --float-control:同样的起点、步数、学习率、批次顺序,但不量化;用来扣掉"多训练了这些步"本身的涨跌。
       浮点 A0(results/ckpt/a0.pt)也可以这样续训,作为上界的参照。
check  只用 int4.pt 重建模型,重新评估,必须与 result.json 的最终准确率逐 token 数相同;核对码的范围与个数;
       另测把平局约定翻转(膜电位恰好等于阈值时不发放)后的准确率、输出头并列最大的比例,以及起点与 4 bit 模型的每 token 脉冲数。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from dataclasses import asdict

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.beam_eval import load_model                                  # noqa: E402
from experiments.convert_lab import _save, get_device, load_env, train         # noqa: E402
from snn_spec.circuit import PROG_CURVES                                      # noqa: E402
from toy_demo import weight_quant as wq                                        # noqa: E402
from toy_demo.data import split_inputs_targets                                # noqa: E402
from toy_demo.model import SpikingLM                                           # noqa: E402
from toy_demo.ternary_residual import spike_counts as residual_spike_counts    # noqa: E402
from toy_demo.train import evaluate, teacher_forced_metrics                    # noqa: E402
from multilevel import spike_counts as multilevel_spike_counts                 # noqa: E402  (beam_eval 已把 experiments/ 放进 sys.path)

STRUCT_KEYS = ("stage", "residual", "merge", "levels", "level_points", "fq", "d", "dk", "dv", "d_ff", "heads", "a0")


def _write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _tf(m, tokens):
    r = teacher_forced_metrics(m, tokens)
    return dict(token_acc=round(r["token_acc"], 5), ppl=round(r["ppl"], 4))


# ----------------------------------------------------------------------------- scan

def scan_schemes():
    """[(名字, ptq 的参数)]。除注明外步长按 MSE 取。"""
    I, P, NO = wq.QMAX_INT4, wq.QMAX_PAIR16, ()
    out = [(f"int4/only_{g}", dict(qmax=I, groups=(g,), thresholds=False)) for g in wq.GROUPS]
    out += [("int4/only_thresholds", dict(qmax=I, groups=NO, thresholds=True)),
            ("int4/all_but_head", dict(qmax=I, groups=tuple(g for g in wq.GROUPS if g != "head"))),
            ("int4/all", dict(qmax=I)), ("int4/all_maxstep", dict(qmax=I, init="max")),
            ("pair16/all", dict(qmax=P)), ("pair16/all_maxstep", dict(qmax=P, init="max")),
            ("int8/all", dict(qmax=127))]
    return out


def cmd_scan(args):
    torch.set_num_threads(1)
    dev = get_device()
    _, sl, _, tokens = load_env()
    out = {}
    for item in args.models.split(","):
        label, path = item.split("=")
        m, _, info = load_model(path, sl, dev)
        rows = {"float": _tf(m, tokens)}
        w = {n: getattr(mod, a).detach().abs() for n, mod, a in wq.weight_tensors(m) if a == "weight"}
        stats = {n: dict(max=round(x.max().item(), 4), mean=round(x.mean().item(), 4)) for n, x in w.items()}
        for name, kw in scan_schemes():
            m, _, _ = load_model(path, sl, dev)
            wq.ptq(m, **kw)
            rows[name] = _tf(m, tokens)
            print(label, name, rows[name], flush=True)
        out[label] = dict(path=path, info={k: v for k, v in info.items()}, abs_weight=stats, rows=rows)
        if args.save:
            _write_json(args.save, out)
    return out


# ----------------------------------------------------------------------------- qat

def inherit_args(args):
    """把 init 的结构键写进 args(describe_checkpoint 靠它们装载),已有的不覆盖。"""
    meta = Path(args.init).parent / "result.json"
    if not meta.exists():                                   # results/ckpt/a0.pt 没有 result.json
        if Path(args.init).stem != "a0" or not args.float_control:
            raise FileNotFoundError(meta)
        args.stage = "a0"
        return {}
    src = json.loads(meta.read_text(encoding="utf-8"))["args"]
    for k in STRUCT_KEYS:
        if k in src:
            setattr(args, k, src[k])
    return src


def cmd_qat(args):
    torch.set_num_threads(1)
    dev = get_device()
    src = inherit_args(args)
    if args.seed is None:
        args.seed = int(src.get("seed", 0))
    m, cfg, info = load_model(args.init, load_env()[1], dev)
    cfg, sl, demo, tokens = load_env(**info["sizes"], **({"batch_size": args.batch} if args.batch else {}))
    if info["kind"] != "float" and info["leak"] != cfg.leak:
        raise ValueError(f"--init 应当是 C 检查点(leak {cfg.leak}),得到 leak {info['leak']}")
    t0 = time.time()
    start = evaluate(m, sl, demo, cfg, tokens)
    quant = None if args.float_control else dict(qmax=args.qmax, init=args.step_init, thresholds=not args.float_thresholds)
    noise = wq.TrainNoise(prog=args.noise, sigma=args.noise_sigma, read=args.noise_read, offset=args.noise_offset) if args.noise else None
    if noise and not quant:
        raise ValueError("--noise 只用于量化微调")
    extra = dict(start=start, quant=quant, noise=None if noise is None else asdict(noise))
    if quant:
        wq.attach(m, noise=noise, **quant)
        extra["ptq"] = evaluate(m, sl, demo, cfg, tokens)
        print(f"[qat:{args.name}] float {start['token_acc']:.4f} -> 直接量化 {extra['ptq']['token_acc']:.4f}", flush=True)
    out_dir = Path(args.out) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = out_dir / "history.jsonl"
    if hist.exists():
        raise FileExistsError(f"{hist} 已存在;重跑先换名字或删掉旧目录")
    res = train(m, sl, demo, cfg, tokens, lr=args.lr, steps=args.steps, seed=args.seed, eval_every=args.eval_every,
                stop=False, hist_path=hist)
    if quant:
        fake = res["final"]
        codes = wq.bake(m)
        res["final"] = evaluate(m, sl, demo, cfg, tokens)               # 以取下假量化之后的模型为准
        extra["final_fake_quant_acc"] = fake["token_acc"]
        if args.qmax <= wq.QMAX_INT4:                                   # 差分对 16 级的码要 5 bit,不打包,只存 model.pt
            packed = wq.export_codes(codes)
            extra["storage_bits"] = wq.storage_bits(packed)
            torch.save(packed, out_dir / "int4.pt")
    res["seconds"] = round(time.time() - t0, 1)
    _save(out_dir, m, res, args, extra)
    print(f"[qat:{args.name}] final acc {res['final']['token_acc']:.4f} demo {res['final']['n_exact']}/{res['final']['n_demo']} "
          f"({res['seconds']} s)", flush=True)


# ----------------------------------------------------------------------------- check

@torch.no_grad()
def head_ties(m, tokens, chunk=256):
    """最大 logit 有并列的位置占比,以及并列全部算对 / 全部算错时的准确率(电路里并列由噪声决定)。"""
    n = tied = best = worst = 0
    for i in range(0, tokens.shape[0], chunk):
        inputs, targets, mask = split_inputs_targets(tokens[i:i + chunk].to(m.device))
        logits = m(inputs)[mask]
        top = logits == logits.max(-1, keepdim=True).values
        hit = top.gather(1, targets[mask].unsqueeze(1)).squeeze(1)
        multi = top.sum(-1) > 1
        n += len(hit); tied += multi.sum().item(); best += hit.sum().item(); worst += (hit & ~multi).sum().item()
    return dict(tied=tied / n, acc_best=best / n, acc_worst=worst / n)


def spikes_per_token(m, tokens, dev, n=256):
    """每 token 脉冲总数,口径与此前的结果表相同(前 256 句)。"""
    fn = multilevel_spike_counts if isinstance(m, SpikingLM) else residual_spike_counts
    r = fn(m, tokens[:n], dev)
    return r["total_spikes_per_token"] if "total_spikes_per_token" in r else round(
        sum(v["spikes_per_token"] * v["neurons"] for v in r["points"].values()), 1)


def cmd_check(args):
    """只读 int4.pt 的 4 bit 码重建模型(其余参数填 NaN,漏掉任何一个都会暴露),重新评估。"""
    torch.set_num_threads(1)
    dev = get_device()
    cfg, sl, demo, tokens = load_env()
    ok = True
    for run in args.runs.split(","):
        run = Path(run)
        res = json.loads((run / "result.json").read_text(encoding="utf-8"))
        m, mcfg, _ = load_model(run / "model.pt", sl, dev)
        with torch.no_grad():
            for p in m.parameters():
                if p.requires_grad:
                    p.fill_(float("nan"))
        packed = torch.load(run / "int4.pt", map_location="cpu")
        wq.load_codes(m, packed)
        ev = evaluate(m, sl, demo, mcfg, tokens)
        rng = {}
        for n, c in packed.items():
            if "packed" in c:
                x = wq.unpack4(c["packed"], c["shape"], c["signed"])
                rng[n] = [int(x.min()), int(x.max()), int(x.unique().numel())]
        same = ev["token_acc"] == res["final"]["token_acc"] and ev["n_exact"] == res["final"]["n_exact"]
        ok &= same
        ties = head_ties(m, tokens)
        spikes = dict(int4=spikes_per_token(m, tokens, dev),
                      start=spikes_per_token(load_model(res["args"]["init"], sl, dev)[0], tokens, dev))
        wq.load_codes(m, packed, tie=-wq.TIE_EPS)
        flipped = teacher_forced_metrics(m, tokens)["token_acc"]
        _write_json(run / "check.json", dict(token_acc=ev["token_acc"], ppl=ev["ppl"], n_exact=ev["n_exact"],
                                             result_token_acc=res["final"]["token_acc"], same=same, code_range=rng,
                                             tie_flipped_acc=flipped, head_ties=ties, spikes=spikes,
                                             storage_bits=wq.storage_bits(packed)))
        print(f"{run.name}: int4.pt 重建 {ev['token_acc']:.5f} {ev['n_exact']}/5,result.json {res['final']['token_acc']:.5f} "
              f"{'一致' if same else '不一致'};平局翻转 {flipped:.5f},头并列 {ties['tied']:.4f},"
              f"脉冲 {spikes['start']} -> {spikes['int4']}", flush=True)
    if not ok:
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("scan")
    ps.add_argument("--models", required=True, help="标签=model.pt,逗号分隔")
    ps.add_argument("--save", default=None)
    ps.set_defaults(fn=cmd_scan)
    pq = sub.add_parser("qat")
    pq.add_argument("--name", required=True)
    pq.add_argument("--init", required=True, help="C 检查点的 model.pt")
    pq.add_argument("--out", default="results/quant4")
    pq.add_argument("--lr", type=float, default=1e-3)
    pq.add_argument("--steps", type=int, default=4000)
    pq.add_argument("--seed", type=int, default=None, help="批次顺序;默认用 init 的种子")
    pq.add_argument("--eval-every", type=int, default=100)
    pq.add_argument("--batch", type=int, default=None, help="每步的句数(默认 64);总句数 = steps × batch")
    pq.add_argument("--qmax", type=int, default=wq.QMAX_INT4)
    pq.add_argument("--step-init", default="mse", choices=sorted(wq.STEP_INIT))
    pq.add_argument("--float-thresholds", action="store_true", help="阈值不量化(消融)")
    pq.add_argument("--noise", default=None, choices=["abs", "rel", *PROG_CURVES], help="微调时注入器件误差:编程误差的形式")
    pq.add_argument("--noise-sigma", type=float, default=0.02, help="编程误差大小:abs 是电导窗的比例,文献曲线是倍数")
    pq.add_argument("--noise-read", type=float, default=0.01,
                    help="读噪声:乘在每个线性层的整个输出(含偏置)上,残差量化模型(二值、三值)还乘在嵌入表读出上,每次读独立(默认 1%% = 以前所有注入运行用的值)")
    pq.add_argument("--noise-offset", type=float, default=0.02, help="比较器失调占满幅阈值的比例:残差量化模型加在嵌入表比较器上,实值模型加在块入口和输出头的比较器上(默认同以前)")
    pq.add_argument("--float-control", action="store_true", help="同样的微调但不量化(对照)")
    pq.set_defaults(fn=cmd_qat)
    pc = sub.add_parser("check")
    pc.add_argument("--runs", required=True, help="运行目录,逗号分隔")
    pc.set_defaults(fn=cmd_check)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
