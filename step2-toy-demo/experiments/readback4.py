"""逐芯片读回再微调(设计 docs/superpowers/specs/2026-12-19-readback-4bit-design.md)。

在 step2-toy-demo 目录执行(任意 cwd 也可,脚本自行切换):
    .venv/bin/python experiments/readback4.py --run results/noise4/BR8_s0_abs2_8k --ref results/quant4/BR8_s0_int4 \\
        --tag BR8_s0_8k_abs2 --points prog=0.03,prog=0.04 --chips 200-203 --steps 500 --lr 1e-3 --out results/readback/pilot

一块芯片(误差配置 e、种子 c)按前向顺序逐段编程:嵌入表 → 每一块(门的权重与偏置、Wq … W2)→ 输出头。
每编程完一段,读回它每个权重的实际值(实际值 + 读回误差:每个权重一个高斯,标准差 = e 的读噪声 / √reads × 满电导窗),
把这一段固定为读回值,微调后面还没编程的段(4 bit 假量化;注入这块芯片大小的编程误差,和 e 的读噪声、比较器失调;
神经元阈值是数字寄存器,一直可调),再按微调后的码编程下一段。输出头编程完,在电路模拟里评估这块芯片。
同一种子下,已编程段的实际值在后面每次搭电路时都逐位不变(每段都核对);后编程的段的编程误差,微调时不知道。

--mode thr:一次全部编程、读回,只调阈值(只用数字寄存器的对照)。
--rb-shift k:按种子 c + k 的芯片读回、微调,最后装到芯片 c 上评估(换芯片对照:分开"多训练了几步"与"用上了这块芯片")。

每个 (点, 芯片) 写一个文件 --out/<tag>/<点>/chip<c>.json,已有的跳过(断点续跑;并行时各进程分不同的芯片)。
每个文件里有:不微调、每段微调之后(后面的段按当时的码编程)的评估,每段微调的耗时与末尾的训练准确率,最终码的 sha256。
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.beam_eval import eval_sets, load_model                       # noqa: E402
from experiments.circuit_int4 import evaluate_chip                            # noqa: E402
from experiments.convert_lab import get_device, load_env, train                # noqa: E402
from experiments.stress4 import stress_jobs                                    # noqa: E402
from toy_demo import weight_quant as wq                                        # noqa: E402
from toy_demo.circuit_int4 import IDEAL, SYNAPSES, Int4CircuitLM, NoisyGates, code_steps   # noqa: E402
from toy_demo.data import split_inputs_targets                                # noqa: E402


# ----------------------------------------------------------------------------- 段、实际值、读回

def stages(model):
    return ["emb", *[f"blocks.{i}" for i in range(len(model.blocks))], "head"]


def stage_of(name):
    if name.startswith("emb."):
        return "emb"
    if name.startswith("head."):
        return "head"
    return ".".join(name.split(".")[:2])                    # blocks.<i>


@torch.no_grad()
def realized(ckt, model):
    """{参数名: 这块芯片上的实际值}。权重单位(码 × 步长 + 编程误差,含 gain);嵌入表以计数为单位(电路里就是这样存的)。
    门、嵌入表没加误差(side = False)时就是软件的值。"""
    out = {"emb.weight": ckt.emb_xb.W_eff.clone(), "head.weight": ckt.head_xb.W_eff.clone()}
    for i, sim in enumerate(ckt.sims):
        for n in SYNAPSES:
            out[f"blocks.{i}.{'attn' if n in ('Wq', 'Wk', 'Wv', 'Wo') else 'ffn'}.{n}.weight"] = sim.xb[n].W_eff.clone()
        for g in ("Wa", "Wb"):
            key = f"blocks.{i}.attn.gates.{g}"
            if isinstance(sim.gates, NoisyGates):
                w, b = sim.gates.xb[g]
                out[f"{key}.weight"], out[f"{key}.bias"] = w.W_eff.clone(), b.W_eff[:, 0].clone()
            else:
                lin = getattr(model.blocks[i].attn.gates, g)
                out[f"{key}.weight"], out[f"{key}.bias"] = lin.weight.detach().clone(), lin.bias.detach().clone()
    return out


@torch.no_grad()
def read_back(real, names, steps, e, gen, reads):
    """读回 names 这些参数:实际值 + 高斯,标准差 = 读噪声 / √reads × 满电导窗(top 级 × 步长)。
    没加误差的部分(side = False 时的嵌入表与门、emb_exact 时的嵌入表)是数字的,读回没有误差。"""
    out = {}
    for n in names:
        W = real[n]
        step, top = steps[n]
        side = n == "emb.weight" or ".gates." in n
        exact = side and (not e.side or (n == "emb.weight" and e.emb_exact))
        rn = e.emb_read_noise if n == "emb.weight" and e.emb_read_noise is not None else e.read_noise
        sd = 0.0 if exact else rn / math.sqrt(reads) * top * step
        out[n] = W + torch.randn(W.shape, generator=gen, device=W.device) * sd if sd else W.clone()
    return out


def emb_hook(model, table, e):
    """嵌入表已编程:查读回的计数表,加读噪声(训练时)与失调,再换成 q_emb 看到的值。
    电路判的是 z >= j - 1/2(count_levels),q_emb 判的是 x >= j·θ/T,所以 x = sign(z)·(|z| + 1/2)·θ/T,两边逐个比较器相同。"""
    T = model.q_emb.levels
    on = e.side and not e.emb_exact
    rn = (e.emb_read_noise if e.emb_read_noise is not None else e.read_noise) if on else 0.0
    off = 0.0 if e.emb_exact else e.offset

    def hook(mod, args, out):
        z = table[args[0]]
        if mod.training and rn:
            z = z * (1.0 + rn * torch.randn_like(z))
        z = z - off * T
        return torch.sign(z) * (z.abs() + 0.5) * (model.q_emb.thr.detach() / T)
    return hook


# ----------------------------------------------------------------------------- 微调

def packed_sha(packed):
    h = hashlib.sha256()
    for n in sorted(packed):
        c = packed[n]
        h.update(n.encode())
        if "packed" in c:
            h.update(c["packed"].numpy().tobytes())
            h.update(repr(c["scale"]).encode())
        else:
            h.update(repr((c["mantissa"], c["exponent"], c["unit"])).encode())
    return h.hexdigest()


def prepare(m, packed, rb, frozen, e, probe, thr_only=False):
    """m 是 bake 过的模型。挂假量化,步长换成 packed 里的(前向逐位不变,核对);frozen 里的段固定为读回值;
    其余的段注入误差。返回可训练参数的个数。"""
    m.eval()
    with torch.no_grad():
        before = m(probe)
    wq.attach(m)
    for name, mod, attr in wq.weight_tensors(m):
        fq = mod.parametrizations[attr][0]
        with torch.no_grad():
            fq.log_s.fill_(math.log(packed[name]["scale"]))
        if fq.step.item() != packed[name]["scale"]:
            raise RuntimeError(f"{name}: 步长 {fq.step.item()} 与 int4.pt 的 {packed[name]['scale']} 不同")
    with torch.no_grad():
        after = m(probe)
    if not torch.equal(before, after):
        raise RuntimeError("挂上假量化后前向与 bake 过的模型不同")
    wq.add_train_noise(m, wq.TrainNoise(prog=e.prog, sigma=e.sigma_g, read=e.read_noise, offset=e.offset), emb_table=False)
    for name, mod, attr in wq.weight_tensors(m):
        if thr_only or stage_of(name) in frozen:
            par = mod.parametrizations[attr]
            par[0].fixed = rb[name]
            par.original.requires_grad_(False)
            par[0].log_s.requires_grad_(False)
    if "emb" not in frozen:
        raise ValueError("嵌入表总是第一段编程")
    m.emb.weight.requires_grad_(False)
    m.q_emb.log_thr.requires_grad_(False)
    m._noise_handles.append(m.emb.register_forward_hook(emb_hook(m, rb["emb.weight"], e)))   # bake 会摘掉
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def finetune(m, packed, rb, frozen, e, args, seed, env, thr_only=False):
    """原地微调 m,bake 后返回新的 packed 与记录。frozen 段的码、步长必须不变(核对)。"""
    cfg, sl, demo, tokens, probe = env
    t0 = time.time()
    n_train = prepare(m, packed, rb, frozen, e, probe, thr_only)
    res = train(m, sl, demo, cfg, tokens, lr=args.lr, steps=args.steps, seed=seed, eval_every=args.steps, stop=False,
                log=lambda s: None)
    for _, mod, attr in wq.weight_tensors(m):
        mod.parametrizations[attr][0].fixed = None
    new = wq.export_codes(wq.bake(m))
    m.eval()
    for name, c in new.items():
        if ("packed" in c and (thr_only or stage_of(name) in frozen)
                and not (torch.equal(c["packed"], packed[name]["packed"]) and c["scale"] == packed[name]["scale"])):
            raise RuntimeError(f"{name} 已编程,微调后码或步长变了")
    return new, dict(trainable=n_train, seconds=round(time.time() - t0, 1), train_acc=res["final"]["token_acc"],
                     loss=res["history"][-1]["loss"] if res["history"] else None)


def run_chip(args, e, chip, env, model_env):
    """一块芯片的整个流程。返回写进 chip<c>.json 的字典。"""
    cfg, sl, demo, tokens, probe = env
    mcfg, sets, dev = model_env
    m, _, _ = load_model(Path(args.run) / "model.pt", sl, dev)
    packed = torch.load(Path(args.run) / "int4.pt", map_location="cpu")
    go = lambda: evaluate_chip(Int4CircuitLM(m, packed, e, chip), sl, mcfg, demo, sets, tokens)
    rb_chip = chip + args.rb_shift
    gen = torch.Generator(device=dev).manual_seed(rb_chip * 7919 + 17)     # 读回误差,与电路的随机数分开
    evals, ft, seen, rb = {"none": go()}, [], {}, {}
    sts = stages(m)
    plan = [(k, st) for k, st in enumerate(sts[:-1])] if args.mode == "progressive" else [(len(sts) - 1, "all")]
    for k, st in plan:
        real = realized(Int4CircuitLM(m, packed, e, rb_chip), m)
        if set(real) != {"emb.weight", *(n for n, _, _ in wq.weight_tensors(m))}:
            raise RuntimeError("实际值的参数名与模型的不一致")
        for n, W in seen.items():
            if not torch.equal(real[n], W):
                raise RuntimeError(f"{n} 已编程,重新搭电路后实际值变了")
        names = [n for n in real if st == "all" or stage_of(n) == st]
        rb.update(read_back(real, names, code_steps(m, packed), e, gen, args.reads))
        seen.update({n: real[n] for n in names})
        packed, info = finetune(m, packed, rb, set(sts[:k + 1]), e, args, seed=chip * 10 + k, env=env,
                                thr_only=args.mode == "thr")
        ft.append(dict(stage=st, **info))
        evals[f"after_{st}"] = go()
        print(f"  chip {chip} {st}: 训练 {info['train_acc']:.4f} ({info['seconds']} s) -> acc {evals[f'after_{st}']['token_acc']:.4f} "
              f"整句 {evals[f'after_{st}']['recall']:.4f}", flush=True)
    real = realized(Int4CircuitLM(m, packed, e, rb_chip), m)
    if not all(torch.equal(real[n], W) for n, W in seen.items()):
        raise RuntimeError("最终电路里已编程段的实际值变了")
    evals["final"] = evals[f"after_{plan[-1][1]}"]
    return dict(chip=chip, rb_chip=rb_chip, evals=evals, ft=ft, codes_sha256=packed_sha(packed))


# ----------------------------------------------------------------------------- 主程序

def write_atomic(path, obj):
    """先写临时文件再改名:并行的进程(同一个 tag)和出表脚本不会读到写了一半的文件。"""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def chip_list(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="已训好的 4 bit 模型(model.pt + int4.pt)")
    ap.add_argument("--ref", required=True, help="基准:同一种子、4000 步、不注入误差的 4 bit 模型")
    ap.add_argument("--tag", required=True, help="输出子目录名")
    ap.add_argument("--points", required=True, help="stress4 的点名,逗号分隔,如 prog=0.03,prog=0.04")
    ap.add_argument("--chips", required=True, help="芯片种子,如 100-109 或 200,201")
    ap.add_argument("--mode", default="progressive", choices=["progressive", "thr"])
    ap.add_argument("--steps", type=int, required=True, help="每段微调的步数(每步 64 句)")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--reads", type=int, default=16, help="读回时每个器件读几次取平均")
    ap.add_argument("--rb-shift", type=int, default=0, help="按种子 c + k 的芯片读回(换芯片对照)")
    ap.add_argument("--out", default="results/readback/eval")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    dev = get_device()
    _, sl0, _, _ = load_env()
    m0, mcfg, info = load_model(Path(args.run) / "model.pt", sl0, dev)
    if getattr(m0, "q_emb", None) is None:
        raise ValueError("只支持残差流量化的模型(二值、三值残差)")
    cfg, sl, demo, tokens = load_env(**info["sizes"])
    sets = eval_sets(sl, mcfg)
    probe = split_inputs_targets(tokens[:64].to(dev))[0]
    env, model_env = (cfg, sl, demo, tokens, probe), (mcfg, sets, dev)
    jobs = stress_jobs()
    root = Path(args.out) / args.tag
    settings = dict(run=args.run, ref=args.ref, mode=args.mode, steps=args.steps, lr=args.lr, reads=args.reads,
                    rb_shift=args.rb_shift, batch=cfg.batch_size, kind=info["kind"], levels=info["levels"])
    meta_path = root / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old["settings"] != settings:
            raise RuntimeError(f"{meta_path} 的设置与这次不同:{old['settings']} vs {settings}")
    else:
        pk0 = torch.load(Path(args.run) / "int4.pt", map_location="cpu")
        ideal = evaluate_chip(Int4CircuitLM(m0, pk0, IDEAL, 0), sl, mcfg, demo, sets, tokens)
        rm, _, _ = load_model(Path(args.ref) / "model.pt", sl0, dev)       # 与 stress4.py 相同:用被测模型的 cfg 与评估集
        ref = evaluate_chip(Int4CircuitLM(rm, torch.load(Path(args.ref) / "int4.pt", map_location="cpu"), IDEAL, 0),
                            sl, mcfg, demo, sets, tokens)
        root.mkdir(parents=True, exist_ok=True)
        write_atomic(meta_path, dict(settings=settings, ideal=ideal, ref_ideal=ref))
    del m0
    for point in args.points.split(","):
        axis, v, e = jobs[point]
        for chip in chip_list(args.chips):
            out = root / point / f"chip{chip}.json"
            if out.exists():
                continue
            t0 = time.time()
            r = run_chip(args, e, chip, env, model_env)
            r.update(point=point, axis=axis, value=v, errors=asdict(e), settings=settings, seconds=round(time.time() - t0, 1))
            out.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(out, r)
            f, n = r["evals"]["final"], r["evals"]["none"]
            print(f"{args.tag} {point} chip {chip}: 不微调 {n['token_acc']:.4f}/{n['recall']:.4f} -> 微调 "
                  f"{f['token_acc']:.4f}/{f['recall']:.4f} ({r['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
