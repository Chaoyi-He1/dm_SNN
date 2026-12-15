"""只用 4 bit 整数码的推理引擎(二值残差 src、T = 8),独立于 toy_demo / snn_spec 的模型代码,用来给 quant4 的结果对账。

权重是整数码 n,电流是 n × 脉冲计数的整数和,各层阈值是折叠后的 m·2^e,残差流是 0..8 的饱和计数,输出头是整数 argmax;
每张量的缩放系数只在门(sigmoid 之前)用到。泄漏、状态 S、门是 float64。
tie:eps = 与 PyTorch 模型同一规则(比较和复位都乘 exp(-1e-5));fire / hold = 恰好相等时发放 / 不发放;rand = 平局随机。

在 step2-toy-demo 目录执行:
    .venv/bin/python experiments/quant4_integer.py --runs results/quant4/BR8_s0_int4,results/quant4/BR8_s1_int4
"""
import argparse
import math
import os
import sys
from pathlib import Path

import torch
LEAK, T, H, DK, DV, A0, A1 = 0.9, 8, 4, 32, 32, 0.5, 0.99
POINTS = ("q","k","v","pre","out","m1","g","u","y2","m2")

def unpack(c):
    b = c["packed"].tolist()
    nib = []
    for x in b: nib += [x & 15, x >> 4]             # low nibble first
    n = math.prod(c["shape"])
    assert len(nib) - n in (0, 1)
    nib = nib[:n]
    if c["signed"]: nib = [x - 16 if x > 7 else x for x in nib]
    return torch.tensor(nib, dtype=torch.int64).view(*c["shape"])

class Engine:
    """tie: 'fire' exact lattice threshold, equality fires; 'hold' equality does not fire;
    'eps' reproduces the PyTorch convention: threshold *and* reset multiplied by exp(-eps)."""
    def __init__(self, packed, dev="cpu", tie="fire", eps=1e-5, tol=1e-9, leak=LEAK, gen=None):
        self.gen = gen
        self.dev, self.tie, self.eps, self.tol, self.leak = dev, tie, eps, tol, leak
        self.n = {k: unpack(c).to(dev).double() for k, c in packed.items() if "packed" in c}
        # gates: the only place a scale enters
        self.gs = {k: packed[k]["scale"] for k in self.n if ".gates." in k}
        self.th = {}
        for k, c in packed.items():
            if "mantissa" in c:
                assert 8 <= c["mantissa"] <= 15
                self.th[k[:-4]] = c["mantissa"] * 2.0 ** c["exponent"]      # theta/s (sn_pre: absolute); "unit" unused
        self.stats = None
    def lif(self, name, U, I, per_spike, signed):
        U = self.leak * U + I
        th = per_spike * math.exp(-self.eps) if self.tie == "eps" else per_spike
        x = U / th
        ax = x.abs() if signed else x
        if self.tie == "fire":   c = torch.floor(ax + self.tol)
        elif self.tie == "hold": c = torch.ceil(ax - self.tol) - 1
        elif self.tie == "cmp":  c = torch.floor(ax / math.exp(-self.eps))     # offset in the comparison only
        elif self.tie == "rand":                                               # exact ties decided by a coin
            j = torch.round(ax); eq = (ax - j).abs() < self.tol
            c = torch.where(eq, j - (torch.rand(ax.shape, generator=self.gen, device=ax.device) < 0.5).double(), torch.floor(ax))
        else:                    c = torch.floor(ax)
        c = c.clamp(0, T)
        if signed: c = c * torch.sign(x)
        if self.stats is not None: self.stats.append((name, U / per_spike))
        return c, U - th * c
    def run(self, tokens, record=False, want_logits=False):
        """tokens [B, L] -> pred [B, L]; optionally records {point: [B, L, C] int8}, margins {point: [B, L, C] f64}"""
        B, L = tokens.shape
        n, d, z = self.n, self.dev, lambda c: torch.zeros(B, c, dtype=torch.float64, device=self.dev)
        st = [dict(q=z(H*DK), k=z(H*DK), v=z(H*DV), pre=z(H*DV), out=z(128), g=z(256), u=z(256), y2=z(128),
                   S=torch.zeros(B, H, DK, DV, dtype=torch.float64, device=d)) for _ in range(2)]
        preds, logits, R, M = [], [], {}, {}
        def put(D, k, v): D.setdefault(k, []).append(v)
        self.maxI = getattr(self, "maxI", {})
        for t in range(L):
            cr = n["emb.weight"][tokens[:, t]]
            if record: put(R, "emb", cr.to(torch.int8))
            for b in range(2):
                a, f, s = f"blocks.{b}.attn.", f"blocks.{b}.ffn.", st[b]
                W = lambda key, x: x @ n[key + ".weight"].T
                if record: self.stats = []
                g = lambda w: self.gs[a+f"gates.{w}.weight"] * W(a+f"gates.{w}", cr) / T + self.gs[a+f"gates.{w}.bias"] * n[a+f"gates.{w}.bias"]
                alpha, beta = A0 + (A1 - A0) * torch.sigmoid(g("Wa")), torch.sigmoid(g("Wb"))
                th = lambda p: self.th[f"blocks.{b}.{p}"]
                cq, s["q"] = self.lif("q", s["q"], W(a+"Wq", cr), th("sn_q"), False)
                ck, s["k"] = self.lif("k", s["k"], W(a+"Wk", cr), th("sn_k"), True)
                cv, s["v"] = self.lif("v", s["v"], W(a+"Wv", cr), th("sn_v"), True)
                q, k, v = cq.view(B,H,DK)/T, ck.view(B,H,DK)/T/math.sqrt(DK), cv.view(B,H,DV)/T
                S = alpha[:,:,None,None] * s["S"]
                r = torch.matmul(S.transpose(2,3), k.unsqueeze(-1)).squeeze(-1)
                S = S + k.unsqueeze(-1) * (beta[:,:,None]*(v-r)).unsqueeze(-2)
                o = torch.matmul(S.transpose(2,3), q.unsqueeze(-1)).squeeze(-1).reshape(B, H*DV)
                s["S"] = S
                cp, s["pre"] = self.lif("pre", s["pre"], o, th("sn_pre")/T, True)
                co, s["out"] = self.lif("out", s["out"], W(a+"Wo", cp), th("sn_out"), True)
                cm = (cr + co).clamp(0, T)
                cg, s["g"] = self.lif("g", s["g"], W(f+"W1", cm), th("sn_1"), False)
                cu, s["u"] = self.lif("u", s["u"], W(f+"W3", cm), th("sn_3"), True)
                I2 = W(f+"W2", cg*cu)                            # integer events cg*cu in units s/T^2 -> threshold *T
                cy, s["y2"] = self.lif("y2", s["y2"], I2, T*th("sn_2"), True)
                self.maxI[b] = max(self.maxI.get(b, 0), I2.abs().max().item())
                cn = (cm + cy).clamp(0, T)
                if record:
                    for p, c in zip(POINTS, (cq, ck, cv, cp, co, cm, cg, cu, cy, cn)): put(R, f"{b}.{p}", c.to(torch.int8))
                    for p, x in self.stats: put(M, f"{b}.{p}", x)
                    put(R, f"{b}.alpha", alpha); put(R, f"{b}.beta", beta)
                cr = cn
            lg = cr @ n["head.weight"].T
            preds.append(first_argmax(lg))
            if want_logits: logits.append(lg.to(torch.int32))
        self.stats = None
        out = dict(pred=torch.stack(preds, 1))
        if want_logits: out["logits"] = torch.stack(logits, 1)
        if record:
            out["rec"] = {k: torch.stack(v, 1) for k, v in R.items()}
            out["mem"] = {k: torch.stack(v, 1) for k, v in M.items()}
        return out

def first_argmax(x):
    V = x.shape[-1]
    idx = torch.arange(V, device=x.device)
    return torch.where(x == x.max(-1, keepdim=True).values, idx, V).min(-1).values


def main(argv=None):
    """与 PyTorch 的 model.pt 逐预测比较,并测平局随机决定时的准确率。只有这里用到仓库的模型代码。"""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True)
    args = ap.parse_args(argv)
    step2 = Path(__file__).resolve().parents[1]
    os.chdir(step2)
    sys.path.insert(0, str(step2))
    from experiments.beam_eval import load_model
    from experiments.convert_lab import get_device, load_env
    from toy_demo.data import split_inputs_targets
    dev = get_device()
    _, sl, _, tok = load_env()
    _, y, k = split_inputs_targets(tok)
    chunks = [tok[i:i + 256, :-1].to(dev) for i in range(0, len(tok), 256)]
    acc = lambda p: round(((p == y) & k).sum().item() / k.sum().item(), 5)
    for run in args.runs.split(","):
        m, _, info = load_model(f"{run}/model.pt", sl, dev)
        if info.get("merge") != "src" or info["levels"] != T:
            raise ValueError(f"{run}: 引擎只支持二值 src、T = {T}")
        with torch.no_grad():
            ref = torch.cat([m(c).argmax(-1).cpu() for c in chunks])
        codes = torch.load(f"{run}/int4.pt", map_location="cpu")
        go = lambda **kw: torch.cat([Engine(codes, dev, **kw).run(c)["pred"].cpu() for c in chunks])
        p = go(tie="eps")
        rnd = [acc(go(tie="rand", gen=torch.Generator(device=dev).manual_seed(s))) for s in range(4)]
        print(f"{Path(run).name}: PyTorch {acc(ref)},整数引擎 {acc(p)},不同的预测 {int(((p != ref) & k).sum())}/{int(k.sum())};"
              f"平局随机(4 个种子){rnd}", flush=True)


if __name__ == "__main__":
    main()
