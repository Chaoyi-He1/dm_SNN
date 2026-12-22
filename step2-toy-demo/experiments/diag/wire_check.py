"""线电阻模型的两项核对(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md,2026-12-21 13:20 PT 补充)。

    .venv/bin/python experiments/diag/wire_check.py          写 results/stress/wire/check.json

spice:用另写的稠密节点方程(numpy)按 SPICE 测试台的接法(每个权重两条行线 ±V、共用一条位线)重算 16 × 16 阵列的线电阻扫描,
       和仓库里 ngspice 的结果(step1-spiking-layer/results/spice-crossbar.json)比。权重和输入用同一个随机种子重新生成。
gated:芯片评估里不输入的行保持 0 V、仍接着(网络是线性的)。这里换成不输入的行断开(选通管关断),用理想电路上的真实输入抽样,
       每个读窗单独精确解,比两种接法的列输出差多少(以理想输出的均方根为 1)。只看每个矩阵离钳位和驱动最近的那一块。
       嵌入表一次只有一行有输入:按抽样位置的 token 取行,断开的接法用 solve_wires_one_row 精确解。
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

STEP2 = Path(__file__).resolve().parents[2]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.beam_eval import load_model                      # noqa: E402
from experiments.convert_lab import get_device, load_env           # noqa: E402
from snn_spec.circuit import G_OFF_RATIO, G_WINDOW, CrossbarModel, solve_wires, wired_codes   # noqa: E402
from toy_demo.circuit_int4 import IDEAL, Errors, Int4CircuitLM, code_steps             # noqa: E402
from toy_demo.data import split_inputs_targets                     # noqa: E402

RUNS = {"BR8_8k_abs2": "results/noise4/BR8_s0_abs2_8k", "TC4_abs2x4": "results/stress/train/TC4_s0_abs2_x4_b64"}


def nodal_shared_bitline(Gp, Gn, V, r):
    """SPICE 测试台的接法:Gp、Gn [列, 行];行 i 有 +V_i 和 −V_i 两条行线(各从左端驱动),第 j 列的两只器件接同一条位线,
    位线从行 0 往下、在最后一行之后钳在 0 V。V [窗, 行]。返回 [窗, 列] 的钳位电流。"""
    N, M = Gp.shape
    p, m, b = (lambda i, j: i * N + j), (lambda i, j: M * N + i * N + j), (lambda i, j: 2 * M * N + i * N + j)
    A, rhs, g = np.zeros((3 * M * N, 3 * M * N)), np.zeros((3 * M * N, len(V))), 1.0 / r

    def link(a, c, y):
        A[a, a] += y; A[c, c] += y; A[a, c] -= y; A[c, a] -= y

    for i in range(M):
        for j in range(N):
            for node, G, s in ((p, Gp, 1.0), (m, Gn, -1.0)):
                link(node(i, j), b(i, j), G[j, i])
                if j == 0:
                    A[node(i, 0), node(i, 0)] += g; rhs[node(i, 0)] += g * s * V[:, i]
                else:
                    link(node(i, j), node(i, j - 1), g)
            if i < M - 1:
                link(b(i, j), b(i + 1, j), g)
            else:
                A[b(i, j), b(i, j)] += g
    x = np.linalg.solve(A, rhs)
    return np.stack([x[b(M - 1, j)] * g for j in range(N)], 1)


def spice():
    ref = json.loads((STEP2.parent / "step1-spiking-layer/results/spice-crossbar.json").read_text(encoding="utf-8"))
    d, L, v = ref["d"], ref["levels"], ref["v_read"]
    rng = np.random.default_rng(0)                                 # 和 experiments/spice/crossbar.py 的 main 一样的顺序
    W = rng.normal(0, 0.5, (d, d))
    xs = np.array([list(rng.integers(-1, 2, d).astype(float)) for _ in range(16)] + [[1.0] * d])
    w_max = np.abs(W).max()
    n = np.rint(np.abs(W) / w_max * (L - 1)) * np.sign(W)
    dG = (ref["g_on"] - ref["g_off"]) / (L - 1)
    Gp, Gn = ref["g_off"] + np.maximum(n, 0) * dG, ref["g_off"] + np.maximum(-n, 0) * dG
    I0 = xs @ (Gp - Gn).T * v
    to_u = ref["t_int"] / 1e-11                                    # 积分电容 10 pF
    out = {}
    for rl, s in ref["r_line_sweep_R_mode"].items():
        if float(rl) == 0:
            continue
        I = nodal_shared_bitline(Gp, Gn, xs * v, float(rl))
        out[rl] = dict(nodal=float(np.abs(I - I0).max() * to_u), ngspice=s["u_max_abs_err"])
    return dict(what="积分电压的最大绝对误差(V)", ngspice_numerical_floor=ref["r_line_sweep_R_mode"]["0.0"]["u_max_abs_err"], rows=out)


@torch.no_grad()
def sample(run, n_pos=48, more=False):
    """理想电路上抽样的真实输入。more = False 只取每个块的 Wq、Wo、W1、W2 和输出头;True 再加 Wk、Wv、W3 和两个门的权重(接在后面,不影响前几个的抽样)。
    返回 (T, {矩阵名: (输入 [位置, 行], 码 [输出, 行])}, 嵌入表的码 [token, 输出], 有目标的位置的 token)。"""
    dev = get_device()
    _, sl, _, tokens = load_env()
    m, _, info = load_model(Path(run) / "model.pt", sl, dev)
    packed = torch.load(Path(run) / "int4.pt", map_location="cpu")
    ckt = Int4CircuitLM(m, packed, Errors(side=True) if more else IDEAL, 0)       # side:门也放在 crossbar 上(没有误差)
    T, seen = int(info["levels"]), {}
    call = CrossbarModel.__call__
    xbs = {f"blocks.{i}.{n}": x for i, s in enumerate(ckt.sims) for n, x in s.xb.items()} | {"head": ckt.head_xb} \
        | {f"blocks.{i}.{n}": s.gates.xb[n][0] for i, s in enumerate(ckt.sims) for n in ("Wa", "Wb") if more}
    names = {id(x): n for n, x in xbs.items()}

    def spy(self, x):
        if id(self) in names:
            seen.setdefault(names[id(self)], []).append(x.clone())
        return call(self, x)

    inputs, _, mask = split_inputs_targets(tokens[:256].to(dev))
    CrossbarModel.__call__ = spy
    try:
        ckt(inputs)
    finally:
        CrossbarModel.__call__ = call
    table = code_steps(m, packed)
    steps = {f"blocks.{i}.{n}": table[f"blocks.{i}.{'attn' if n in ('Wq', 'Wo') else 'ffn'}.{n}.weight"][0] for i in range(2)
             for n in ("Wq", "Wo", "W1", "W2")} | {"head": table["head.weight"][0]}
    if more:
        steps |= {f"blocks.{i}.{n}": table[f"blocks.{i}.{k}.{n}.weight"][0] for i in range(2)
                  for k, n in (("attn", "Wk"), ("attn", "Wv"), ("ffn", "W3"), ("attn.gates", "Wa"), ("attn.gates", "Wb"))}
    pick = torch.Generator().manual_seed(0)
    mats = {}
    for name in steps:
        x = torch.stack(seen[name], 1)[mask]                       # [位置, 行]
        x = x[torch.randperm(len(x), generator=pick)[:n_pos].to(dev)].double()
        W = xbs[name].W_eff.double()
        codes = torch.round(W / steps[name])                       # 理想电路:W = 码 × step
        if codes.abs().max() > 7 or (W - codes * steps[name]).abs().max() > 1e-5 * W.abs().max():
            raise RuntimeError(name)
        mats[name] = (x, codes)
    ideal = ckt.emb_xb.W_eff.double()                              # 嵌入表的码用它自己的级数(n_full = T),行 = token
    emb = torch.round(ideal / table["emb.weight"][0])
    if emb.abs().max() > T or (ideal - emb * table["emb.weight"][0]).abs().max() > 1e-5 * ideal.abs().max():
        raise RuntimeError("emb")
    return T, mats, emb, inputs[mask]


def windows(x, T, name):
    """[位置, 行] 的输入 → 每个有输入的读窗一行 {−1, 0, 1}。W2 的输入是两个脉冲数的乘积,单位 1/T²,其余 1/T;第 t 个读窗里脉冲数 > t 的行有输入。"""
    q = x.abs() * (T * T if name.endswith("W2") else T)
    cnt = torch.round(q)
    if (q - cnt).abs().max() > 1e-3:
        raise RuntimeError(f"{name}: 输入不是整数个脉冲")
    win = torch.stack([(cnt > t).double() * x.sign() for t in range(int(cnt.max()))], 1).flatten(0, 1)
    return win[win.abs().sum(1) > 0]


@torch.no_grad()
def gated(run, sizes=(64, 128), rs=(1.0, 3.0), n_pos=48):
    T, mats, codes_emb, tok = sample(run, n_pos)
    out = {}
    for name, (x, codes) in mats.items():
        for S in sizes:
            rows, outs = min(S, x.shape[1]), min(S // 2, codes.shape[0])
            c = codes[:outs, :rows].T.flip(0)                      # 第 0 行离钳位最近,放到最后
            g0 = 7 * G_OFF_RATIO
            G = torch.stack((c.clamp(min=0) + g0, (-c).clamp(min=0) + g0), -1).flatten(1)
            xx = x[:, :rows].flip(1)
            win = windows(xx, T, name)
            for r in rs:
                k = r * G_WINDOW / 7
                sg = lambda y: y[..., 0::2] - y[..., 1::2]
                lin = win @ sg(solve_wires((G * k)[None])[0] / k)
                on = win.abs()
                gate = torch.cat([sg(torch.einsum("bm,bmn->bn", w, solve_wires(G * k * o[..., None]) / k)) for w, o in zip(win.split(256), on.split(256))])
                ideal = win @ sg(G)
                rms = lambda a: a.pow(2).mean().sqrt().item()
                out[f"{name} S={S} r={r}"] = dict(windows=len(win), active_rows=on.sum(1).mean().item(), ir_drop=rms(lin - ideal) / rms(ideal),
                                                  gated_minus_linear=rms(gate - lin) / rms(ideal), gated_drop=rms(gate - ideal) / rms(ideal))
    codes, full = codes_emb, T
    g0 = full * G_OFF_RATIO
    for S in sizes:
        for r in rs:
            sim = {o: wired_codes((codes.T.clamp(min=0) + g0), ((-codes).T.clamp(min=0) + g0), r, full, S, None, o).T[tok] for o in (False, True)}
            c = codes[tok]
            rms = lambda a: a.pow(2).mean().sqrt().item()
            out[f"emb S={S} r={r}"] = dict(windows=len(tok), active_rows=1.0, ir_drop=rms(sim[False] - c) / rms(c),
                                           gated_minus_linear=rms(sim[True] - sim[False]) / rms(c), gated_drop=rms(sim[True] - c) / rms(c))
    return out


if __name__ == "__main__":
    res = dict(spice=spice())
    print(json.dumps(res, ensure_ascii=False, indent=1))
    res["gated"] = {k: gated(v) for k, v in RUNS.items()}
    for k, v in res["gated"].items():
        for n, s in v.items():
            print(k, n, {a: round(b, 4) for a, b in s.items()})
    p = Path("results/stress/wire/check.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
