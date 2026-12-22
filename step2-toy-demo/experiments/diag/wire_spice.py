"""用 ngspice 核对导线电阻的行为级模型(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md,2026-12-21 16:50 PT 补充)。

    source /data/chaoyihe/dm_snn/eda/activate      # ngspice 要在 PATH 里
    .venv/bin/python experiments/diag/wire_spice.py [--jobs 12]      写 results/stress/wire/spice.json,打印表

一个小块:一行一条行线,一个权重占相邻两个单元(正、负各一条位线),行线、位线每个单元一段 r,位线末端钳在 0 V。单元 = 忆阻电阻(1/G − R_on)+ 选通管。
器件:"switch" = 整个单元是一个线性电阻 1/G(只查接法和单位,只有全阵列导通的接法),"nmos" = GF180MCU nmos_3p3(W/L 2/0.28 µm,栅 3.3 V)。
栅极:"shared" = 全阵列导通,没有输入的行接 0 V(对 solve_wires);"row" = 没有输入的行关断(对只接有输入的行的解)。直流工作点,读电压 ±0.2 V。
误差都按读窗和列取均方根,以理想输出的均方根为 1:spice / model = 对理想值的误差,diff = 两者之差。
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

STEP2 = Path(__file__).resolve().parents[2]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.diag.wire_check import RUNS, sample, windows        # noqa: E402  先导入它,step1 的包才找得到
from experiments.spice.crossbar import SEL_L, SEL_W, V_READ, V_SEL, r_on_sel      # noqa: E402
from experiments.spice.gf180 import HEADER, LINKS                    # noqa: E402
from experiments.spice.runner import run_ngspice                     # noqa: E402
from snn_spec.circuit import G_OFF_RATIO, G_WINDOW, solve_wires, solve_wires_one_row        # noqa: E402

OUT = Path("results/stress/wire/spice.json")


def currents(G, wins, r, device, gate):
    """G [行, 单元](S),最后一行离钳位最近;wins [读窗, 行] ∈ {−1, 0, 1}。返回 ngspice 的位线电流 [读窗, 单元](A)。"""
    M, N = G.shape
    ron = r_on_sel()
    L = ["* one tile", ".options reltol=1e-6 abstol=1e-14 vntol=1e-9"]
    for i in range(M):
        L += [f"Vr{i} rl{i}_0 0 0", f"Vg{i} g{i} 0 {V_SEL}"]
        for j in range(N):
            L.append(f"Rr{i}_{j} rl{i}_{j} rl{i}_{j + 1} {r:.6g}")
            L.append(f"Rb{i}_{j} bl{i}_{j} bl{i + 1}_{j} {r:.6g}")
            if device == "switch":
                L.append(f"Rm{i}_{j} rl{i}_{j + 1} bl{i}_{j} {1.0 / G[i, j]:.9g}")
            else:
                L.append(f"Rm{i}_{j} rl{i}_{j + 1} m{i}_{j} {1.0 / G[i, j] - ron:.9g}")
                L.append(f"M{i}_{j} m{i}_{j} g{i} bl{i}_{j} 0 nmos_3p3 W={SEL_W:.3g} L={SEL_L:.3g}")
    L += [f"Vs{j} bl{M}_{j} 0 0" for j in range(N)] + [".control", "set numdgt=12"]
    for k, w in enumerate(wins):
        for i in range(M):
            L.append(f"alter vr{i} = {V_READ * w[i]:.6g}")
            if gate == "row":
                L.append(f"alter vg{i} = {V_SEL if w[i] else 0.0:.6g}")
        L += ["op", f"echo WINDOW {k}"] + [f"print i(vs{j})" for j in range(N)]
    L += [".endc", ".end"]
    log, _ = run_ngspice(HEADER + "\n".join(L) + "\n", links=LINKS, timeout=7200)
    parts = re.split(r"WINDOW (\d+)", log)[1:]
    I = np.full((len(wins), N), np.nan)
    for k, body in zip(parts[::2], parts[1::2]):
        for j, v in re.findall(r"i\(vs(\d+)\)\s*=\s*([-+0-9.eE]+)", body):
            I[int(k), int(j)] = float(v)
    if np.isnan(I).any():
        raise RuntimeError(f"ngspice 缺结果:\n{log[-2000:]}")
    return I


def model(G, wins, r, gate, one_row):
    """行为级模型的位线电流(A):shared → solve_wires,row → 只接有输入的行(嵌入表用 solve_wires_one_row)。"""
    K, w = torch.tensor(G * r), torch.tensor(wins)
    if gate == "shared":
        E = w @ solve_wires(K[None])[0]
    elif one_row:
        E = w @ solve_wires_one_row(K)
    else:
        E = torch.stack([x @ solve_wires((K * x.abs()[:, None])[None])[0] for x in w])
    return (E * V_READ / r).numpy()


def tiles(run, S, n_win):
    """[(矩阵名, 每个单元的电导 [行, 单元](S), 读窗 [n, 行], 一级 ΔG(S))]"""
    T, mats, emb, _ = sample(run)
    out = []
    for name in ("blocks.0.W1", "head", "emb"):
        full = T if name == "emb" else 7
        if name == "emb":                                          # 一次一行:从近到远均匀取 n_win 行
            c = emb[:S, :S // 2].flip(0)
            win = torch.eye(len(c), dtype=torch.float64)[torch.linspace(0, len(c) - 1, n_win).round().long()]
        else:
            x, codes = mats[name]
            c = codes[:S // 2, :S].T.flip(0)
            win = windows(x[:, :S].flip(1), T, name)
            win = win[torch.linspace(0, len(win) - 1, n_win).round().long()]
        dG = G_WINDOW / full
        g = torch.stack((c.clamp(min=0), (-c).clamp(min=0)), -1).flatten(1).cpu().numpy() * dG + full * G_OFF_RATIO * dG
        out.append((name, g, win.cpu().numpy(), dG))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--windows", type=int, default=12)
    ap.add_argument("--sizes", default="32,64,128")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    todo = []
    for line, run in RUNS.items():
        for S in map(int, args.sizes.split(",")):
            for name, G, win, dG in tiles(run, S, args.windows):
                for r in (0.001, 1.0, 3.0):
                    for gate, device in ([("shared", "switch")] if S == 32 else []) + [("shared", "nmos"), ("row", "nmos")]:
                        todo.append((dict(line=line, S=S, matrix=name, r=r, gate=gate, device=device), G, win))
    r_on_sel()
    sg = lambda a: a[:, 0::2] - a[:, 1::2]
    rms = lambda a: float(np.sqrt((a ** 2).mean()))

    def one(t):
        k, G, win = t
        ideal = sg(win @ G * V_READ)
        sim = sg(currents(G, win, k["r"], k["device"], k["gate"]))
        mod = sg(model(G, win, k["r"], k["gate"], k["matrix"] == "emb"))
        n = rms(ideal)
        slope = float((sim * mod).sum() / (mod * mod).sum())       # SPICE 对模型的回归斜率:< 1 即 SPICE 的信号更小
        res = dict(k, spice=rms(sim - ideal) / n, model=rms(mod - ideal) / n, diff=rms(sim - mod) / n, slope=slope)
        res["diff_over_spice"] = res["diff"] / res["spice"] if res["spice"] else None
        print(json.dumps({a: (round(b, 5) if isinstance(b, float) else b) for a, b in res.items()}, ensure_ascii=False), flush=True)
        return res

    with ThreadPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(one, todo))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for S in map(int, args.sizes.split(",")):
        for device in ("switch", "nmos"):
            x = [q for q in rows if q["S"] == S and q["device"] == device]
            y = [q["diff_over_spice"] for q in x if q["r"] >= 1]
            if x:
                print(f"S={S} {device}: r >= 1 时差 / SPICE 压降误差 {min(y):.5f}–{max(y):.5f};r = 0.001 时 SPICE 对理想的误差最大 {max(q['spice'] for q in x if q['r'] < 1):.5f}")
    Path(args.out).write_text(json.dumps(dict(r_on=r_on_sel(), windows=args.windows, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
