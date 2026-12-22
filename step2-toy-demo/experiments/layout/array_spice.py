"""带着版图量出来的线电阻(行线、位线不同),用 ngspice 解一小块阵列,和行为级的节点解比。

    .venv/bin/python experiments/layout/array_spice.py --rc <run_all 写的 summary.json> --out <输出 json>

阵列、接法、器件、真实的码和读窗、误差的定义都和 experiments/diag/wire_spice.py 一样(直接用它的 tiles),只是行线和位线各用自己的电阻:
    ideal = 理想点积;spice / model = 对理想值的误差(差分电流,按读窗和列取均方根,以理想输出的均方根为 1);diff = SPICE 和模型之差。
行、位线电阻不同的解在这里另写了一个(写的时候 snn_spec.circuit.solve_wires 只收一个 r,后来才加了行、位线不同的参数);两个 r 相等时和 solve_wires 对过;
    model_max = 两条线都取较大的那个 r 时模型的误差。
    wire_diff = 只看导线那一部分时模型和 SPICE 差多少:两边都减去各自 r ≈ 0 时的电流再相减,以模型的导线误差为 1。
        (小阵列的导线误差只有千分之几,选通管自己的非线性约万分之一到二,会混进 diff 里;这一项把它去掉。)
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CWD, STEP2 = Path.cwd(), Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.diag.wire_spice import RUNS, tiles                  # noqa: E402  (导入时会切到 step2-toy-demo 目录)
from experiments.spice.crossbar import SEL_L, SEL_W, V_READ, V_SEL, r_on_sel      # noqa: E402
from experiments.spice.gf180 import HEADER, LINKS                    # noqa: E402
from experiments.spice.runner import run_ngspice                     # noqa: E402
from snn_spec.circuit import solve_wires                             # noqa: E402
import torch                                                         # noqa: E402

G_ON = 100e-6


def spice_currents(G, wins, r_row, r_bit, device, gate):
    """同 wire_spice.currents,行线每段 r_row、位线每段 r_bit。返回位线电流 [读窗, 单元](A)。"""
    M, N = G.shape
    ron = r_on_sel()
    L = ["* one tile", ".options reltol=1e-6 abstol=1e-14 vntol=1e-9"]
    for i in range(M):
        L += [f"Vr{i} rl{i}_0 0 0", f"Vg{i} g{i} 0 {V_SEL}"]
        for j in range(N):
            L.append(f"Rr{i}_{j} rl{i}_{j} rl{i}_{j + 1} {r_row:.6g}")
            L.append(f"Rb{i}_{j} bl{i}_{j} bl{i + 1}_{j} {r_bit:.6g}")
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
    log, _ = run_ngspice(HEADER + "\n".join(L + [".endc", ".end"]) + "\n", links=LINKS, timeout=7200)
    parts = re.split(r"WINDOW (\d+)", log)[1:]
    I = np.full((len(wins), N), np.nan)
    for k, body in zip(parts[::2], parts[1::2]):
        for j, v in re.findall(r"i\(vs(\d+)\)\s*=\s*([-+0-9.eE]+)", body):
            I[int(k), int(j)] = float(v)
    if np.isnan(I).any():
        raise RuntimeError(f"ngspice 缺结果:\n{log[-2000:]}")
    return I


def nodal(G, r_row, r_bit):
    """电阻网络精确解:行 i 加单位电压、其余行 0 V 时列 j 的钳位电流(等效电导,S),[行, 列]。
    行线从第 0 列一侧驱动(到第 0 列一段 r_row),位线在最后一行之后钳在 0 V(一段 r_bit)。做法同 solve_wires:逐列消去位线节点。"""
    M, N = G.shape
    eye = np.eye(M)
    lap = 2.0 * eye - np.diag(np.ones(M - 1), 1) - np.diag(np.ones(M - 1), -1)
    lap[0, 0] = 1.0
    P, R = [None] * N, [None] * N
    for j in range(N - 1, -1, -1):
        D = np.diag(G[:, j])
        P[j] = D - G[:, j, None] * np.linalg.solve(lap / r_bit + D, D)
        A = eye + r_row * P[j] if j == N - 1 else 2.0 * eye + r_row * P[j] - R[j + 1]
        R[j] = np.linalg.inv(A)
    out, U = np.empty_like(G), eye
    for j in range(N):
        U = R[j] @ U
        out[:, j] = P[j].sum(0) @ U
    return out


def dense(G, wins, r_row, r_bit):
    """同一个网络的稠密节点方程,每段电阻逐个列出来。只用来核对 nodal。"""
    M, N = G.shape
    a, b = (lambda i, j: i * N + j), (lambda i, j: M * N + i * N + j)
    A, rhs = np.zeros((2 * M * N, 2 * M * N)), np.zeros((2 * M * N, len(wins)))

    def link(p, q, y):
        A[p, p] += y
        if q is not None:
            A[q, q] += y; A[p, q] -= y; A[q, p] -= y

    for i in range(M):
        for j in range(N):
            link(a(i, j), b(i, j), G[i, j])
            link(a(i, j), a(i, j - 1) if j else None, 1 / r_row)
            link(b(i, j), b(i + 1, j) if i < M - 1 else None, 1 / r_bit)
        rhs[a(i, 0)] += V_READ * wins[:, i] / r_row
    x = np.linalg.solve(A, rhs)
    return np.stack([x[b(M - 1, j)] / r_bit for j in range(N)], 1)


def model_currents(G, wins, r_row, r_bit, gate):
    """行为级位线电流(A)。shared:没有输入的行接 0 V;row:没有输入的行断开(每个读窗各解一次)。"""
    if gate == "shared":
        return wins @ nodal(G, r_row, r_bit) * V_READ
    return np.stack([w @ nodal(G * np.abs(w)[:, None], r_row, r_bit) for w in wins]) * V_READ


def self_check():
    """三项核对:两个 r 相等时对 solve_wires;不等时对稠密节点方程;线性单元时对 ngspice。都以最大相对误差计。"""
    rng = np.random.default_rng(0)
    G = 1e-6 + 99e-6 * rng.integers(0, 8, (12, 10)) / 7
    w = rng.integers(-1, 2, (6, 12)).astype(float)
    r = 0.7
    lib = (solve_wires(torch.tensor(G * r)[None])[0] / r).numpy()
    rel = lambda x, y: float(np.abs(x - y).max() / np.abs(y).max())
    I = model_currents(G, w, 0.12, 0.54, "shared")
    return dict(vs_solve_wires_equal_r=rel(nodal(G, r, r), lib), vs_dense_unequal_r=rel(I, dense(G, w, 0.12, 0.54)),
                vs_ngspice_linear_cells=rel(spice_currents(G, w, 0.12, 0.54, "switch", "shared"), I))


def device_caps():
    """选通管自己的电容(ngspice 小信号,1 MHz):栅总电容(栅 3.3 V,源漏 0 V)和位线一侧的结电容 + 交叠(栅 0 V)。
    扩散面积、周长取双指版图提取出来的值:共用的源按一半算给一个单元(两指各 0.26 µm² / 1.52 µm)。"""
    geo = "as=0.26p ps=1.52u ad=0.26p pd=1.52u"
    net = HEADER + f"""* caps
M1 0 g 0 0 nmos_3p3 W=1u L=0.28u {geo}
M2 0 g 0 0 nmos_3p3 W=1u L=0.28u {geo}
Vg g 0 dc {V_SEL} ac 1
M3 0 0 s 0 nmos_3p3 W=1u L=0.28u {geo}
M4 0 0 s 0 nmos_3p3 W=1u L=0.28u {geo}
Vs s 0 dc 0 ac 1
.control
ac lin 1 1e6 1e6
let cg = -imag(i(vg))/(2*pi*1e6)*1e15
let cs = -imag(i(vs))/(2*pi*1e6)*1e15
print cg cs
.endc
.end
"""
    log, _ = run_ngspice(net, links=LINKS)
    v = dict(re.findall(r"^(cg|cs) = ([-+0-9.eE]+)", log, re.M))
    if len(v) != 2:
        raise RuntimeError(log[-1500:])
    return dict(gate_fF=float(v["cg"]), bitline_side_fF=float(v["cs"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--windows", type=int, default=12)
    ap.add_argument("--sizes", default="16,64")
    args = ap.parse_args()
    args.rc, args.out = CWD / args.rc, CWD / args.out
    rc = json.loads(args.rc.read_text(encoding="utf-8"))["cells"]
    r_sets = {k: (v["nominal"]["r_ohm"]["row"], v["nominal"]["r_ohm"]["bit"]) for k, v in rc.items()}
    r_sets["r≈0"] = (0.001, 0.001)
    r_on_sel()
    todo = []
    for S in map(int, args.sizes.split(",")):
        for line, run in RUNS.items():
            for name, G, win, _ in tiles(run, S, args.windows):
                for rs, (rr, rb) in r_sets.items():
                    for gate in ("shared", "row"):
                        todo.append((dict(line=line, S=S, matrix=name, layout=rs, r_row=rr, r_bit=rb, gate=gate), G, win))
        full = np.full((S, S), G_ON)                                           # 最坏负载:全部单元 100 µS、全部行 +0.2 V
        for rs, (rr, rb) in r_sets.items():
            todo.append((dict(line="满载", S=S, matrix="全部 100 µS", layout=rs, r_row=rr, r_bit=rb, gate="shared"), full, np.ones((1, S))))
    sg = lambda a: a[:, 0::2] - a[:, 1::2]
    rms = lambda a: float(np.sqrt((a ** 2).mean()))

    def one(t):
        k, G, win = t
        f = (lambda a: a) if k["line"] == "满载" else sg                        # 满载时正负两列一样,差分是 0,改看单条位线
        ideal, big = f(win @ G * V_READ), max(k["r_row"], k["r_bit"])
        sim = f(spice_currents(G, win, k["r_row"], k["r_bit"], "nmos", k["gate"]))
        mod = f(model_currents(G, win, k["r_row"], k["r_bit"], k["gate"]))
        mx = f(model_currents(G, win, big, big, k["gate"]))
        n = rms(ideal)
        res = dict(k, spice=rms(sim - ideal) / n, model=rms(mod - ideal) / n, diff=rms(sim - mod) / n, slope=float((sim * mod).sum() / (mod * mod).sum()),
                   model_max=rms(mx - ideal) / n, diff_max=rms(sim - mx) / n, _sim=sim, _mod=mod)
        res["diff_over_spice"] = res["diff"] / res["spice"]
        res["max_over_model"] = res["model_max"] / res["model"]
        print(json.dumps({a: (round(b, 6) if isinstance(b, float) else b) for a, b in res.items() if a[0] != "_"}, ensure_ascii=False), flush=True)
        return res

    with ThreadPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(one, todo))
    key = lambda q: (q["line"], q["S"], q["matrix"], q["gate"])
    zero = {key(q): q for q in rows if q["layout"] == "r≈0"}
    for q in rows:
        z = zero[key(q)]
        if q is not z:
            q["wire_diff"] = rms((q["_sim"] - z["_sim"]) - (q["_mod"] - z["_mod"])) / rms(q["_mod"] - z["_mod"])
    rows = [{a: b for a, b in q.items() if a[0] != "_"} for q in rows]
    out = dict(r_on=r_on_sel(), windows=args.windows, self_check=self_check(), device_caps=device_caps(), rows=rows)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
