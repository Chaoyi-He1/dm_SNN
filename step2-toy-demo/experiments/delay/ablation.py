"""最短的读窗卡在哪一项:在 tw_* / twf_* 的一档上把某几项误差改回 N1 的值(没有延迟),看还掉不掉;或者只把放大器的时间常数乘一个倍数(最慢的工艺角慢 1.6–2 倍)。

    .venv/bin/python experiments/delay/ablation.py --list > jobs.txt      # 全部的命令,交给 experiments/run_queue.py
    .venv/bin/python experiments/delay/ablation.py --collect              # 合成 results/delay/ablation.json 并打印

芯片用复核的前 10 块(1300–1309),三个种子。小样本,只用来看原因,不改上限。
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

OUT = Path("results/delay/ablation")
MODELS = {"推荐": ("results/stress/train/TC4W_s{}_abs4r5_x4_b64", "results/stress/train/TC4W_s{}_int4"),
          "二值 T=8": ("results/noise4/BR8_s{}_abs2_8k", "results/quant4/BR8_s{}_int4")}
THR, READ, MEM, CMP = "thr_sigma", "read_noise,emb_read_noise", "write_err,read_err", "cmp_noise,emb_cmp_noise"
# (模型, 轴, 读窗 ns, 改回 N1 的项, 时间常数的倍数)
CASES = [("推荐", "tw_slow", 50, "", 1), ("推荐", "tw_slow", 50, "late_tau", 1),
         ("推荐", "tw_mid", 3, "", 1), ("推荐", "tw_mid", 3, "late_tau", 1), ("推荐", "tw_mid", 3, "pulse,pulse_row", 1), ("推荐", "tw_mid", 3, "leak_shift,leak_shift_mem", 1),
         ("推荐", "twf_mid", 15, "", 1), ("推荐", "twf_mid", 15, "late_tau", 1), *[("推荐", "twf_mid", 15, d, 1) for d in (THR, READ, MEM, CMP)],
         ("推荐", "tw_slow", 100, "", 1.6), ("推荐", "tw_slow", 100, "", 2), ("推荐", "tw_slow", 150, "", 2), ("推荐", "twf_slow", 100, "", 1.6),
         ("二值 T=8", "tw_slow", 100, "", 1), ("二值 T=8", "tw_slow", 100, "late_tau", 1), ("二值 T=8", "tw_slow", 150, "", 1), ("二值 T=8", "tw_slow", 150, "cmp_slot", 1),
         ("二值 T=8", "twf_mid", 50, "", 1), *[("二值 T=8", "twf_mid", 50, d, 1) for d in ("late_tau", THR, READ, MEM, CMP)]]


def run(case, s, chips=10, seed0=1300):
    import torch
    from experiments import stress4 as st
    name, axis, tw, drop, tau_x = CASES[case]
    torch.set_num_threads(1)
    dev = st.get_device()
    _, sl, demo, tokens = st.load_env()

    def build(d):
        m, cfg, _ = st.load_model(Path(d) / "model.pt", sl, dev)
        return m, cfg, torch.load(Path(d) / "int4.pt", map_location="cpu")

    (m, cfg, pk), (rm, _, rpk) = (build(p.format(s)) for p in MODELS[name])
    sets = st.eval_sets(sl, cfg)
    go = lambda model, p, e, seed: st.evaluate_chip(st.Int4CircuitLM(model, p, e, seed), sl, cfg, demo, sets, tokens)
    e = st.AXES[axis][1](tw)
    e = replace(e, **{"late_tau": e.late_tau * tau_x, **{k: getattr(st.N1, k) for k in drop.split(",") if k}})
    d = st.with_ref(st.summarise([go(m, pk, e, seed0 + i) for i in range(chips)], go(m, pk, st.IDEAL, 0)), go(rm, rpk, st.IDEAL, 0))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{case:02d}_s{s}.json").write_text(json.dumps(dict(model=name, axis=axis, t_read_ns=tw, drop=drop, tau_x=tau_x, seed=s, chips=chips, chip_seed=seed0,
                                                               acc_drop_pt=d["ref_acc_drop_pt"], recall_drop_pt=d["ref_recall_drop_pt"], meets=d["ref_meets"]), ensure_ascii=False), encoding="utf-8")


def collect():
    rows = []
    for i, (name, axis, tw, drop, tau_x) in enumerate(CASES):
        got = [json.loads((OUT / f"{i:02d}_s{s}.json").read_text(encoding="utf-8")) for s in range(3)]
        rows.append(dict(model=name, axis=axis, t_read_ns=tw, drop=drop, tau_x=tau_x, chips=got[0]["chips"], chip_seed=got[0]["chip_seed"], meets=all(g["meets"] for g in got),
                         acc_drop_pt=[g["acc_drop_pt"] for g in got], recall_drop_pt=[g["recall_drop_pt"] for g in got]))
        print(f"{name} {axis} {tw} ns 时间常数 ×{tau_x} 改回:{drop or '无'} | token 掉", " / ".join(f"{x:.2f}" for x in rows[-1]["acc_drop_pt"]),
              "| 整句掉", " / ".join(f"{x:.1f}" for x in rows[-1]["recall_drop_pt"]), "过" if rows[-1]["meets"] else "不过")
    Path(f"{OUT}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--case", type=int)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.list:
        print("\n".join(f".venv/bin/python experiments/delay/ablation.py --case {i} --seed {s}" for i in sorted(range(len(CASES)), key=lambda i: CASES[i][0] == "推荐") for s in range(3)))
    elif a.collect:
        collect()
    else:
        run(a.case, a.seed)
