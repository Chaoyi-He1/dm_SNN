"""延迟的小样本对照共用的部分:两个主要的模型、三个种子、各 10 块芯片(1300–1309,复核用的前 10 块),以基准计(判法同 stress4.py)。
只用来看原因和前提,不改 tables.md 里的上限。每个脚本给出 CASES(每项一个字典,必有 model)和 make(case, 模型, int4 包, 芯片的种子) -> 电路,再调用 cli:

    .venv/bin/python experiments/delay/<脚本>.py --list > jobs.txt        # 全部的命令,交给 experiments/run_queue.py
    .venv/bin/python experiments/delay/<脚本>.py --collect                # 合成 results/delay/<脚本>.json 并打印
"""
import argparse
import json
import os
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

PARTS = Path(os.environ.get("PARTS", "/data/chaoyihe/dm_snn/run-parts/delay-small"))
MODELS = {"推荐的": ("results/stress/train/TC4W_s{}_abs4r5_x4_b64", "results/stress/train/TC4W_s{}_int4"),
          "二值 T=8": ("results/noise4/BR8_s{}_abs2_8k", "results/quant4/BR8_s{}_int4")}
SEEDS, CHIPS, SEED0 = 3, 10, 1300


def run(name, cases, make, i, s):
    import torch
    from experiments import stress4 as st
    case = cases[i]
    torch.set_num_threads(1)
    dev = st.get_device()
    _, sl, demo, tokens = st.load_env()

    def build(d):
        m, cfg, _ = st.load_model(Path(d) / "model.pt", sl, dev)
        return m, cfg, torch.load(Path(d) / "int4.pt", map_location="cpu")

    (m, cfg, pk), (rm, _, rpk) = (build(p.format(s)) for p in MODELS[case["model"]])
    sets = st.eval_sets(sl, cfg)
    go = lambda ckt: st.evaluate_chip(ckt, sl, cfg, demo, sets, tokens)
    chips = [go(make(case, m, pk, SEED0 + c)) for c in range(CHIPS)]
    d = st.with_ref(st.summarise(chips, go(st.Int4CircuitLM(m, pk, st.IDEAL, 0))), go(st.Int4CircuitLM(rm, rpk, st.IDEAL, 0)))
    out = PARTS / name / f"{i:03d}_s{s}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(case=case, seed=s, chips=[{k: c[k] for k in ("token_acc", "recall")} for c in chips],
                                   acc_drop_pt=d["ref_acc_drop_pt"], recall_drop_pt=d["ref_recall_drop_pt"], meets=d["ref_meets"]), ensure_ascii=False), encoding="utf-8")


def collect(name, cases):
    rows = []
    for i, case in enumerate(cases):
        got = [json.loads((PARTS / name / f"{i:03d}_s{s}.json").read_text(encoding="utf-8")) for s in range(SEEDS)]
        if any(g["case"] != case for g in got):
            raise RuntimeError(f"第 {i} 项的设置和算的时候不一样,要重跑")
        rows.append(dict(case, meets=all(g["meets"] for g in got), acc_drop_pt=[g["acc_drop_pt"] for g in got], recall_drop_pt=[g["recall_drop_pt"] for g in got],
                         n_chips=CHIPS, chip_seed=SEED0))
        print(" ".join(f"{k}={v}" for k, v in case.items()), "| token 掉", " / ".join(f"{x:.2f}" for x in rows[-1]["acc_drop_pt"]),
              "| 整句掉", " / ".join(f"{x:.1f}" for x in rows[-1]["recall_drop_pt"]), "| 过" if rows[-1]["meets"] else "| 不过")
    (STEP2 / "results" / "delay" / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def cli(name, cases, make):
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--case", type=int)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    os.chdir(STEP2)
    if a.list:                                              # 二值的慢,排在前面
        for i in sorted(range(len(cases)), key=lambda i: cases[i]["model"] == "推荐的"):
            for s in range(SEEDS):
                print(f".venv/bin/python experiments/delay/{name}.py --case {i} --seed {s}")
    elif a.collect:
        collect(name, cases)
    else:
        run(name, cases, make, a.case, a.seed)
