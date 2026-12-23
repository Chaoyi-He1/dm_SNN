"""压力测试各条线每 token 的能量(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md,2026-12-20 02:01 PT 补充第三件)。

能量模型、参数、事件计数全部沿用 experiments/quant4_energy.py(即 main 上 energy_{params,events,model}.py 的 65 nm 主列、输出头 crossbar + ADC,
电导直接由 int4 码决定),只用 "full" 映射:码 7 → G_on,也就是压力测试 N1_full 的映射,上限都是在它上面测的。
脉冲数用软件理想模型在完整的 4003 句上数(count_events),不是 N1 芯片上的。

每个权重 N 对器件(能量模型里没有,这里按分项换算;Int4CircuitLM 里 N1 下所有 crossbar 都用 N 对):
  读窗不变   导通、栅、线、关态漏电 × N;积分器、ADC、神经元、比较器、gain cell 不变
  读窗 1/N   每个输出的信号电荷同 1 对:导通 × 1,栅和线 × N,关态漏电 × 1,积分器 × 1/N
压力测试的仿真没有给 N 倍电流记好处(读噪声、阈值失配仍按输出的比例),两种假设都没有测准确率,只给一个范围。

在 step2-toy-demo 下:
    .venv/bin/python experiments/stress4_energy.py                 # 算 LINES 里还没算的运行,写 results/stress/energy.json 和 energy.md
    .venv/bin/python experiments/stress4_energy.py --table-only    # 只由 energy.json 重新生成 energy.md
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

STEP2 = Path(__file__).resolve().parents[1]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

T = "results/stress/train"
LINES = [  # (线名, 说明, 运行目录模板或逐种子的目录, 种子)
    ("BR8_8k_abs2", "现在最好的:二值 T = 8,8000 步,注入 2%", "results/noise4/BR8_s{}_abs2_8k", (0, 1, 2)),
    ("BR8_4k_none", "二值 T = 8,4000 步不注入(基准)", "results/quant4/BR8_s{}_int4", (0, 1, 2)),
    ("BR8_nonex2", "二值 T = 8,训练 2 倍,不注入", T + "/BR8_s{}_none_x2_b64", (0, 1, 2)),
    ("BR8_abs2x2", "二值 T = 8,训练 2 倍,注入 2%", T + "/BR8_s{}_abs2_x2_b64", (0, 1, 2)),
    ("BR8_nonex4", "二值 T = 8,训练 4 倍,不注入", T + "/BR8_s{}_none_x4_b64", (0, 1, 2)),
    ("BR8_abs2x4", "二值 T = 8,训练 4 倍,注入 2%", T + "/BR8_s{}_abs2_x4_b64", (0, 1, 2)),
    ("BR8_abs3x4", "二值 T = 8,训练 4 倍,注入 3%", T + "/BR8_s{}_abs3_x4_b64", (0, 1, 2)),
    ("BR8_abs4x4", "二值 T = 8,训练 4 倍,注入 4%", T + "/BR8_s{}_abs4_x4_b64", (0, 1, 2)),
    ("BR8_rram1sx4", "二值 T = 8,训练 4 倍,按 RRAM 1 秒曲线注入", T + "/BR8_s{}_rram1s_x4_b64", (0, 1, 2)),
    ("BR8W_4k_none", "二值 T = 8 加宽到 d = 256,4000 步不注入", T + "/BR8W_s{}_int4", (0, 1, 2)),
    ("BR8W_abs2x4", "二值 T = 8 加宽到 d = 256,训练 4 倍,注入 2%", T + "/BR8W_s{}_abs2_x4_b64", (0, 1, 2)),
    ("BR8W_abs3x4", "二值 T = 8 加宽到 d = 256,训练 4 倍,注入 3%", T + "/BR8W_s{}_abs3_x4_b64", (0, 1, 2)),
    ("BR8W_abs4x4", "二值 T = 8 加宽到 d = 256,训练 4 倍,注入 4%", T + "/BR8W_s{}_abs4_x4_b64", (0, 1, 2)),
    ("BR8W_abs6x4", "二值 T = 8 加宽到 d = 256,训练 4 倍,注入 6%", T + "/BR8W_s{}_abs6_x4_b64", (0, 1, 2)),
    ("BR15_4k_none", "二值 T = 15,4000 步不注入", T + "/BR15_s{}_int4", (0, 1, 2)),
    ("BR15_abs2x4", "二值 T = 15,训练 4 倍,注入 2%", T + "/BR15_s{}_abs2_x4_b64", (0, 1, 2)),
    ("TC4_4k_none", "三值 T = 4,4000 步不注入",
     ("results/quant4/TC4_s0_int4", T + "/TC4_s1_int4", T + "/TC4_s2_int4"), (0, 1, 2)),
    ("TC4_abs2x4", "三值 T = 4,训练 4 倍,注入 2%", T + "/TC4_s{}_abs2_x4_b64", (0, 1, 2)),
    ("TC4W_4k_none", "三值 T = 4 加宽到 d = 256,4000 步不注入", T + "/TC4W_s{}_int4", (0, 1, 2)),
    ("TC4W_abs2x4", "三值 T = 4 加宽到 d = 256,训练 4 倍,注入 2%", T + "/TC4W_s{}_abs2_x4_b64", (0, 1, 2)),
    ("TC4W_abs3x4", "三值 T = 4 加宽到 d = 256,训练 4 倍,注入 3%", T + "/TC4W_s{}_abs3_x4_b64", (0, 1, 2)),
    ("TC4W_abs4x4", "三值 T = 4 加宽到 d = 256,训练 4 倍,注入 4%", T + "/TC4W_s{}_abs4_x4_b64", (0, 1, 2)),
    ("TC4W_abs6x4", "三值 T = 4 加宽到 d = 256,训练 4 倍,注入 6%", T + "/TC4W_s{}_abs6_x4_b64", (0, 1, 2)),
    ("TC4_abs2r5x4", "三值 T = 4,训练 4 倍,注入 2% + 读噪声 5%", T + "/TC4_s{}_abs2r5_x4_b64", (0, 1, 2)),
    ("TC4W_abs2r5x4", "三值 T = 4 加宽到 d = 256,训练 4 倍,注入 2% + 读噪声 5%", T + "/TC4W_s{}_abs2r5_x4_b64", (0, 1, 2)),
    ("TC4W_abs4r5x4", "三值 T = 4 加宽到 d = 256,训练 4 倍,注入 4% + 读噪声 5%", T + "/TC4W_s{}_abs4r5_x4_b64", (0, 1, 2)),
    ("TC4W_abs6r5x4", "三值 T = 4 加宽到 d = 256,训练 4 倍,注入 6% + 读噪声 5%", T + "/TC4W_s{}_abs6r5_x4_b64", (0, 1, 2)),
]
REF = "BR8_8k_abs2"
OUT_JSON, OUT_MD = "results/stress/energy.json", "results/stress/energy.md"


def runs(tmpl, seeds):
    """线的各个种子的运行目录:模板按种子填,或者直接给逐种子的目录。"""
    return [tmpl.format(sd) for sd in seeds] if isinstance(tmpl, str) else list(tmpl)


def with_pairs(by_component, n, half_window):
    """N 对器件时的合计(J/token),由 1 对的分项换算,规则见模块说明。"""
    c = by_component
    total = sum(c.values())
    if not half_window:
        return total + (n - 1) * (c["crossbar_blocks"] + c["crossbar_head"] + c["embed"] + c["gate_wire"] + c["leak_off"])
    return total + (n - 1) * c["gate_wire"] - (1 - 1 / n) * c["integrator"]


def measure(run, sl, tokens, dev):
    import torch
    from experiments import quant4_energy as qe
    from experiments.beam_eval import load_model
    from experiments.energy_events import count_events
    t0 = time.time()
    m, cfg, _ = load_model(run / "model.pt", sl, dev)
    ev = count_events(m, tokens, dev)
    codes = qe.code_matrices(torch.load(run / "int4.pt", map_location="cpu"), cfg.n_blocks)
    e = qe.int4_energy(ev, codes, cfg, sl.vocab_size, "full")
    comp = e["by_component"]
    per = {k: dict(d_in=int(W.shape[1]), d_out=int(W.shape[0]),
                   row_pulses=float(np.sum(ev["embed_rows"] if k == "embed" else ev["rows"][k])),
                   mean_abs_code=float(np.abs(W).mean()), nJ={a: b * 1e9 for a, b in e["by_matrix"][k].items()})
           for k, W in codes.items()}
    check = json.loads((run / "check.json").read_text(encoding="utf-8"))
    return dict(n_tokens=int(ev["n_tokens"]), T=int(ev["levels"]), d=int(cfg.d),
                n_weights=int(check["storage_bits"]["n_weights"]),
                spikes_lif=float(ev["spikes_lif"]), crossbar_row_pulses=float(sum(p["row_pulses"] for p in per.values())),
                check_spikes=check["spikes"]["int4"],
                nJ=e["total"] * 1e9, components_nJ={k: x * 1e9 for k, x in comp.items()},
                pairs2_same_window_nJ=with_pairs(comp, 2, False) * 1e9, pairs2_half_window_nJ=with_pairs(comp, 2, True) * 1e9,
                per_matrix=per, seconds=round(time.time() - t0, 1))


def rng(xs, fmt="{:.0f}"):
    lo, hi = min(xs), max(xs)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)}–{fmt.format(hi)}"


def table(res):
    ref = [res[r]["nJ"] for r in runs(LINES[0][2], LINES[0][3]) if r in res]
    ref_mean = float(np.mean(ref)) if ref else None
    out = ["# 压力测试各条线每 token 的能量(experiments/stress4_energy.py 生成)", "",
           "65 nm 主列,输出头 crossbar + ADC,\"full\" 映射(码 7 → G_on,压力测试的映射),读窗 100 ns;脉冲数按软件理想模型在 4003 句上数。"
           "nJ 是三个种子的范围;\"倍\"是种子平均对现在最好的 8000 步模型(BR8_8k_abs2)种子平均的比。"
           "\"2 对器件\"两列是由 1 对的分项换算的:读窗不变(导通、栅、线、关态漏电 × 2)和读窗减半(每个输出的信号电荷同 1 对),都没有测准确率。"
           "\"导通\"是 crossbar 导通能量占合计的比例,\"输出头\"是输出头 crossbar 导通占合计的比例。"
           "\"LIF 脉冲\"是 8 个 LIF 点的脉冲数(count_events,全 4003 句);README 代价表的\"每 token 脉冲数\"来自 check.json,"
           "另加嵌入表比较器和合并的计数、只数前 256 句,所以大一些,两者不能直接比。"
           "沿用的模型的局限(`../energy/README.md`):导通按单独的 0.2 V 读电源算(从 1 V 取电约 × 5),积分器随信号的电荷没有算;"
           "N1 芯片上编程误差在 0 处截断使关态电导平均偏大,导通约多 1%。", "",
           "| 线 | 种子 | nJ / token | 倍 | 2 对器件,读窗不变 | 2 对器件,读窗减半 | 4 bit 权重 | LIF 脉冲 / token | crossbar 行驱动 / token | 导通 | 输出头 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, desc, tmpl, seeds in LINES:
        rows = [res[r] for r in runs(tmpl, seeds) if r in res]
        if not rows:
            continue
        nj = [r["nJ"] for r in rows]
        cond = [(r["components_nJ"]["crossbar_blocks"] + r["components_nJ"]["crossbar_head"] + r["components_nJ"]["embed"]) / r["nJ"] for r in rows]
        head = [r["components_nJ"]["crossbar_head"] / r["nJ"] for r in rows]
        ratio = f"{np.mean(nj) / ref_mean:.2f}" if ref_mean else "—"
        out.append(f"| {desc}(`{key}`) | {len(rows)} | {rng(nj)} | {ratio} | {rng([r['pairs2_same_window_nJ'] for r in rows])} | "
                   f"{rng([r['pairs2_half_window_nJ'] for r in rows])} | {rows[0]['n_weights'] / 1e4:.1f} 万 | {rng([r['spikes_lif'] for r in rows])} | "
                   f"{rng([r['crossbar_row_pulses'] for r in rows])} | {rng(cond, '{:.2f}')} | {rng(head, '{:.2f}')} |")
    comp_keys = ["crossbar_blocks", "crossbar_head", "embed", "gate_wire", "integrator", "leak_off", "adm_spikes", "adm_leak",
                 "comparators", "gain_cells", "adc", "control"]
    out += ["", "## 分项(nJ / token,种子平均)", "",
            "| 线 | " + " | ".join(comp_keys) + " |", "|---|" + "---|" * len(comp_keys)]
    for key, desc, tmpl, seeds in LINES:
        rows = [res[r] for r in runs(tmpl, seeds) if r in res]
        if rows:
            out.append(f"| `{key}` | " + " | ".join(f"{np.mean([r['components_nJ'][k] for r in rows]):.1f}" for k in comp_keys) + " |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="已算过的也重算")
    args = ap.parse_args(argv)
    res = json.loads(Path(OUT_JSON).read_text(encoding="utf-8")) if Path(OUT_JSON).exists() else {}
    if not args.table_only:
        import torch
        from toy_demo.config import ToyConfig
        from toy_demo.data import all_sequences, load_slice
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sl = load_slice(ToyConfig().slice_dir)
        tokens = all_sequences(sl)
        for key, _, tmpl, seeds in LINES:
            for run in map(Path, runs(tmpl, seeds)):
                if (str(run) in res and not args.force) or not (run / "check.json").exists():
                    continue
                res[str(run)] = measure(run, sl, tokens, dev)
                r = res[str(run)]
                print(f"{run}: {r['nJ']:.1f} nJ (2 对 {r['pairs2_same_window_nJ']:.0f} / {r['pairs2_half_window_nJ']:.0f}),"
                      f" 神经元脉冲 {r['spikes_lif']:.0f}, 行驱动 {r['crossbar_row_pulses']:.0f} ({r['seconds']} s)", flush=True)
                Path(OUT_JSON).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(OUT_MD).write_text(table(res), encoding="utf-8")
    print(Path(OUT_MD).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
