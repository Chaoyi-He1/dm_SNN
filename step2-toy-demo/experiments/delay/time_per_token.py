"""处理一个词要多久:按级把读窗、停顿、比较、泄漏窗、选赢家的时间加起来(设计 2026-12-29-delay-design.md 的 C)。

    .venv/bin/python experiments/delay/time_per_token.py --out results/delay/time.json

生成下一个词时各级只能一个接一个(记忆表先漏、再检索、再写、再读;每一级要等上一级的脉冲数),所以时间是各级之和:
  嵌入表 1 次读;每个块:q/k/v(和两个门一起读)→ 漏 → 检索 → 写 → 读出 → Wo → W1 和 W3(一起读)→ W2;最后输出头,再选出最大的那一个。
  读窗数:每一级 T 个,W2 是 T² 个(输入是两个脉冲数的乘积),嵌入表用 4 倍长的窗。"用到的"= 真实句子上脉冲最多的那一行有几个(events.json),后面空的读窗跳过。
  每次读完停 t_s 再比较;有神经元的级要 T 次"比一次 + 减一次"(每块 5 级),嵌入表的比较器并排、一次比完。
  记忆表的泄漏窗 = RC·(−ln α),各头同时漏,取最长的头;α 最小 0.5,留满是 0.693 RC。神经元自己的泄漏窗可以藏在别的级工作时做,不占时间。
  选赢家:3226 路两两比要 12 层,每层等电压稳定到 1%(speeds.py 的 tree_ns,放大器只带很轻的负载)再比一次。3226 路没有实测过。
另列、不加进总数的:hold_us 记忆表至少要保持多久(漏电的时间常数 = −词时间 / ln(1 − 每个词能丢的比例),HOLD 是压力测试里 hold 轴的上限);alpha99_ns α = 0.99 的泄漏窗多长;
  reopen_ns 如果每次读 crossbar 之前都要重新打开选通管(嵌入表、每块 4 次、输出头),每次等 20 ns(array_tran.py 里等的时间,没有找过更短的)一共多等多久;一直开着就不用等。
没算:门值的产生、跨小块的走线、数字控制、放大器从关到开要等的时间。提示词可以两个块流水处理,这里不算。
"""
import argparse
import json
import math
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.delay.speeds import GROUPS                  # noqa: E402

BLOCKS, NEURON_STAGES, LAYERS = 2, 5, 12      # 12 层:2^12 ≥ 3226
EMB = 4
# 每个词最多丢多少:压力测试的 hold 轴(results/stress/aging、aging3,芯片 100–109;最早过关的二值在新芯片上只到 1%,取低的,其余没有在新芯片上测过这条轴)
HOLD = {"TC4W_abs4r5x4": 0.05, "TC4W_abs6r5x4": 0.1, "TC4W_abs2x4": 0.05, "TC4W_abs2r5x4": 0.05, "TC4_abs2x4": 0.05, "TC4_abs2r5x4": 0.05, "BR8W_abs2x4": 0.05, "BR8_8k_abs2": 0.01}


def windows(T, seeds=None):
    """{级: 读窗数}(两个块相加)。seeds:events.json 里三个种子真实用到的平均数;None = 全部开满。"""
    if seeds is None:
        return {"嵌入表": EMB, "q/k/v": BLOCKS * T, "检索": BLOCKS * T, "写入": BLOCKS * T, "读出": BLOCKS * T, "Wo": BLOCKS * T, "W1/W3": BLOCKS * T, "W2": BLOCKS * T * T, "输出头": T}
    mean = lambda f: sum(f(s) for s in seeds) / len(seeds)
    add = lambda f: mean(lambda s: sum(f(s, i) for i in range(BLOCKS)))
    most = lambda *names: add(lambda s, i: max(s[f"blocks.{i}.{n}"]["used_mean"] for n in names))
    mem = lambda k: add(lambda s, i: s[f"blocks.{i}.mem"][k])
    return {"嵌入表": EMB, "q/k/v": most("Wq", "Wk", "Wv"), "检索": mem("k_used_mean"), "写入": mem("k_used_mean"), "读出": mem("q_used_mean"), "Wo": most("Wo"),
            "W1/W3": most("W1", "W3"), "W2": most("W2"), "输出头": mean(lambda s: s["head"]["used_mean"])}


def total(T, tw, g, rc, seeds=None):
    """一个词的时间(ns),分项。tw 读窗(ns);g 外围电路的一组速度;rc 记忆表泄漏的 RC(ns)。"""
    win = windows(T, seeds)
    leak = BLOCKS * math.log(2) if seeds is None else sum(sum(s[f"blocks.{i}.mem"]["leak_mean"] for i in range(BLOCKS)) for s in seeds) / len(seeds)
    part = {"读窗": sum(win.values()) * tw, "读完停一下": (2 + 7 * BLOCKS) * g["stop_ns"], "比较和减阈值": (NEURON_STAGES * BLOCKS * T + 1) * g["slot_time_ns"],
            "记忆表的泄漏窗": leak * rc, "选赢家": LAYERS * (g["tree_ns"] + g["slot_time_ns"])}
    return dict(ns=sum(part.values()), alpha99_ns=-math.log(0.99) * rc, reopen_ns=20.0 * (2 + 4 * BLOCKS), parts=part, windows=win, n_windows=sum(win.values()), w2_share=win["W2"] / sum(win.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", default="1000,700,500,300,200,150,100,70,50,30,20,15,10,7,5,3,2,1", help="读窗(ns)")
    args = ap.parse_args()
    ev = json.loads((STEP2 / "results/delay/events.json").read_text(encoding="utf-8"))["lines"]
    rows = []
    for line, d in ev.items():
        for tw in map(float, args.windows.split(",")):
            for name, g in GROUPS.items():
                for rc_name, rc in (("跟着读窗缩", 1.4427 * tw), ("固定 1.44 µs", 1442.7)):
                    for full in (True, False):
                        r = total(d["T"], tw, g, rc, None if full else d["seeds"])
                        rows.append(dict(line=line, T=d["T"], t_read_ns=tw, group=name, rc=rc_name, all_windows=full, hold_us=-r["ns"] / 1000 / math.log(1 - HOLD[line]), **r))
    Path(args.out).write_text(json.dumps(dict(groups=GROUPS, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        if r["line"] in ("TC4W_abs4r5x4", "BR8_8k_abs2") and r["rc"] == "跟着读窗缩" and r["group"] == "mid":
            print(r["line"], f"{r['t_read_ns']:g} ns", "开满" if r["all_windows"] else "跳过空窗", f"{r['ns'] / 1000:.2f} µs", {k: f"{v / r['ns']:.0%}" for k, v in r["parts"].items()}, round(r["n_windows"], 1), f"W2 {r['w2_share']:.0%}")


if __name__ == "__main__":
    main()
