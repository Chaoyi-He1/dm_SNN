"""位线放大器每个词用多少电(设计 2026-12-29-delay-design.md 改正第 5 条),和现在的能量模型比。

    .venv/bin/python experiments/delay/amp_energy.py --out results/delay/amp_energy.json

每个 64 行的小块每条位线一只放大器(正负各一条),当作只在自己那一级读的时候开着、马上就能用,有输入的读窗读完就关(events.json 的 used_mean)。
  静态的部分 = 静态功率 × 读窗(results/delay/amp.json 的两种放大器,GF180、±1.65 V;60 µW 和 1.13 mW,在 speeds.py 里是 slow 和 mid,文献的 fast 没有功率)。
  always_on = 所有放大器整个词都开着(词时间取 time.json 同一组、RC 跟着读窗缩、跳过空窗),是静态部分的上端。
  class_A = 偏置等于电流上限、只在读的时候开着,每 0.1 mA(1 V 电源)多少。
  信号的部分 = 1.1 × |位线的净电流| × 1.65 V × 读窗(位线的电流和 1/10 的复制都从一边的电源来;平均电流取 events.json 的 mean_mA)。这部分和放大器快慢无关,也省不掉。
嵌入表只开有输入的那一块(读窗 4 倍长,信号的部分没算,不到 0.1%);记忆表读出的放大器没算(约 1%)。能量模型(100 ns 读窗、65 nm、1 V)里给每列的是 5 µA 的偏置和忆阻器自己在 0.2 V 上的导通。
"""
import argparse
import json
import math
import sys
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STEP2))

from experiments.delay.speeds import COPY                            # noqa: E402

VS, ROWS, EMB = 1.65, 64, 4
SHARE = dict(Wv="Wq", W3="W1")                                       # events.json 里和谁共用输入


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    read = lambda f: json.loads((STEP2 / "results/delay" / f).read_text(encoding="utf-8"))
    amp = read("amp.json")["summary"]
    quiet = {"slow": amp["slow"]["quiescent_uW"], "mid": amp["fast"]["quiescent_uW"]}      # speeds.py 的 mid 就是 amp.json 的 fast
    ns = {(r["line"], r["group"], r["t_read_ns"]): r["ns"] for r in read("time.json")["rows"] if r["rc"].startswith("跟着") and not r["all_windows"]}
    lines = {}
    for line, d in read("events.json")["lines"].items():
        rows = []
        for s in d["seeds"]:
            n = win = signal = 0.0
            for name, m in s.items():
                if name.endswith(".mem"):
                    continue
                k = 2 * m["shape"][0] * math.ceil(m["shape"][1] / ROWS)
                n, win = n + k, win + k * m["used_mean"]
                signal += k * m["used_mean"] * m["mean_mA"]          # mA·读窗
            dim = s["head"]["shape"][1]
            rows.append((n, win + 2 * dim * EMB, signal * (1 + COPY) * VS))
        amps, wins, sig = (sum(x) / len(rows) for x in zip(*rows))
        # 每个词:µW × ns = fJ,mW × ns = pJ
        lines[line] = dict(amplifiers=amps, amp_windows=wins, by_window=[
            dict(t_read_ns=t, signal_nJ=sig * t * 1e-3, class_A_nJ_per_0p1mA=0.1 * wins * t * 1e-3,
                 **{f"quiescent_nJ_{k}": q * wins * t * 1e-6 for k, q in quiet.items()}, **{f"always_on_nJ_{k}": q * amps * ns[line, k, t] * 1e-6 for k, q in quiet.items()}) for t in (100, 70, 50, 30, 20, 15, 10, 5, 3)])
        print(line, round(amps), round(wins), [{k: round(v, 1) for k, v in r.items()} for r in lines[line]["by_window"]])
    Path(args.out).write_text(json.dumps(dict(quiescent_uW=quiet, lines=lines), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
