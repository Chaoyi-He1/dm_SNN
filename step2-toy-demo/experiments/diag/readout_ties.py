"""固定参考的 ADC:量程截掉了多少赢家,低位数时有多少位置靠并列取下标小的 token(理想电路,只算 token 准确率)。

在 step2-toy-demo 目录执行:
    .venv/bin/python experiments/diag/readout_ties.py [--out results/stress/readout/ties.json]

6 条主要的线 × 3 个种子,全部 4003 句里有目标的位置。量程取结果文件里的 adc_range(前 512 句定的),量化直接用评估的 Int4CircuitLM._adc。
--margin 0.2 --rows results/stress/readout2 --out results/stress/readout2/ties.json:量程两端再各留 20%(adcm 轴),只做固定参考的一种。
每个位数给:最大的码有并列的位置占多少、取下标小的和随机取一个时的准确率掉幅(以基准计);取下标小的要和 --rows 里只开这一项的那一行一致。
"""
import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch

STEP2 = Path(__file__).resolve().parents[2]
os.chdir(STEP2)
sys.path.insert(0, str(STEP2))

from experiments.beam_eval import load_model                                   # noqa: E402
from experiments.convert_lab import get_device, load_env                       # noqa: E402
from experiments.diag.adc_margin import head_logits, rand_tie_acc              # noqa: E402
from toy_demo.circuit_int4 import IDEAL, Int4CircuitLM                         # noqa: E402

LINES = ["BR8_s{}_8k_abs2", "BR8W_s{}_abs2x4", "TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "TC4_s{}_abs2r5x4", "TC4W_s{}_abs2r5x4"]
BITS = {"fixed": (8, 7, 6, 5, 4), "topu": (6, 5, 4, 3, 2)}
AXIS = {"fixed": "adcf", "topu": "adcu"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/stress/readout/ties.json")
    ap.add_argument("--rows", default="results/stress/readout", help="对照用的结果目录(也从这里取 adc_range)")
    ap.add_argument("--margin", type=float, default=0.0, help="固定参考的量程两端各再留多少(同 Errors.adc_margin)")
    args = ap.parse_args(argv)
    axes = {"fixed": "adcm"} if args.margin else AXIS
    dev = get_device()
    _, sl, _, tokens = load_env()
    res = {}
    for line in LINES:
        for s in range(3):
            stem = line.format(s)
            r = json.loads((Path(args.rows) / f"{stem}.json").read_text(encoding="utf-8"))
            m, _, _ = load_model(Path(r["run"]) / "model.pt", sl, dev)
            packed = torch.load(Path(r["run"]) / "int4.pt", map_location="cpu")
            y, t = head_logits(Int4CircuitLM(m, packed, IDEAL, 0), tokens)
            y, t = y.to(dev), t.to(dev)
            top, ref, rg = y.amax(-1), r["ref_ideal"]["token_acc"], (r["adc_range"]["lo"], r["adc_range"]["hi"])
            ok = y.argmax(-1) == t
            if args.margin:
                w = rg[1] - rg[0]
                edge = (rg[0] - args.margin * w if rg[0] < 0 else rg[0], rg[1] + args.margin * w)
            else:
                edge = rg
            # 赢家在下端以下:所有输出都落在最低的码上;四舍五入后也落在最低的码上的不算
            o = dict(n=len(t), lo=edge[0], hi=edge[1], below_lo=(top < edge[0]).double().mean().item(), below_lo_correct=((top < edge[0]) & ok).double().mean().item(),
                     above_hi=(top > edge[1]).double().mean().item())
            for fs, axis in axes.items():
                for b in BITS[fs]:
                    e = replace(IDEAL, adc_bits=b, adc_fs=fs, adc_margin=args.margin)
                    ckt = Int4CircuitLM(m, packed, e, 0, adc_range=rg)
                    lowest, rand, tie = 0.0, 0.0, 0.0
                    for i in range(0, len(t), 8192):
                        yq, ti = ckt._adc(y[i:i + 8192]), t[i:i + 8192]
                        lowest += (yq.argmax(-1) == ti).sum().item()
                        rand += rand_tie_acc(yq, ti) * len(ti)
                        tie += ((yq == yq.amax(-1, keepdim=True)).sum(-1) > 1).sum().item()
                    n = len(t)
                    d = dict(tie=tie / n, drop_lowest=100 * (ref - lowest / n), drop_random=100 * (ref - rand / n))
                    row = r["rows"].get(f"{axis}_alone={b}")
                    if row:
                        d["check_eval_diff"] = 100 * (lowest / n - row["chips"][0]["token_acc"])
                        assert abs(d["check_eval_diff"]) < 0.01, (stem, fs, b, d)
                    o[f"{axis}={b}"] = d
            res[stem] = o
            print(stem, f"下端以下 {100 * o['below_lo']:.3f}%(其中原来对的 {100 * o['below_lo_correct']:.3f}%),上端以上 {100 * o['above_hi']:.3f}%", flush=True)
            print("    ", "; ".join(f"{k}: 并列 {100 * v['tie']:.1f}% 掉 {v['drop_lowest']:.2f} / 随机 {v['drop_random']:.2f}" for k, v in o.items() if isinstance(v, dict)), flush=True)
            del m, y, t
            torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
