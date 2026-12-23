"""RRAM 升温后重测增益,按"绝对值的平均"定时二值加宽为什么反而变差:只看电导时每个码平均变多少;把码为 0 的权重从平均里去掉再评估一次。

    .venv/bin/python experiments/diag/gain_rules.py [--chips 4] [--out results/stress/aging/gain_rules.json]

二值加宽(4 倍训练,注入 2%),RRAM 升温 80 K(第一组系数),其余误差在 N1 值,芯片从 100 起。三种增益:mean = 有效权重绝对值的平均(要和 aging/ 里存的结果逐位相同),
nonzero = 平均里去掉码为 0 的权重,fit = 对名义码的回归斜率。codes、gain 是第一块芯片上嵌入表以外的全部权重合在一起算的,只看电导:
share = 这个码的权重占多少,growth_pt = 它给平均绝对值的增长贡献几个百分点,ratio = 有效码的平均 / 名义码。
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

import toy_demo.circuit_int4 as ci                                  # noqa: E402  先导入 toy_demo,snn_spec 才来自同一代码树
from experiments.stress4 import AXES, eval_sets, evaluate_chip, get_device, load_env, load_model, summarise, with_ref  # noqa: E402
import snn_spec.circuit as sc                                       # noqa: E402

KELVIN, PLAIN = 80.0, sc.CrossbarModel


class NonzeroGain(sc.CrossbarModel):
    """平均里不算码为 0 的权重;SEEN 记下嵌入表以外各矩阵的(名义码, 刚编程好的有效码, 升温后的有效码)。"""
    SEEN = None

    def __init__(self, W, **kw):
        if kw.get("age_comp") != "mean":
            super().__init__(W, **kw)
            return
        kw = dict(kw, age_comp=None)
        super().__init__(W, **dict(kw, age=None))
        fresh, n = self.W_eff, W.detach().float() / kw["step"]
        super().__init__(W, **kw)                                   # 同一个种子:编程误差和读噪声的随机数不变
        nz = n != 0
        if NonzeroGain.SEEN is not None and not kw.get("by_input"):
            NonzeroGain.SEEN.append([a.flatten() for a in (n, fresh / kw["step"], self.W_eff / kw["step"])])
        if nz.any():                                                # 全是 0 的矩阵(个别偏置)不补
            self.W_eff = self.W_eff * (fresh.abs()[nz].sum() / self.W_eff.abs()[nz].sum().clamp(min=1e-12))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chips", type=int, default=4)
    ap.add_argument("--out", default="results/stress/aging/gain_rules.json")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    dev, out = get_device(), {}
    _, sl, demo, tokens = load_env()
    mean = AXES["rtmpg"][1](KELVIN)
    for s in range(3):
        old = json.loads(Path(f"results/stress/aging/BR8W_s{s}_abs2x4.json").read_text(encoding="utf-8"))
        m, cfg, _ = load_model(Path(old["run"]) / "model.pt", sl, dev)
        packed, sets, row = torch.load(Path(old["run"]) / "int4.pt", map_location="cpu"), eval_sets(sl, cfg), {}
        for name, e, model in (("mean", mean, PLAIN), ("nonzero", mean, NonzeroGain), ("fit", replace(mean, age_comp="fit"), PLAIN)):
            sc.CrossbarModel = ci.CrossbarModel = model             # 块里的矩阵由 snn_spec 建,嵌入表、输出头、门由 circuit_int4 建
            chips = []
            for c in range(args.chips):
                NonzeroGain.SEEN = [] if name == "nonzero" and c == 0 else None
                chips.append(evaluate_chip(ci.Int4CircuitLM(m, packed, e, old["chip_seed"] + c), sl, cfg, demo, sets, tokens))
                if NonzeroGain.SEEN:
                    n, a, b = (torch.cat(x).double() for x in zip(*NonzeroGain.SEEN))
                    k = n.abs().round().long()
                    total = a.abs().sum()
                    row["codes"] = {int(i): dict(share=(k == i).double().mean().item(), growth_pt=100 * ((b.abs() - a.abs())[k == i].sum() / total).item(),
                                                 ratio=((b * n.sign())[k == i].mean() / i).item() if i else None) for i in range(8)}
                    row["gain"] = dict(mean=(total / b.abs().sum()).item(), nonzero=(a.abs()[k > 0].sum() / b.abs()[k > 0].sum()).item(), fit=((n * n).sum() / (b * n).sum()).item())
            if name == "mean":
                have = old["rows"][f"rtmpg={KELVIN}"]["chips"][:args.chips]
                assert [(c["token_acc"], c["recall"]) for c in have] == [(c["token_acc"], c["recall"]) for c in chips], s
            r = with_ref(summarise(chips, old["ideal"]), old["ref_ideal"])
            row[name] = {k: r[k] for k in ("ref_acc_drop_pt", "ref_recall_drop_pt", "ref_meets")}
            print(f"BR8W_s{s}", name, row[name], flush=True)
        out[f"BR8W_s{s}_abs2x4"] = row
        print(json.dumps({k: row[k] for k in ("codes", "gain")}), flush=True)
        Path(args.out).write_text(json.dumps(dict(kelvin=KELVIN, chips=args.chips, rows=out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
