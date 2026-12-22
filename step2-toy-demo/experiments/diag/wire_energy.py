"""切成小块要多花多少能量(按比例估,设计 2026-12-21 13:20 PT 补充)。只读 results/stress/energy.json。

    .venv/bin/python experiments/diag/wire_energy.py          写 results/stress/wire/energy.json,打印表

小块最多 S 行 × S 个单元(S/2 个输出)。能量模型里栅、线、导通、关态漏电都按单元或按行驱动算,切块不变;变的是积分器:
  上限  每块的每个输出各一个一直开着的积分器(钳位):积分器能量 × 按行切开的块数 ceil(d_in / S)
  下限  各块的电流加到同一个积分器上(评估里假设的理想相加,不算加法电路):不变
嵌入表每个 token 只驱动少数几行,只开有输入的那一块,按不变算;每一块都一直开着时另列(ratio_embed_on)。ADC 按每个输出一次算(先在模拟侧加好);
若每块各做一次 ADC 再数字相加,输出头的 ADC 也 × 块数,另列。没算:多出来的行驱动器自身和布线、增益校准电路、线电阻让电流变小省下的导通。
"""
import json
import math
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[2])
LINES = {"BR8 8000 步注入 2%": "BR8_s{}_abs2_8k", "TC4 训 4 倍": "TC4_s{}_abs2_x4_b64", "TC4W 训 4 倍": "TC4W_s{}_abs2_x4_b64",
         "BR8W 训 4 倍": "BR8W_s{}_abs2_x4_b64", "TC4 训 4 倍读噪声 5%": "TC4_s{}_abs2r5_x4_b64", "TC4W 训 4 倍读噪声 5%": "TC4W_s{}_abs2r5_x4_b64"}
res = json.loads(Path("results/stress/energy.json").read_text(encoding="utf-8"))
out = {}
for name, tmpl in LINES.items():
    for S in (32, 64, 128, 256):
        rows = []
        for s in range(3):
            r = next(v for k, v in res.items() if Path(k).name == tmpl.format(s))
            comp, extra, emb = r["components_nJ"], 0.0, 0.0
            if abs(sum(p["nJ"]["integrator"] for p in r["per_matrix"].values()) - comp["integrator"]) > 1e-6 * comp["integrator"]:
                raise RuntimeError(name)
            for k, p in r["per_matrix"].items():
                more = p["nJ"]["integrator"] * (math.ceil(p["d_in"] / S) - 1)
                extra, emb = (extra, emb + more) if k == "embed" else (extra + more, emb)
            adc = comp["adc"] * (math.ceil(r["per_matrix"]["head"]["d_in"] / S) - 1)
            rows.append((r["nJ"], comp["integrator"], extra, adc, emb))
        m = [sum(x) / 3 for x in zip(*rows)]
        out[f"{name} S={S}"] = dict(nJ=m[0], integrator_nJ=m[1], extra_integrator_nJ=m[2], extra_adc_nJ=m[3],
                                    ratio_upper=1 + m[2] / m[0], ratio_upper_digital_sum=1 + (m[2] + m[3]) / m[0],
                                    ratio_embed_on=1 + (m[2] + m[4]) / m[0])
        print(f"{name:22s} S={S:3d}  {m[0]:6.0f} nJ  积分器 {m[1]:5.1f}  多 {m[2]:6.1f}(× {1 + m[2] / m[0]:.2f})  每块各做 ADC 再多 {m[3]:6.1f}(× {1 + (m[2] + m[3]) / m[0]:.2f})  嵌入表每块都开着(× {1 + (m[2] + m[4]) / m[0]:.3f})")
p = Path("results/stress/wire/energy.json")
p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
