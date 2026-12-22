#!/bin/bash
# 256 见方"嵌入表断开"的两项补查(设计 2026-12-22 03:15 PT 补充),只评估,按点续跑:
#   复核芯片 720–739(20 块):6 条主要的线 × 3 个种子,w256co 到 2 Ω、w256o 只跑 0.1 Ω,写进 results/stress/wire_open_recheck/ 的同名文件;
#   芯片 100–109:每条线的上限和下一档,读噪声按每个输出剩下几成放大,写 results/stress/logs/wire_open256_recheck/noise_<线>.json(之后合进 wire/noise_scaled.json)。
# 用法:bash run_stress4_wire_open256_recheck.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/wire_open256_recheck; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
from experiments.stress4_tables import axis_values, limit, load
MAIN = ["BR8_s{}_8k_abs2", "TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4", "TC4_s{}_abs2r5x4", "TC4W_s{}_abs2r5x4"]
R = load("results/stress/wire")
for line in MAIN:
    for s in range(3):
        stem = line.format(s)
        r = json.loads((Path("results/stress/wire_open_recheck") / f"{stem}.json").read_text(encoding="utf-8"))
        assert (r["chips"], r["chip_seed"]) == (20, 720), stem
        base = f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --chips 20 --chip-seed 720 --no-alone --out results/stress/wire_open_recheck"
        print(f"{base} --axes w256co --upto 2 && {base} --axes w256o --upto 0.1")
for line in MAIN:
    name, pts = line.replace("_s{}", ""), []
    for a in ("w256o", "w256co"):
        v, lim = axis_values(a), limit(R[name], a)[0]
        i = -1 if lim is None else v.index(lim)
        pts += [f"{a}={x}" for x in v[max(i, 0):i + 2]]
    print(f".venv/bin/python experiments/diag/wire_noise.py --lines {name} --points {','.join(pts)} --out results/stress/logs/wire_open256_recheck/noise_{name}.json")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-24} --gpus 8
