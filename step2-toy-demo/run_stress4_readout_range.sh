#!/bin/bash
# 固定参考 ADC 的量程改用全部 4003 句定(设计 2026-12-21 23:55 PT 补充),只评估,按点续跑:
#   二值的两条线 × 3 个种子,adcf、adcu,其余误差在 N1 值;芯片 100–109 写 results/stress/readout_range/,芯片 740–759 写 results/stress/readout_range_recheck/。
# 用法:bash run_stress4_readout_range.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/readout_range; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
for out, extra in (("results/stress/readout_range", ""), ("results/stress/readout_range_recheck", " --chips 20 --chip-seed 740")):
    for line in ("BR8_s{}_8k_abs2", "BR8W_s{}_abs2x4"):
        for s in range(3):
            stem = line.format(s)
            r = json.loads((Path("results/stress/eval") / f"{stem}.json").read_text(encoding="utf-8"))
            print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --axes adcf,adcu --no-alone --range-sentences 0{extra} --out {out}")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 12 --gpus 8
