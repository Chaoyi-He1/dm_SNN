#!/bin/bash
# 输出头读出剩下的两项(设计 2026-12-22 01:45 PT 补充),只评估,按点续跑:
#   固定参考的 ADC 量程两端各留 20%(单独、和大读噪声一起),比较器树传电压的误差;6 条主要的线 × 3 个种子。
#   芯片 100–109 写 results/stress/readout2/;新芯片 780–799 加对照 read、adcf、adcu、tree,写 results/stress/readout2_recheck/。
# 用法:bash run_stress4_readout2.sh(DRY=1 只生成任务表;GPU_LIST=4,5,6,7 只用这几块;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/readout2; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
MAIN = ["BR8_s{}_8k_abs2", "TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4", "TC4_s{}_abs2r5x4", "TC4W_s{}_abs2r5x4"]
AXES = "adcm,read_m7,read_m6,read_m5,treep,treeq"
for out, extra in (("results/stress/readout2", ""), ("results/stress/readout2_recheck", ",read,adcf,adcu,tree --chips 20 --chip-seed 780 --no-alone")):
    for line in MAIN:
        for s in range(3):
            stem = line.format(s)
            r = json.loads((Path("results/stress/eval") / f"{stem}.json").read_text(encoding="utf-8"))
            assert (r["chips"], r["chip_seed"], r.get("variant")) == (10, 100, None), stem
            print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --axes {AXES}{extra} --out {out}")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-18} --gpus 8 ${GPU_LIST:+--gpu-list $GPU_LIST}
