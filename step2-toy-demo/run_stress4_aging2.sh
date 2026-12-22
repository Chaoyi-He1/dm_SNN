#!/bin/bash
# 漂移和温度的补跑(设计 2026-12-22 05:30 PT 补充),只评估,按点续跑:
#   芯片 100–109:6 条主要的线 × 3 个种子,8 条新轴,写 results/stress/aging2/;
#   新芯片 760–779(20 块,和 aging_recheck 同一批):pcmfs、pcmfi,现在最好的模型再加 hold,写 results/stress/aging2_recheck/。
# 用法:bash run_stress4_aging2.sh(DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/aging2; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
MAIN = ["BR8_s{}_8k_abs2", "TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4", "TC4_s{}_abs2r5x4", "TC4W_s{}_abs2r5x4"]
def job(stem, axes, out, extra=""):
    r = json.loads((Path("results/stress/eval") / f"{stem}.json").read_text(encoding="utf-8"))
    assert (r["chips"], r["chip_seed"], r.get("variant")) == (10, 100, None), stem
    print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --axes {axes}{extra} --out {out}")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "hermn,pcmn,pcmfs,pcmfi,rtmpgb,rtmpgx,rtmpr,ptmpr", "results/stress/aging2")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "pcmfs,pcmfi" + (",hold" if line.startswith("BR8_") else ""), "results/stress/aging2_recheck", " --chips 20 --chip-seed 760 --no-alone")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-18} --gpus 8
