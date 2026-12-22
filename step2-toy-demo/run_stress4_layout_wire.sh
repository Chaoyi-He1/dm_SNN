#!/bin/bash
# 导线电阻用版图量出来的:行线、位线不同,再加驱动器和位线钳位的电阻(设计 2026-12-22 14:40 PT 补充),只评估,按点续跑:
#   报告用芯片 100–109:6 条主要的线 × 3 个种子,写 results/stress/wire_layout/;
#   新芯片 820–839(20 块):l64o、l64co、l128co、end64co,只做其余误差在 N1 值的口径,写 results/stress/wire_layout_recheck/。
# 用法:bash run_stress4_layout_wire.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/wire_layout; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
MAIN = ["TC4W_s{}_abs2r5x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4", "BR8_s{}_8k_abs2", "TC4_s{}_abs2x4", "TC4_s{}_abs2r5x4"]
def job(stem, axes, out, extra=""):
    r = json.loads((Path("results/stress/eval") / f"{stem}.json").read_text(encoding="utf-8"))
    assert (r["chips"], r["chip_seed"], r.get("variant")) == (10, 100, None), stem
    print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --axes {axes}{extra} --out {out}")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "l64o,l64co,l128co,l32o,l256co,end64co,end64o,drv64co,clp64co,drv64o,clp64o", "results/stress/wire_layout")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "l64o,l64co,l128co,end64co", "results/stress/wire_layout_recheck", " --chips 20 --chip-seed 820 --no-alone")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 16 --gpus 8
