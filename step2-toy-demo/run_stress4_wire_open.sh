#!/bin/bash
# 导线电阻,嵌入表没有输入的行断开(设计 2026-12-21 14:00 PT 补充),只评估,按点续跑:
#   报告用芯片 100–109:6 条主要的线 × 3 个种子,w32o / w64o / w128o 和带校准的 w32co / w64co / w128co,写进 results/stress/wire/ 的同名文件;
#   复核芯片 720–739(20 块):同样的线,w64o、w64co、w128co,只做其余误差在 N1 值的口径,写 results/stress/wire_open_recheck/。
# 要等 run_stress4_wire.sh 跑完再开(两者写同一批文件)。用法:bash run_stress4_wire_open.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/wire_open; mkdir -p $LOGS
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
        job(line.format(s), "w32o,w64o,w128o,w32co,w64co,w128co", "results/stress/wire")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "w64o,w64co,w128co", "results/stress/wire_open_recheck", " --chips 20 --chip-seed 720 --no-alone")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 36 --gpus 8
