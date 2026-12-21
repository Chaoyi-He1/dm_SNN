#!/bin/bash
# 导线电阻(IR drop,设计 2026-12-21 13:20 PT 补充),只评估,按点续跑:
#   报告用芯片 100–109:6 条主要的线 × 3 个种子,切成 32 / 64 / 128 / 256 见方的小块,带和不带增益校准,写 results/stress/wire/;
#   复核芯片 700–719(20 块,从没用过):同样的线,w64、w64c、w128c,写 results/stress/wire_recheck/。
# 运行和基准从 results/stress/eval 里同名文件读。用法:bash run_stress4_wire.sh(DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/wire; mkdir -p $LOGS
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
        job(line.format(s), "w32,w64,w128,w256,w32c,w64c,w128c,w256c", "results/stress/wire")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "w64,w64c,w128c", "results/stress/wire_recheck", " --chips 20 --chip-seed 700")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 36 --gpus 8
