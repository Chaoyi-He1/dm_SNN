#!/bin/bash
# 电导随时间漂移(器件间不同)和温度变化(设计 2026-12-21 21:10 和 23:30 PT 补充),只评估,按点续跑:
#   报告用芯片 100–109:6 条主要的线 × 3 个种子,22 条轴(其中 9 条两种口径),写 results/stress/aging/;
#   复核芯片 760–779(20 块,从没用过):pcmtg、pcmf、pcmi、hermr、hermf、cmo、rtmp,只做其余误差在 N1 值的口径,写 results/stress/aging_recheck/。
# 用法:bash run_stress4_aging.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/aging; mkdir -p $LOGS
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
        job(line.format(s), "pcmt,pcmtg,pcmtc,pcmtm,pcmi,pcmf,pcms,hermr,hermg,hermc,hermm,hermf,cmo,cmoz,cmop,rtmp,rtmpg,rtmpb,rtmpx,ptmp,ptmpg,hold", "results/stress/aging")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "pcmtg,pcmf,pcmi,hermr,hermf,cmo,rtmp", "results/stress/aging_recheck", " --chips 20 --chip-seed 760 --no-alone")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 36 --gpus 8
