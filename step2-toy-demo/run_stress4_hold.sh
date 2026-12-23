#!/bin/bash
# 补测状态保持(hold):run_stress4_inject2.sh 里漂移和温度那一组本来要测它(设计 2026-12-22 14:10 PT 补充),误写成了 state(gain cell 的写入和读出误差,早就测过),所以这几条线都没有测到。
# 只在芯片 100–109 上,网格和结论 18 一样;按点续跑,写进 results/stress/aging3/ 的同名文件(同一个文件不能有别的任务在写)。
# 用法:bash run_stress4_hold.sh <批名> <线名,如 TC4W_abs4x4> ...
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/$1; shift; mkdir -p $LOGS; J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - "$@" > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json, sys
for line in sys.argv[1:]:
    m, t = line.split("_", 1)
    for s in range(3):
        stem = f"{m}_s{s}_{t}"
        r = json.load(open(f"results/stress/aging3/{stem}.json", encoding="utf-8"))
        assert (r["chips"], r["chip_seed"]) == (10, 100), stem
        print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --axes hold --out results/stress/aging3")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
exec .venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-9} --gpus 8
