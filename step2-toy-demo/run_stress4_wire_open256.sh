#!/bin/bash
# 导线电阻,256 见方、嵌入表没有输入的行断开(设计 2026-12-21 20:20 PT 补充),只评估,按点续跑:
#   报告用芯片 100–109:6 条主要的线 × 3 个种子,w256o 和带校准的 w256co,只做其余误差在 N1 值的口径,写进 results/stress/wire/ 的同名文件。
# 用法:bash run_stress4_wire_open256.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/wire_open256; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || sed -n 1,18p results/stress/logs/wire_open/jobs.txt | sed 's/--axes [^ ]*/--axes w256o,w256co --no-alone/' > $J
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 18 --gpus 8
