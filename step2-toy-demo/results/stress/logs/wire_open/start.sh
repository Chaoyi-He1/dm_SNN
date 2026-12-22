#!/bin/bash
# 把 jobs.txt 拆成两份:和还没跑完的 run_stress4_wire.sh 不写同一个文件的先跑,其余等它结束
cd /data/chaoyihe/dm_snn/repo/step2-toy-demo || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
L=results/stress/logs/wire_open; mkdir -p $L/now $L/after
.venv/bin/python experiments/run_queue.py --jobs $L/jobs_now.txt --logs $L/now --workers 30 --gpus 8 > $L/queue_now.log 2>&1 &
while tmux -L claude-snn-wire has-session -t wire 2>/dev/null; do sleep 10; done
.venv/bin/python experiments/run_queue.py --jobs $L/jobs_after.txt --logs $L/after --workers 6 --gpus 8 > $L/queue_after.log 2>&1
wait
