#!/bin/bash
# 压力测试第二部分:不重训的硬件改法,在已有的最好模型(8000 步、注入 2%,三个种子)上评估,报告用芯片 100–109。
# 等第一部分的压力测试结束再开始(用 results/stress/logs/DONE 判断),免得和它抢卡。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
until [ -f results/stress/logs/DONE ]; do sleep 60; done
Q=results/quant4 N=results/noise4 EV=results/stress/eval
mkdir -p results/stress/logs/hw
PROG="all,prog,stuck,pcm,rram1s,rram1d"
EMB="all,prog,read,offset,pcm,rram1s,rram1d"
i=0
for s in 0 1 2; do
  for v in "pairs2 $PROG" "pairs3 all,prog" "pairs4 $PROG" "emb_exact $EMB" "pairs2+emb_exact all,prog,pcm,rram1s,rram1d" "stuck_comp stuck"; do
    set -- $v
    ( CUDA_VISIBLE_DEVICES=$((i % 8)) .venv/bin/python experiments/stress4.py --name BR8_s${s}_8k_abs2 --run $N/BR8_s${s}_abs2_8k \
        --ref $Q/BR8_s${s}_int4 --variant $1 --axes $2 --out $EV > results/stress/logs/hw/BR8_s${s}_8k_abs2.$1.log 2>&1 \
      || echo "FAILED hw $s $1" >> results/stress/logs/FAILED ) &
    i=$((i + 1))
  done
done
wait
echo "hw finished $(date '+%F %T')" | tee results/stress/logs/HW_DONE
