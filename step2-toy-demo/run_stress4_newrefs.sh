#!/bin/bash
# 新模型的 4000 步、不注入的 4 bit 起点模型(基准本身)也跑第一部分的全部轴,好把"模型改动"和"训练改动"分开看。
# 报告用芯片 100–109;结果 results/stress/eval/<模型>_s<种子>_4k_none.json。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
OUT=results/stress; T=$OUT/train; rm -f $OUT/logs/NEWREFS_DONE
GPUS=(5 6 7 1 2 4 5 6)
i=0
for m in BR8W_s0 BR8W_s1 BR8W_s2 BR15_s0 BR15_s1 BR15_s2 TC4_s1 TC4_s2; do
  ( CUDA_VISIBLE_DEVICES=${GPUS[$((i % 8))]} .venv/bin/python experiments/stress4.py --name ${m}_4k_none --run $T/${m}_int4 --ref $T/${m}_int4 \
      --out $OUT/eval > $OUT/logs/${m}_4k_none.log 2>&1 || echo "FAILED newref $m" >> $OUT/logs/FAILED ) &
  i=$((i + 1))
done
wait
echo "newrefs finished $(date '+%F %T')" | tee $OUT/logs/NEWREFS_DONE
