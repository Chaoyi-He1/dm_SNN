#!/bin/bash
# 逐芯片读回再微调的正式跑(设计 docs/superpowers/specs/2026-12-19-readback-4bit-design.md)。
# 用法:bash run_readback4.sh STEPS LR [OUT] [CHIPS]     例:bash run_readback4.sh 500 1e-3
# 四条线 × 三个种子 × 每条线原上限那一档和后面 4 档 × 芯片(默认 100–109),每个 (线, 种子, 档, 芯片) 一个任务,
# 按档的先后排队(先跑每条线的第一档),24 个工人分 8 张卡。某条线已经不过时,把 "<tag 的尾巴> --points prog=<档>" 写进 logs/SKIP 撤掉更高的档。
cd "$(dirname "$0")" || exit 1
STEPS=${1:?每段步数} LR=${2:?学习率} OUT=${3:-results/readback/eval} CHIPS=${4:-100-109}
mkdir -p $OUT/logs
J=$OUT/jobs.txt; : > $J
# 线:tag 尾巴|运行目录模板|基准模板|5 档(原上限起)
LINES=(
  "BR8W_s@_abs2x4|results/stress/train/BR8W_s@_abs2_x4_b64|results/stress/train/BR8W_s@_int4|0.05 0.06 0.07 0.08 0.1"
  "TC4_s@_abs2x4|results/stress/train/TC4_s@_abs2_x4_b64|TC4REF|0.04 0.05 0.06 0.07 0.08"
  "BR8_s@_abs3x4|results/stress/train/BR8_s@_abs3_x4_b64|results/quant4/BR8_s@_int4|0.035 0.04 0.05 0.06 0.07"
  "BR8_s@_8k_abs2|results/noise4/BR8_s@_abs2_8k|results/quant4/BR8_s@_int4|0.02 0.025 0.03 0.035 0.04"
)
CH=($(seq ${CHIPS%-*} ${CHIPS#*-}))            # CHIPS 写成 起-止
for rank in 0 1 2 3 4; do
  for L in "${LINES[@]}"; do
    IFS='|' read -r TAG RUN REF PTS <<< "$L"; read -ra P <<< "$PTS"; p=${P[$rank]}
    for s in 0 1 2; do
      ref=${REF//@/$s}; [ "$ref" = TC4REF ] && { [ $s = 0 ] && ref=results/quant4/TC4_s0_int4 || ref=results/stress/train/TC4_s${s}_int4; }
      for c in "${CH[@]}"; do
        echo ".venv/bin/python experiments/readback4.py --run ${RUN//@/$s} --ref $ref --tag ${TAG//@/$s} --points prog=$p --chips $c --steps $STEPS --lr $LR --out $OUT" >> $J
      done
    done
  done
done
wc -l $J
.venv/bin/python experiments/run_queue.py --jobs $J --logs $OUT/logs --workers 24
