#!/bin/bash
# 硬件误差压力测试(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md):现有 4 bit 模型在 13 条误差轴上逐级加大,
# 报告用芯片(种子 100–109)。每个模型一个进程,8 张卡轮流分。结果 results/stress/eval/<名字>.json,日志 results/stress/logs/。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
OUT=results/stress; mkdir -p $OUT/logs $OUT/eval; rm -f $OUT/logs/DONE
Q=results/quant4 N=results/noise4
# 名字 运行目录 基准
JOBS=(
  "BR8_s0_4k_none $Q/BR8_s0_int4 $Q/BR8_s0_int4" "BR8_s1_4k_none $Q/BR8_s1_int4 $Q/BR8_s1_int4" "BR8_s2_4k_none $Q/BR8_s2_int4 $Q/BR8_s2_int4"
  "BR8_s0_8k_none $N/pilot/none_8k $Q/BR8_s0_int4" "BR8_s1_8k_none $N/BR8_s1_none_8k $Q/BR8_s1_int4" "BR8_s2_8k_none $N/BR8_s2_none_8k $Q/BR8_s2_int4"
  "BR8_s0_8k_abs2 $N/BR8_s0_abs2_8k $Q/BR8_s0_int4" "BR8_s1_8k_abs2 $N/BR8_s1_abs2_8k $Q/BR8_s1_int4" "BR8_s2_8k_abs2 $N/BR8_s2_abs2_8k $Q/BR8_s2_int4"
  "BR8_s0_8k_abs3 $N/BR8_s0_abs3_8k $Q/BR8_s0_int4" "BR8_s1_8k_abs3 $N/BR8_s1_abs3_8k $Q/BR8_s1_int4" "BR8_s2_8k_abs3 $N/BR8_s2_abs3_8k $Q/BR8_s2_int4"
  "BR8_s0_8k_rram1s $N/BR8_s0_rram1s_8k $Q/BR8_s0_int4" "BR8_s1_8k_rram1s $N/BR8_s1_rram1s_8k $Q/BR8_s1_int4" "BR8_s2_8k_rram1s $N/BR8_s2_rram1s_8k $Q/BR8_s2_int4"
  "TC4_s0_4k_none $Q/TC4_s0_int4 $Q/TC4_s0_int4" "TC4_s0_4k_abs2 $N/TC4_s0_abs2 $Q/TC4_s0_int4"
  "T4_s0_4k_none $Q/T4_s0_int4 $Q/T4_s0_int4" "T4_s1_4k_none $Q/T4_s1_int4 $Q/T4_s1_int4" "T4_s2_4k_none $Q/T4_s2_int4 $Q/T4_s2_int4"
  "T4_s0_4k_abs2 $N/T4_s0_abs2 $Q/T4_s0_int4" "T4_s1_4k_abs2 $N/T4_s1_abs2 $Q/T4_s1_int4" "T4_s2_4k_abs2 $N/T4_s2_abs2 $Q/T4_s2_int4"
  "BR4_s0_4k_none $Q/BR4_s0_int4 $Q/BR4_s0_int4" "BR4_s1_4k_none $Q/BR4_s1_int4 $Q/BR4_s1_int4" "BR4_s2_4k_none $Q/BR4_s2_int4 $Q/BR4_s2_int4"
)
i=0
for j in "${JOBS[@]}"; do
  set -- $j
  ( CUDA_VISIBLE_DEVICES=$((i % 8)) .venv/bin/python experiments/stress4.py --name "$1" --run "$2" --ref "$3" --out $OUT/eval \
      > $OUT/logs/$1.log 2>&1 || echo "FAILED $1" >> $OUT/logs/FAILED ) &
  i=$((i + 1))
done
wait
echo "stress4 finished $(date '+%F %T')" | tee $OUT/logs/DONE
