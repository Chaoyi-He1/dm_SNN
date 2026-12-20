#!/bin/bash
# 4 bit 模型在器件误差下的全部评估(8 张卡,几分钟)。设计 docs/superpowers/specs/2026-12-15-circuit-4bit-design.md
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
Q=results/quant4; OUT=results/circuit4; CHIPS=${CHIPS:-10}; mkdir -p $OUT/logs
J=()
for r in BR8_s0 BR8_s1 BR8_s2 TC4_s0 T4_s0 T4_s1 T4_s2 BR4_s0 BR4_s1 BR4_s2 T2_s0 T2_s1 T2_s2; do J+=("${r}_int4 configs N1_low"); done
for r in BR8_s0_float BR8_s1_float BR8_s2_float TC4_s0_float T4_s0_float BR8_s0_pair16; do J+=("$r configs N1_low"); done
for r in BR8_s0 BR8_s1 BR8_s2 TC4_s0 T4_s0; do J+=("${r}_float configs N1_low --clip"); done
for s in 0 1 2; do J+=("BR8_s${s}_int4 knobs N1_low"); for b in N1_low N1_full; do J+=("BR8_s${s}_int4 only $b" "BR8_s${s}_int4 without $b"); done; done
lane() { local g=$1 i; for ((i = g; i < ${#J[@]}; i += 16)); do set -- ${J[$i]}
  CUDA_VISIBLE_DEVICES=$((g % 8)) .venv/bin/python experiments/circuit_int4.py --run $Q/$1 --mode $2 --base $3 --chips $CHIPS --out $OUT $4 > $OUT/logs/$1.$2.$3$4.log 2>&1 || echo "FAILED $1 $2 $3"; done; }
for g in $(seq 0 15); do lane $g & done; wait
echo "circuit4 finished $(date '+%F %T')"
