#!/bin/bash
# 带器件误差的 4 bit 微调,正式运行:4000 步(原设计)与 8000 步(补充)。每条训练完就在报告用芯片(种子 100 起)上评估全部配置;
# 种子 0 的 8000 步另用选择专用芯片(种子 200 起)评估,用来选强度。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
Q=results/improve; OUT=results/noise4; mkdir -p $OUT/logs; rm -f $OUT/logs/DONE
B0=$Q/binres_src_T8_c B1=$Q/binres_src_T8_s1_c B2=$Q/binres_src_T8_s2_c
A2="--noise abs --noise-sigma 0.02" A3="--noise abs --noise-sigma 0.03" R1="--noise rram_1s --noise-sigma 1" PC="--noise pcm --noise-sigma 1"
ev() { .venv/bin/python experiments/circuit_int4.py --run "$1" --chips 10 "${@:2}"; }
run() { local gpu=$1 name=$2 init=$3 steps=$4; shift 4
  ( export CUDA_VISIBLE_DEVICES=$gpu
    .venv/bin/python experiments/quant4.py qat --name "$name" --init $init/model.pt --out $OUT --lr 3e-3 --steps $steps "$@"
    .venv/bin/python experiments/quant4.py check --runs $OUT/$name
    ev $OUT/$name --out $OUT/circuit
    case $name in BR8_s0_*_8k) ev $OUT/$name --chip-seed 200 --only-configs N1_full,N1_short,PCM,RRAM_1s --out $OUT/select;; esac
  ) > "$OUT/logs/$name.log" 2>&1; }
run 0 BR8_s1_abs2 $B1 4000 $A2 &
run 1 BR8_s2_abs2 $B2 4000 $A2 &
run 2 TC4_s0_abs2 $Q/ternres_satc_T4_c 4000 $A2 &
run 3 T4_s0_abs2 $Q/T4_c 4000 $A2 &
run 4 T4_s1_abs2 $Q/T4_c_s1 4000 $A2 &
run 5 T4_s2_abs2 $Q/T4_c_s2 4000 $A2 &
run 0 BR8_s0_abs2_8k $B0 8000 $A2 &
run 1 BR8_s0_abs3_8k $B0 8000 $A3 &
run 2 BR8_s0_pcm_8k $B0 8000 $PC &
run 3 BR8_s0_rram1s_8k $B0 8000 $R1 &
run 4 BR8_s1_abs2_8k $B1 8000 $A2 &
run 5 BR8_s1_abs3_8k $B1 8000 $A3 &
run 6 BR8_s1_rram1s_8k $B1 8000 $R1 &
run 7 BR8_s1_none_8k $B1 8000 &
run 6 BR8_s2_abs2_8k $B2 8000 $A2 &
run 7 BR8_s2_abs3_8k $B2 8000 $A3 &
run 4 BR8_s2_rram1s_8k $B2 8000 $R1 &
run 5 BR8_s2_none_8k $B2 8000 &
wait
echo "noise4 finished $(date '+%F %T')" | tee $OUT/logs/DONE
