#!/bin/bash
# 带器件误差的 4 bit 微调,试跑(二值 T=8 种子 0):选注入强度。设计 docs/superpowers/specs/2026-12-15-noise-aware-4bit-design.md
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
OUT=results/noise4/pilot; mkdir -p $OUT/logs; rm -f $OUT/logs/DONE
run() { local gpu=$1 name=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python experiments/quant4.py qat --name "$name" --init results/improve/binres_src_T8_c/model.pt --out $OUT --lr 3e-3 "$@" > "$OUT/logs/$name.log" 2>&1
  # 选择专用芯片(种子 200 起);理想电路的成绩也在结果里
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python experiments/circuit_int4.py --run $OUT/$name --chips 10 --chip-seed 200 --only-configs N1_full,N1_short,PCM,RRAM_1s --out $OUT/circuit >> "$OUT/logs/$name.log" 2>&1; }
run 0 abs2 --steps 4000 --noise abs --noise-sigma 0.02 &
run 1 abs3 --steps 4000 --noise abs --noise-sigma 0.03 &
run 2 abs4 --steps 4000 --noise abs --noise-sigma 0.04 &
run 3 abs6 --steps 4000 --noise abs --noise-sigma 0.06 &
run 4 pcm --steps 4000 --noise pcm --noise-sigma 1 &
run 5 rram1s --steps 4000 --noise rram_1s --noise-sigma 1 &
run 6 abs4_8k --steps 8000 --noise abs --noise-sigma 0.04 &
run 7 none_8k --steps 8000 &
# 不注入误差的 4000 步对照就是 results/quant4/BR8_s0_int4,用同样的选择芯片评估
CUDA_VISIBLE_DEVICES=7 .venv/bin/python experiments/circuit_int4.py --run results/quant4/BR8_s0_int4 --chips 10 --chip-seed 200 --only-configs N1_full,N1_short,PCM,RRAM_1s --out $OUT/circuit > $OUT/logs/none.log 2>&1
wait
echo "pilot finished $(date '+%F %T')" | tee $OUT/logs/DONE
