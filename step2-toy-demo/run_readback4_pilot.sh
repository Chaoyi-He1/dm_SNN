#!/bin/bash
# 逐芯片读回再微调的试跑(设计 docs/superpowers/specs/2026-12-19-readback-4bit-design.md):
# 二值 T=8 种子 0、8000 步注入 2%;芯片 200–203;prog 3%、4%。每个 (设置, 点) 两个进程,各跑两块芯片。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
OUT=results/readback/pilot; LOG=$OUT/logs; mkdir -p $LOG
RUN=results/noise4/BR8_s0_abs2_8k REF=results/quant4/BR8_s0_int4
i=0
go() { local tag=$1; shift
  for p in prog=0.03 prog=0.04; do for chips in 200-201 202-203; do
    ( export CUDA_VISIBLE_DEVICES=$((i % 8))
      .venv/bin/python experiments/readback4.py --run $RUN --ref $REF --tag $tag --points $p --chips $chips --out $OUT "$@"
    ) > $LOG/${tag}_${p}_${chips}.log 2>&1 || echo "FAILED $tag $p $chips" >> $LOG/FAILED &
    i=$((i + 1)); sleep 2
  done; done; }
go S200_lr1e-3 --steps 200 --lr 1e-3
go S500_lr1e-3 --steps 500 --lr 1e-3
go S500_lr3e-4 --steps 500 --lr 3e-4
go thr_S200 --mode thr --steps 200 --lr 1e-3
go shift50_S500 --steps 500 --lr 1e-3 --rb-shift 50
wait
echo "pilot finished $(date '+%F %T')" | tee $LOG/PILOT_DONE
