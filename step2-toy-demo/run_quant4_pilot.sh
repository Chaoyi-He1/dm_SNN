#!/bin/bash
# 4 bit 微调的试跑(种子 0,二值 src T=8):选学习率,另加两个消融。每个运行一张卡,共 8 张。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
OUT=results/quant4/pilot; mkdir -p $OUT
INIT=results/improve/binres_src_T8_c/model.pt
STEPS=${STEPS:-4000}
run() { local gpu=$1 name=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python experiments/quant4.py qat --name "$name" --init $INIT --out $OUT --steps "$STEPS" "$@" > "$OUT/$name.log" 2>&1 & }
run 0 int4_lr3e-4 --lr 3e-4
run 1 int4_lr1e-3 --lr 1e-3
run 2 int4_lr3e-3 --lr 3e-3
run 3 float_lr3e-4 --lr 3e-4 --float-control
run 4 float_lr1e-3 --lr 1e-3 --float-control
run 5 float_lr3e-3 --lr 3e-3 --float-control
run 6 int4_lr1e-3_floatthr --lr 1e-3 --float-thresholds
run 7 pair16_lr1e-3 --lr 1e-3 --qmax 15
wait
echo "pilot finished $(date '+%F %T')" > $OUT/DONE
