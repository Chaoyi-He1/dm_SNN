#!/bin/bash
# 加宽的模型(BR8W、TC4W)训 4 倍时注入 3%、4%(设计 2026-12-22 01:20 PT 补充):配方照搬 abs2x4,只改 --noise-sigma。
#   训练 12 个(2 个模型 × 2 种注入 × 3 个种子),接着各自评估:芯片 100–109(不加器件、加 2 对器件)和复核芯片 600–619。
# 用法:bash run_stress4_wide_inject.sh               全部(12 个工人,8 块 GPU;DRY=1 只生成任务表)
#       bash run_stress4_wide_inject.sh <BR8W|TC4W> <3|4> <种子>   只做一个(GPU 由 CUDA_VISIBLE_DEVICES 定);做完的步骤跳过(训练看 check.json,评估按点续跑)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
PY=.venv/bin/python
if [ $# = 0 ]; then
  LOGS=results/stress/logs/wide_inject; mkdir -p $LOGS
  J=$LOGS/jobs.txt
  [ -f $J ] || for s in 0 1 2; do for n in 4 3; do for m in BR8W TC4W; do echo "bash run_stress4_wide_inject.sh $m $n $s"; done; done; done > $J
  wc -l $J; [ -n "$DRY" ] && exit 0
  exec $PY experiments/run_queue.py --jobs $J --logs $LOGS --workers 12 --gpus 8
fi
M=$1 n=$2 s=$3
I=results/improve T=results/stress/train EV=results/stress/eval RC=results/stress/recheck
sfx=$([ "$s" = 0 ] || echo "_s$s")
case $M in
  BR8W) init=$I/binres_src_T8_W${sfx}_c/model.pt ;;
  TC4W) init=$I/ternres_satc_T4_W${sfx}_c/model.pt ;;
  *) echo "model must be BR8W or TC4W"; exit 1 ;;
esac
case $n in 3|4) ;; *) echo "injection must be 3 or 4"; exit 1 ;; esac
ref=$T/${M}_s${s}_int4 run=${M}_s${s}_abs${n}_x4_b64 name=${M}_s${s}_abs${n}x4
[ -f $init ] && [ -f $ref/check.json ] || { echo "missing $init or $ref"; exit 1; }
[ -f $T/$run/check.json ] ||
  { $PY experiments/quant4.py qat --name $run --init $init --out $T --lr 3e-3 --steps 32000 --eval-every 500 --noise abs --noise-sigma 0.0$n &&
    $PY experiments/quant4.py check --runs $T/$run; } || exit 1
pids=()
ev() { $PY experiments/stress4.py --name $name --run $T/$run --ref $ref "$@" & pids+=($!); }
ev --axes all,prog,read,thr,state,offset,stuck,gain_lo,gain_hi,adc,adct,pcm,rram1s,rram1d --out $EV
ev --variant pairs2 --axes all,prog,read,stuck,pcm,rram1s,rram1d --out $EV
ev --axes all,prog,read,rram1d --chips 20 --chip-seed 600 --out $RC
ev --variant pairs2 --axes all,prog,read,rram1d --chips 20 --chip-seed 600 --out $RC
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
exit $rc
