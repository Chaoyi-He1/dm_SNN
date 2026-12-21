#!/bin/bash
# 三值训练时多注入读噪声(设计 2026-12-20 补充):TC4 / TC4W 的 4 倍训练照搬原来的配方(从 C 出发,32000 步 × 每步 64 句,lr 3e-3,
# 编程误差注入 2% abs),只把注入的读噪声从 1% 加到 5%(--noise-read 0.05,乘在每个线性层输出和嵌入表读出上,每次读独立)。
#   评估:报告用芯片 100–109 全部轴;加 2 对器件跑 all,prog,read,stuck,pcm,rram1s,rram1d;
#         复核芯片 600–619(20 块):不加器件和加 2 对器件各跑 all,prog,read,rram1d。基准用原来的(TC4 种子 0 在 quant4/ 下)。
# 用法:bash run_stress4_read.sh <TC4|TC4W> <种子> <GPU>;做完的步骤跳过(训练看 check.json,评估按点续跑)。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=$3
M=$1 s=$2
I=results/improve T=results/stress/train EV=results/stress/eval RC=results/stress/recheck
mkdir -p $T/logs $RC
sfx=$([ "$s" = 0 ] || echo "_s$s")
case $M in
  TC4)  init=$I/ternres_satc_T4${sfx}_c/model.pt;   ref=$([ "$s" = 0 ] && echo results/quant4/TC4_s0_int4 || echo $T/TC4_s${s}_int4) ;;
  TC4W) init=$I/ternres_satc_T4_W${sfx}_c/model.pt; ref=$T/TC4W_s${s}_int4 ;;
  *) echo "model must be TC4 or TC4W"; exit 1 ;;
esac
run=${M}_s${s}_abs2r5_x4_b64 name=${M}_s${s}_abs2r5x4
PY=.venv/bin/python
stamp() { echo "$1 $(date '+%F %T')" | tee -a $T/logs/${M}_s${s}_r5.steps; }
fail() { echo "FAILED $1" >> $T/logs/FAILED; stamp "FAILED $1"; exit 1; }
bg() { local tag=$1; shift; ( "$@" > $T/logs/$tag.log 2>&1 || echo "FAILED $tag" >> $T/logs/FAILED ) & }

stamp "start $M seed $s gpu $3"
[ -f $T/$run/check.json ] ||
  { $PY experiments/quant4.py qat --name $run --init $init --out $T --lr 3e-3 --steps 32000 --eval-every 500 \
      --noise abs --noise-sigma 0.02 --noise-read 0.05 &&
    $PY experiments/quant4.py check --runs $T/$run; } > $T/logs/$run.log 2>&1 || fail "$run"
stamp "x4 done"
bg $name.eval           $PY experiments/stress4.py --name $name --run $T/$run --ref $ref --out $EV
bg $name.pairs2.eval    $PY experiments/stress4.py --name $name --run $T/$run --ref $ref --variant pairs2 \
                            --axes all,prog,read,stuck,pcm,rram1s,rram1d --out $EV
bg $name.recheck        $PY experiments/stress4.py --name $name --run $T/$run --ref $ref --axes all,prog,read,rram1d \
                            --chips 20 --chip-seed 600 --out $RC
bg $name.pairs2.recheck $PY experiments/stress4.py --name $name --run $T/$run --ref $ref --variant pairs2 --axes all,prog,read,rram1d \
                            --chips 20 --chip-seed 600 --out $RC
wait
stamp "evals done"
echo "$M seed $s finished $(date '+%F %T')" > $T/logs/${M}_s${s}_r5_DONE
