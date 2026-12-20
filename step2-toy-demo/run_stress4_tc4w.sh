#!/bin/bash
# 三值 T=4 加宽到 d=256(设计 2026-12-19 17:04 PT 补充),一个种子从头到尾,配方全部照搬已有的两条:
#   起点链 iscan -> A1 -> bscan -> C:参数同 run_stress4_chains.sh,--merge satc --levels 4,加宽尺寸同 BR8W(从 improve/W_a0_d256 出发);
#   基准:4000 步、每步 64 句、lr 3e-3、不注入的 4 bit 微调(同 run_stress4_chains.sh);
#   4 倍训练:从 C 出发 32000 步,注入 2%(abs),lr 3e-3(同 run_stress4_models.sh);
#   评估:报告用芯片 100–109 全部轴(基准和 4 倍训练各一次),4 倍训练 + 2 对器件跑 all,prog,stuck,pcm,rram1s,rram1d;
#         复核芯片 600–619(20 块):4 倍训练不加器件和加 2 对器件各跑 all,prog,rram1d。
# 用法:bash run_stress4_tc4w.sh <种子> <GPU>;做完的步骤跳过(链看 C 的 model.pt,训练看 check.json,评估按点续跑)。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=$2
s=$1
COMMON="--fq-list 0.5,0.75,0.9 --scale-list 1,1.5,2,2.25,2.5,3,4 --lr 3e-3 --steps 12000"
WIDE="--a0 results/improve/W_a0_d256/model.pt --d 256 --dk 64 --dv 64 --d-ff 512 --heads 4"
I=results/improve T=results/stress/train EV=results/stress/eval RC=results/stress/recheck
mkdir -p $T/logs $RC
cname=ternres_satc_T4_W$([ "$s" = 0 ] || echo "_s$s")
ref=TC4W_s${s}_int4 run=TC4W_s${s}_abs2_x4_b64 name=TC4W_s${s}_abs2x4
PY=.venv/bin/python
stamp() { echo "$1 $(date '+%F %T')" | tee -a $T/logs/TC4W_s${s}.steps; }
fail() { echo "FAILED $1" >> $T/logs/FAILED; stamp "FAILED $1"; exit 1; }
bg() { local tag=$1; shift; ( "$@" > $T/logs/$tag.log 2>&1 || echo "FAILED $tag" >> $T/logs/FAILED ) & }

stamp "start seed $s gpu $2"
[ -f $I/${cname}_c/model.pt ] ||
  $PY experiments/binary_residual.py chain --name $cname --merge satc --levels 4 $COMMON --seed $s $WIDE > $I/${cname}_chain.log 2>&1 ||
  fail "$cname"
stamp "chain done"
[ -f $T/$ref/check.json ] ||
  { $PY experiments/quant4.py qat --name $ref --init $I/${cname}_c/model.pt --out $T --lr 3e-3 --steps 4000 &&
    $PY experiments/quant4.py check --runs $T/$ref; } > $T/logs/$ref.log 2>&1 || fail "$ref"
stamp "ref done"
bg TC4W_s${s}_4k_none.eval $PY experiments/stress4.py --name TC4W_s${s}_4k_none --run $T/$ref --ref $T/$ref --out $EV
[ -f $T/$run/check.json ] ||
  { $PY experiments/quant4.py qat --name $run --init $I/${cname}_c/model.pt --out $T --lr 3e-3 --steps 32000 --eval-every 500 \
      --noise abs --noise-sigma 0.02 &&
    $PY experiments/quant4.py check --runs $T/$run; } > $T/logs/$run.log 2>&1 || fail "$run"
stamp "x4 done"
bg $name.eval        $PY experiments/stress4.py --name $name --run $T/$run --ref $T/$ref --out $EV
bg $name.pairs2.eval $PY experiments/stress4.py --name $name --run $T/$run --ref $T/$ref --variant pairs2 \
                         --axes all,prog,stuck,pcm,rram1s,rram1d --out $EV
bg $name.recheck        $PY experiments/stress4.py --name $name --run $T/$run --ref $T/$ref --axes all,prog,rram1d \
                            --chips 20 --chip-seed 600 --out $RC
bg $name.pairs2.recheck $PY experiments/stress4.py --name $name --run $T/$run --ref $T/$ref --variant pairs2 --axes all,prog,rram1d \
                            --chips 20 --chip-seed 600 --out $RC
wait
stamp "evals done"
echo "seed $s finished $(date '+%F %T')" > $T/logs/TC4W_s${s}_DONE
