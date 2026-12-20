#!/bin/bash
# 压力测试第二部分:训练改动(二值 T=8,三个种子,从 C 检查点出发,lr 3e-3 余弦到 0)。设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md。
# 用法:bash run_stress4_arms.sh b512   (P0 通过:k 倍 = 每步 512 句 × 1000k 步)
#       bash run_stress4_arms.sh b64    (P0 不通过:k 倍 = 每步 64 句 × 8000k 步,不跑 8 倍)
# 每条训练完:check,再在报告用芯片(100–109)上跑全部 13 条轴(stress4.py),基准 = results/quant4/BR8_s<种子>_int4。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
MODE=${1:?b512 或 b64}
Q=results/improve OUT=results/stress/train EV=results/stress/eval
mkdir -p $OUT/logs $EV
INIT=($Q/binres_src_T8_c $Q/binres_src_T8_s1_c $Q/binres_src_T8_s2_c)
if [ "$MODE" = b512 ]; then BATCH="--batch 512 --eval-every 250"; PER=1000; else BATCH="--eval-every 500"; PER=8000; fi
i=0
arm() { local x=$1 tag=$2; shift 2               # x = 几倍句数,tag = 注入的名字;其余是注入参数
  [ "$MODE" = b64 ] && [ "$x" = 8 ] && return
  for s in 0 1 2; do
    local name=BR8_s${s}_${tag}_x${x}_${MODE}
    ( export CUDA_VISIBLE_DEVICES=$((i % 8))
      .venv/bin/python experiments/quant4.py qat --name $name --init ${INIT[$s]}/model.pt --out $OUT --lr 3e-3 --steps $((PER * x)) $BATCH "$@" &&
      .venv/bin/python experiments/quant4.py check --runs $OUT/$name &&
      .venv/bin/python experiments/stress4.py --name BR8_s${s}_${tag}x${x} --run $OUT/$name --ref results/quant4/BR8_s${s}_int4 --out $EV
    ) > $OUT/logs/$name.log 2>&1 || echo "FAILED $name" >> $OUT/logs/FAILED &
    i=$((i + 1))
  done; }
arm 8 abs2 --noise abs --noise-sigma 0.02
arm 8 abs3 --noise abs --noise-sigma 0.03
arm 4 none
arm 4 abs2 --noise abs --noise-sigma 0.02
arm 4 abs3 --noise abs --noise-sigma 0.03
arm 4 abs4 --noise abs --noise-sigma 0.04
arm 4 rram1s --noise rram_1s --noise-sigma 1
arm 2 none
arm 2 abs2 --noise abs --noise-sigma 0.02
wait
echo "arms finished $(date '+%F %T')" | tee $OUT/logs/ARMS_DONE
