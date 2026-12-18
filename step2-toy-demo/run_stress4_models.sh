#!/bin/bash
# 压力测试第二部分:模型改动(三值 T=4、二值 T=8 加宽到 d=256、二值 T=15),各三个种子,同一个配方:
# 从各自的 C 检查点出发,每步 64 句 × 32000 步(4 倍句数),注入 2%,lr 3e-3 余弦到 0;再在报告用芯片上跑全部 13 条轴,
# 基准 = 各自同一种子 4000 步不注入的 4 bit 模型(run_stress4_chains.sh 做的;三值种子 0 用 results/quant4/TC4_s0_int4)。
# 每条等它的基准做完(check.json 出现)才开始。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
OUT=results/stress/train EV=results/stress/eval
i=0
one() { local tag=$1 s=$2 cdir=$3 ref=$4
  local name=${tag}_s${s}_abs2_x4_b64
  ( export CUDA_VISIBLE_DEVICES=$((i % 8))
    until [ -f $ref/check.json ] || grep -q "FAILED $(basename $ref)\$" $OUT/logs/FAILED 2>/dev/null; do sleep 60; done
    [ -f $ref/check.json ] || exit 1
    .venv/bin/python experiments/quant4.py qat --name $name --init $cdir/model.pt --out $OUT --lr 3e-3 --steps 32000 --eval-every 500 \
        --noise abs --noise-sigma 0.02 &&
    .venv/bin/python experiments/quant4.py check --runs $OUT/$name &&
    .venv/bin/python experiments/stress4.py --name ${tag}_s${s}_abs2x4 --run $OUT/$name --ref $ref --out $EV
  ) > $OUT/logs/$name.log 2>&1 || echo "FAILED $name" >> $OUT/logs/FAILED &
  i=$((i + 1)); }
I=results/improve
one TC4 0 $I/ternres_satc_T4_c results/quant4/TC4_s0_int4
one TC4 1 $I/ternres_satc_T4_s1_c $OUT/TC4_s1_int4
one TC4 2 $I/ternres_satc_T4_s2_c $OUT/TC4_s2_int4
for s in 0 1 2; do
  sfx=$([ $s = 0 ] && echo "" || echo "_s$s")
  one BR8W $s $I/binres_src_T8_W${sfx}_c $OUT/BR8W_s${s}_int4
  one BR15 $s $I/binres_src_T15${sfx}_c $OUT/BR15_s${s}_int4
done
wait
echo "models finished $(date '+%F %T')" | tee $OUT/logs/MODELS_DONE
