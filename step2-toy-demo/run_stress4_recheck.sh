#!/bin/bash
# 复核(设计"复核"一节):到达 2.5% 或更高的候选,用新芯片(种子 600–619,20 块)重测 prog 轴和 all 轴。
# 同一模型不加改法的那一行也重测,好在同一批新芯片上比。结果 results/stress/recheck/<名字>[.<改法>].json。
# 用法:run_stress4_recheck.sh <标记> "名字 运行目录 基准 改法|-" ...
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
TAG=$1; shift
OUT=results/stress/recheck; mkdir -p $OUT/logs; rm -f $OUT/logs/${TAG}_DONE
i=0
for j in "$@"; do
  set -- $j
  v=$4; [ "$v" = "-" ] && v=""
  log=$OUT/logs/$1${v:+.$v}.log
  ( CUDA_VISIBLE_DEVICES=$((i % 8)) .venv/bin/python experiments/stress4.py --name "$1" --run "$2" --ref "$3" ${v:+--variant $v} \
      --axes all,prog --chips 20 --chip-seed 600 --out $OUT > $log 2>&1 || echo "FAILED $1 $v" >> $OUT/logs/FAILED ) &
  i=$((i + 1))
done
wait
echo "recheck $TAG finished $(date '+%F %T')" | tee $OUT/logs/${TAG}_DONE
