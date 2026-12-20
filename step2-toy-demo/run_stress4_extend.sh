#!/bin/bash
# 加长网格后续跑(设计 2026-12-18 补充"网格加长"):对给出的结果文件,用文件里记的模型、基准、芯片和改法,
# 只续跑给出的轴(必须给,例如 prog,含 prog_alone)新加的档;已有的档跳过,误差设置不同会报错。
# 用法:run_stress4_extend.sh <标记> <轴,逗号分隔> results/stress/<目录>/<文件>.json ...
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
TAG=${1:?用法: run_stress4_extend.sh <标记> <轴> <文件>.json ...}; AXES=${2:?要给轴,例如 prog}; shift 2
case $AXES in *.json) echo "第二个参数是轴,不是文件: $AXES" >&2; exit 1;; esac
LOGS=results/stress/logs/extend; mkdir -p $LOGS; rm -f $LOGS/${TAG}_DONE
i=0
for f in "$@"; do
  read -r run ref chips seed variant <<< "$(.venv/bin/python -c "
import json, sys; r = json.load(open(sys.argv[1]))
print(r['run'], r['ref_run'], r['chips'], r['chip_seed'], r.get('variant') or '-')" "$f")"
  b=$(basename "$f" .json); name=${b%%.*}; [ "$variant" = "-" ] && variant=""
  log=$LOGS/$(basename "$(dirname "$f")").$b.log
  ( CUDA_VISIBLE_DEVICES=$((i % 8)) .venv/bin/python experiments/stress4.py --name "$name" --run "$run" --ref "$ref" \
      ${variant:+--variant $variant} --axes "$AXES" --chips "$chips" --chip-seed "$seed" --out "$(dirname "$f")" \
      > $log 2>&1 || echo "FAILED $f" >> $LOGS/FAILED ) &
  i=$((i + 1))
done
wait
echo "extend $TAG finished $(date '+%F %T')" | tee $LOGS/${TAG}_DONE
