#!/bin/bash
# 组合(设计 2026-12-19 补充"组合"):4 倍训练 / 加宽 / 三值的检查点 + 每个权重 2 对器件,只评估。
# 模型和基准从 results/stress/eval/<线>.json 里读(和不加器件的那一行完全相同)。
# 报告用芯片 100–109 跑 all,prog,stuck,pcm,rram1s,rram1d;复核芯片 600–619(20 块)跑 all,prog。24 个任务,24 个工人分 8 张卡。
# 用法:bash run_stress4_combo.sh            (可重启:做完的任务有 .ok 标记,stress4.py 也按点续跑)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/combo; mkdir -p $LOGS
J=$LOGS/jobs.txt; R=$LOGS/jobs_recheck.tmp; : > $J; : > $R
for line in BR8W_@_abs2x4 BR8_@_abs3x4 BR8_@_abs4x4 TC4_@_abs2x4; do
  for s in 0 1 2; do
    name=${line//@/s$s}
    read -r run ref <<< "$(.venv/bin/python -c "
import json, sys; r = json.load(open(sys.argv[1])); assert not r.get('variant'); print(r['run'], r['ref_run'])" results/stress/eval/$name.json)"
    [ -n "$ref" ] || { echo "读不到 $name 的模型和基准" >&2; exit 1; }
    echo ".venv/bin/python experiments/stress4.py --name $name --run $run --ref $ref --variant pairs2 --axes all,prog,stuck,pcm,rram1s,rram1d --out results/stress/eval" >> $J
    echo ".venv/bin/python experiments/stress4.py --name $name --run $run --ref $ref --variant pairs2 --axes all,prog --chips 20 --chip-seed 600 --out results/stress/recheck" >> $R
  done
done
cat $R >> $J; rm -f $R                  # 报告用芯片的任务排在前面
wc -l $J; [ -n "$DRY" ] && exit 0          # DRY=1 只生成任务表
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 24 --gpus 8
