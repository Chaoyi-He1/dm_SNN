#!/bin/bash
# 注入 6% 的两条线补其他轴,和新推荐的线补版图导线的轴(设计 2026-12-23 04:45 PT 补充),只评估,按点续跑:
#   1. BR8W_abs6x4、TC4W_abs6x4(各 3 个种子):run_stress4_inject2.sh more 的全部轴(导线电阻、输出头读出、漂移和温度);
#   2. TC4W_abs4r5x4:版图的线、驱动器和钳位(芯片 100–109,l64o、l64co、l128co、end64co、l32o、end32o 再在 820–839 上复核)。
#   都跑完后,带校准的切法按全部电路误差放大重算上限和上下各一档。
# 用法:bash run_stress4_inject3.sh(DRY=1 只生成第一批的任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
S=results/stress; LOGS=$S/logs/inject3; mkdir -p $LOGS/a $LOGS/b
A=$LOGS/a/jobs.txt; B=$LOGS/b/jobs.txt
if [ ! -f $A ]; then
  for s in 0 1 2; do for m in BR8W TC4W; do
    echo "bash run_stress4_inject2.sh more ${m}_s${s}_abs6x4 $S/train/${m}_s${s}_abs6_x4_b64 $S/train/${m}_s${s}_int4"
  done; done > $A
  for s in 0 1 2; do
    b=".venv/bin/python experiments/stress4.py --name TC4W_s${s}_abs4r5x4 --run $S/train/TC4W_s${s}_abs4r5_x4_b64 --ref $S/train/TC4W_s${s}_int4"
    echo "$b --axes l32o,l64o,l64co,l128co,end64co,end64o,drv64co,clp64co,drv64o,clp64o,end32o,end32co,l256co --out $S/wire_layout"
    echo "$b --axes l32o,l64o,l64co,l128co,end64co,end32o --chips 20 --chip-seed 820 --no-alone --out $S/wire_layout_recheck"
  done >> $A
fi
wc -l $A; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $A --logs $LOGS/a --workers ${WORKERS:-12} --gpus 8
[ -f $LOGS/a/DONE ] && [ ! -f $LOGS/a/FAILED ] || { echo "第一批没有全部跑完"; exit 1; }
[ -f $B ] || .venv/bin/python - > $B <<'PYEOF' || { rm -f $B; exit 1; }
from experiments.stress4_tables import axis_values, limit, load
from experiments.stress4_wire_amp import KINDS
for kind, lines in (("inject2", ("BR8W_abs6x4", "TC4W_abs6x4")), ("layout", ("TC4W_abs4r5x4",))):
    logs, sets, axes = KINDS[kind]
    for tag, folder, _ in sets:
        R = load(folder)
        for name in lines:
            pts = []
            for a, _ in axes:
                v = [x for x in axis_values(a) if f"{a}={x}" in R[name][0]["rows"]]
                if v:
                    lim, complete, _ = limit(R[name], a)
                    assert complete, (name, a)
                    i = -1 if lim is None else v.index(lim)
                    pts += [f"{a}={x}" for x in v[max(i - 1, 0):i + 2]]
            for s in range(3):
                print(f".venv/bin/python experiments/diag/wire_noise.py --eval {folder} --scale all --lines {name} --seeds {s} --points {','.join(pts)} --out {logs}/amp_{tag}_{name}_s{s}.json")
PYEOF
wc -l $B
.venv/bin/python experiments/run_queue.py --jobs $B --logs $LOGS/b --workers ${WORKERS:-12} --gpus 8
