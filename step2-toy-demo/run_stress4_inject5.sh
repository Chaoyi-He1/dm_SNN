#!/bin/bash
# 三值加宽注入 6% + 读噪声 5%(TC4W_abs6r5x4)的版图导线、驱动器和钳位,只评估(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-27 "接着补版图导线"的补充):
#   1. 轴和芯片同 run_stress4_inject3.sh 里推荐的那条;每条轴一个任务,写 $PARTS(在仓库外),跑完合进 wire_layout/、wire_layout_recheck/;
#   2. 带校准的切法按全部电路误差放大重算上限和上下各一档,不校准的按读噪声不随信号变小重算上限和下一档。
# 用法:bash run_stress4_inject5.sh(DRY=1 只生成第一批的任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
export PARTS=${PARTS:-/data/chaoyihe/dm_snn/run-parts/inject5}
S=results/stress; LOGS=$S/logs/inject5; mkdir -p $LOGS/a $LOGS/b "$PARTS"
A=$LOGS/a/jobs.txt; B=$LOGS/b/jobs.txt
[ -f $A ] || .venv/bin/python - > $A <<'PYEOF' || { rm -f $A; exit 1; }
import os
PARTS, jobs = os.environ["PARTS"], []
for s in range(3):
    b = f".venv/bin/python experiments/stress4.py --name TC4W_s{s}_abs6r5x4 --run results/stress/train/TC4W_s{s}_abs6r5_x4_b64 --ref results/stress/train/TC4W_s{s}_int4"
    # 第一个数是推荐的那条同一条轴的用时(分钟),只用来把长的排在前面
    for c, a in ((41, "l256co"), (41, "l128co"), (26, "l64co"), (20, "l64o"), (11, "l32o"), (11, "drv64co"), (11, "drv64o"), (11, "clp64o"), (4, "clp64co"), (7, "end64co,end64o"), (5, "end32o,end32co")):
        jobs.append((c, f"{b} --axes {a} --out {PARTS}/wire_layout/{a.replace(',', '-')}"))
    for c, a in ((74, "l128co"), (47, "l64o"), (46, "l64co"), (28, "l32o"), (12, "end64co"), (5, "end32o")):
        jobs.append((c, f"{b} --axes {a} --chips 20 --chip-seed 820 --no-alone --out {PARTS}/wire_layout_recheck/{a}"))
print("\n".join(j for _, j in sorted(jobs, key=lambda x: -x[0])))
PYEOF
wc -l $A; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $A --logs $LOGS/a --workers ${WORKERS:-24} --gpus 8
[ "$(ls $LOGS/a/*.ok 2>/dev/null | wc -l)" = "$(wc -l < $A)" ] || { echo "第一批没有全部跑完"; exit 1; }
for d in wire_layout wire_layout_recheck; do
  .venv/bin/python experiments/stress4_merge.py --parts "$PARTS/$d" --out $S/$d || exit 1
done
[ -f $B ] || .venv/bin/python - > $B <<'PYEOF' || { rm -f $B; exit 1; }
from experiments.stress4_tables import axis_values, limit, load
from experiments.stress4_wire_amp import KINDS
logs, sets, axes = KINDS["layout"]
name, wn = "TC4W_abs6r5x4", ".venv/bin/python experiments/diag/wire_noise.py"
def points(R, a, below):
    v = [x for x in axis_values(a) if f"{a}={x}" in R[name][0]["rows"]]
    if not v:
        return None
    lim, complete, _ = limit(R[name], a)
    assert complete, a
    i = -1 if lim is None else v.index(lim)
    return ",".join(f"{a}={x}" for x in v[max(i - below, 0):i + 2])
for tag, folder, _ in sets:
    R = load(folder)
    for a, _ in axes:
        if p := points(R, a, 1):
            for s in range(3):
                print(f"{wn} --eval {folder} --scale all --lines {name} --seeds {s} --points {p} --out {logs}/amp_{tag}_{name}_{a}_s{s}.json")
R = load("results/stress/wire_layout")
for a in ("l32o", "l64o", "end64o", "drv64o", "clp64o", "end32o"):
    for s in range(3):
        print(f"{wn} --eval results/stress/wire_layout --lines {name} --seeds {s} --points {points(R, a, 0)} --out {logs}/noise_{name}_{a}_s{s}.json")
PYEOF
wc -l $B
.venv/bin/python experiments/run_queue.py --jobs $B --logs $LOGS/b --workers ${WORKERS:-24} --gpus 8
[ "$(ls $LOGS/b/*.ok 2>/dev/null | wc -l)" = "$(wc -l < $B)" ] || { echo "第二批没有全部跑完"; exit 1; }
.venv/bin/python experiments/stress4_wire_amp.py --kind layout > $LOGS/b/amp.log
