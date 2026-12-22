#!/bin/bash
# 版图的线电阻、驱动器和钳位的电阻,带校准的切法:每条线的上限和上下各一档,读噪声、阈值失配、比较器的失调跟着校准放大,重算(设计 2026-12-22 14:40、15:10 PT 补充)。
# 要等 run_stress4_layout_wire.sh 全部跑完(上限从它的结果读)。写 logs/wire_layout_amp/amp_<批>_<线>_s<种子>.json,再由 experiments/stress4_wire_amp.py --kind layout 合并。
# 用法:bash run_stress4_layout_wire_amp.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
SRC=results/stress/logs/wire_layout
[ -f $SRC/DONE ] && [ ! -f $SRC/FAILED ] || { echo "run_stress4_layout_wire.sh 还没有全部跑完"; exit 1; }
LOGS=results/stress/logs/wire_layout_amp; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
from experiments.stress4_tables import axis_values, limit, load
from experiments.stress4_wire_amp import KINDS, NAMES
logs, sets, axes = KINDS["layout"]
for tag, folder, _ in sets:
    R = load(folder)
    for name in NAMES:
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
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-16} --gpus 8
