#!/bin/bash
# 加宽、注入 4%(和 4% + 读噪声 5%)的三条线,导线电阻带校准的切法:上限和上下各一档按全部电路误差放大重算(设计 2026-12-22 14:10 PT 补充第 4 条)。
# 要等 run_stress4_inject2.sh 跑完。写 logs/inject2_amp/amp_<批>_<线>_s<种子>.json,再由 experiments/stress4_wire_amp.py --kind inject2 合并。
# 用法:bash run_stress4_inject2_amp.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
[ -f results/stress/logs/inject2/DONE ] && [ ! -f results/stress/logs/inject2/FAILED ] || { echo "run_stress4_inject2.sh 还没有全部跑完"; exit 1; }
LOGS=results/stress/logs/inject2_amp; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
from experiments.stress4_tables import axis_values, limit, load
from experiments.stress4_wire_amp import KINDS
logs, sets, axes = KINDS["inject2"]
for tag, folder, _ in sets:
    R = load(folder)
    for name in ("BR8W_abs4x4", "TC4W_abs4x4", "TC4W_abs4r5x4"):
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
