#!/bin/bash
# 推荐的 TC4W_abs4r5x4,版图导线不校准的切法:读噪声不随信号变小,重算上限和下一档(芯片 100–109)。
# 设计 2026-12-23 04:10 PT 补充第 3 条;run_stress4_inject3.sh 的第二批只排了带校准的,漏了这一项。
# 写 logs/wire_layout_amp/noise_TC4W_abs4r5x4_s<种子>.json,由 experiments/stress4_wire_amp.py --kind layout 合并。
# 用法:bash run_stress4_inject3_noise.sh(DRY=1 只生成任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/inject3/c; mkdir -p $LOGS; J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
from experiments.stress4_tables import axis_values, limit, load
R, name, noise = load("results/stress/wire_layout"), "TC4W_abs4r5x4", []
for a in ("l32o", "l64o", "end64o", "drv64o", "clp64o", "end32o"):
    v, (lim, complete, _) = axis_values(a), limit(R[name], a)
    assert complete and lim is not None, a
    i = v.index(lim)
    noise += [f"{a}={x}" for x in v[i:i + 2]]
for s in range(3):
    print(f".venv/bin/python experiments/diag/wire_noise.py --eval results/stress/wire_layout --lines {name} --seeds {s} --points {','.join(noise)} --out results/stress/logs/wire_layout_amp/noise_{name}_s{s}.json")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
exec .venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-3} --gpus 8
