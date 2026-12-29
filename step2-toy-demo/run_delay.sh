#!/bin/bash
# 电路延迟对准确率的影响(设计 docs/superpowers/specs/2026-12-29-delay-design.md):
#   6 条线 × 3 个种子 × 每条轴,芯片 100–109(同时跑只开这一项的),新芯片 1300–1319 复核;每条轴一个任务,写 $PARTS(在仓库外),跑完合进 results/delay/{eval,recheck}/。
# 用法:bash run_delay.sh single(单项的轴),bash run_delay.sh tw(按 experiments/delay/speeds.py 的三组速度缩短读窗,要在 speeds.py 提交之后跑)。
#   一条轴连着两档不过就停(上限只看第一次不过之前的档);tw 不跑只开这一项的。
#   DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记。两批的结果合在同一个目录里。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 OMP_NUM_THREADS=4
export PARTS=${PARTS:-/data/chaoyihe/dm_snn/run-parts/delay}
export PHASE=${1:?single 或 tw}
R=results/delay; LOGS=$R/logs/$PHASE; mkdir -p $LOGS "$PARTS"
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json, os
from pathlib import Path
PARTS, jobs = os.environ["PARTS"], []
LINES = ("TC4W_abs4r5x4", "TC4W_abs6r5x4", "TC4W_abs2x4", "TC4_abs2x4", "BR8W_abs2x4", "BR8_8k_abs2")
# 前一个数只用来把长的排在前面
AXES = dict(tw=[(12, f"{a}_{g}") for a in ("tw", "twf") for g in ("slow", "mid", "fast")],
            single=((10, "imax"), (12, "late,late1,late4"), (8, "latx,lateg"), (9, "wid_lo,wid_hi"), (9, "wid_r,wid1_r"), (4, "wid1_lo"),
        (9, "cmpn,rst"), (8, "leakn_hi,leakn_lo"), (9, "leakm_hi,leakm_lo")))[os.environ["PHASE"]]
for line in LINES:
    model, train = line.split("_", 1)
    for s in range(3):
        d = json.loads(Path(f"results/stress/eval/{model}_s{s}_{train}.json").read_text(encoding="utf-8"))
        b = f".venv/bin/python experiments/stress4.py --name {model}_s{s}_{train} --run {d['run']} --ref {d['ref_run']} --stop-after 2"
        for c, a in AXES:
            c *= 2 if model.startswith("BR8") else 1
            jobs.append((0, c, f"{b} --axes {a}{' --no-alone' if os.environ['PHASE'] == 'tw' else ''} --out {PARTS}/eval/{a.replace(',', '-')}"))
            jobs.append((1, 2 * c, f"{b} --axes {a} --chips 20 --chip-seed 1300 --no-alone --out {PARTS}/recheck/{a.replace(',', '-')}"))
print("\n".join(j for *_, j in sorted(jobs, key=lambda x: (x[0], -x[1]))))      # 先跑芯片 100–109 的,再复核;各自长的在前
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-24} --gpus 8
[ "$(ls $LOGS/*.ok 2>/dev/null | wc -l)" = "$(wc -l < $J)" ] || { echo "没有全部跑完"; exit 1; }
for d in eval recheck; do .venv/bin/python experiments/stress4_merge.py --parts "$PARTS/$d" --out $R/$d || exit 1; done
