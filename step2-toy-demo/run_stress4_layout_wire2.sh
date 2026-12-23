#!/bin/bash
# 版图导线的三项补查(设计 2026-12-23 04:20 PT 补充),只评估,按点续跑:
#   1. 32 见方不校准的线电阻(l32o)在新芯片 820–839(20 块)上复核;
#   2. 32 见方时驱动器和钳位的电阻(end32o、end32co):芯片 100–109,end32o 再在新芯片上复核;end32co 的上限和上下各一档按全部电路误差放大重算;
#   3. 不校准的切法(l32o、l64o、end64o、drv64o、clp64o、end32o),读噪声不随信号变小,重算上限和下一档(芯片 100–109)。
# 写进 wire_layout/、wire_layout_recheck/ 的同名文件;重算的写 logs/wire_layout_amp/,由 experiments/stress4_wire_amp.py --kind layout 合并。
# 用法:bash run_stress4_layout_wire2.sh(DRY=1 只生成第一批的任务表)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/wire_layout2; mkdir -p $LOGS/a $LOGS/b
A=$LOGS/a/jobs.txt; B=$LOGS/b/jobs.txt
[ -f $A ] || .venv/bin/python - > $A <<'PYEOF' || { rm -f $A; exit 1; }
import json
from pathlib import Path
MAIN = ["BR8_s{}_8k_abs2", "BR8W_s{}_abs2x4", "TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "TC4_s{}_abs2r5x4", "TC4W_s{}_abs2r5x4"]
for folder, chips, axes, extra in (("results/stress/wire_layout", (10, 100), "end32o,end32co", ""),
                                   ("results/stress/wire_layout_recheck", (20, 820), "l32o,end32o", " --chips 20 --chip-seed 820 --no-alone")):
    for line in MAIN:
        for s in range(3):
            stem = line.format(s)
            r = json.loads((Path(folder) / f"{stem}.json").read_text(encoding="utf-8"))
            assert (r["chips"], r["chip_seed"]) == chips, stem
            print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --axes {axes}{extra} --out {folder}")
PYEOF
wc -l $A; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $A --logs $LOGS/a --workers ${WORKERS:-24} --gpus 8
[ -f $LOGS/a/DONE ] && [ ! -f $LOGS/a/FAILED ] || { echo "第一批没有全部跑完"; exit 1; }
[ -f $B ] || .venv/bin/python - > $B <<'PYEOF' || { rm -f $B; exit 1; }
from experiments.stress4_tables import axis_values, limit, load
from experiments.stress4_wire_amp import NAMES
R, out = load("results/stress/wire_layout"), "results/stress/logs/wire_layout_amp"
for name in NAMES:
    amp, noise = [], []
    for a in ("end32co", "l32o", "l64o", "end64o", "drv64o", "clp64o", "end32o"):
        v, (lim, complete, _) = axis_values(a), limit(R[name], a)
        assert complete, (name, a)
        i = -1 if lim is None else v.index(lim)
        if a == "end32co":
            amp = [f"{a}={x}" for x in v[max(i - 1, 0):i + 2]]
        else:
            noise += [f"{a}={x}" for x in v[max(i, 0):i + 2]]
    for s in range(3):
        base = f".venv/bin/python experiments/diag/wire_noise.py --eval results/stress/wire_layout --lines {name} --seeds {s}"
        print(f"{base} --scale all --points {','.join(amp)} --out {out}/amp_report_{name}_s{s}_end32.json")
        print(f"{base} --points {','.join(noise)} --out {out}/noise_{name}_s{s}.json")
PYEOF
wc -l $B
.venv/bin/python experiments/run_queue.py --jobs $B --logs $LOGS/b --workers ${WORKERS:-24} --gpus 8
