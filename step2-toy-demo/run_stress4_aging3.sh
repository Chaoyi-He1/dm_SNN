#!/bin/bash
# 再一次审查之后的补跑(设计 2026-12-22 10:10 PT 补充),只评估,按点续跑:
#   漂移和温度:芯片 100–109,6 条主要的线 × 3 个种子,6 条新轴,写 results/stress/aging3/;新芯片 760–779,除现在最好的模型外 5 条线,4 条 PCM 轴,写 results/stress/aging3_recheck/。
#   导线电阻:带校准的 4 种切法,上限和上下各一档,读噪声、阈值失配、比较器的失调一起放大;芯片 100–109 和(64、128、256 见方)720–739。写 logs/aging3/amp_<批>_<线>_s<种子>.json,之后合进 wire/amp_scaled.json 和 wire_open_recheck/amp_scaled.json。
#   三值加宽的小块改成 128 行:wire/shape.json。
# 用法:bash run_stress4_aging3.sh(DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/aging3; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
from experiments.stress4_tables import axis_values, limit, load
MAIN = ["TC4W_s{}_abs2r5x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4", "TC4_s{}_abs2x4", "TC4_s{}_abs2r5x4", "BR8_s{}_8k_abs2"]
def job(stem, axes, out, extra=""):
    r = json.loads((Path("results/stress/eval") / f"{stem}.json").read_text(encoding="utf-8"))
    assert (r["chips"], r["chip_seed"], r.get("variant")) == (10, 100, None), stem
    print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --axes {axes}{extra} --out {out}")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "pcmfa,pcmi20,pcmi15,pcmi12,rtmprb,rtmprx", "results/stress/aging3")
print(".venv/bin/python experiments/diag/wire_shape.py")
for folder, tag, axes in (("results/stress/wire", "report", ("w32co", "w64co", "w128co", "w256co")), ("results/stress/wire_open_recheck", "recheck", ("w64co", "w128co", "w256co"))):
    R = load(folder)
    for line in MAIN:
        name, pts = line.replace("_s{}", ""), []
        for a in axes:
            v = [x for x in axis_values(a) if x > 0 and f"{a}={x}" in R[name][0]["rows"]]
            i = v.index(limit(R[name], a)[0])
            pts += [f"{a}={x}" for x in v[max(i - 1, 0):i + 2]]
        for s in range(3):
            print(f".venv/bin/python experiments/diag/wire_noise.py --eval {folder} --scale all --lines {name} --seeds {s} --points {','.join(pts)} --out {'results/stress/logs/aging3'}/amp_{tag}_{name}_s{s}.json")
for line in MAIN[:5]:
    for s in range(3):
        job(line.format(s), "pcmfa,pcmi20,pcmi15,pcmi12", "results/stress/aging3_recheck", " --chips 20 --chip-seed 760 --no-alone")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-16} --gpus 8
