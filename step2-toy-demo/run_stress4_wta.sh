#!/bin/bash
# 赢者通吃输出头和满量程取最大 logit 的 ADC(设计 2026-12-21 03:05 PT 补充),只评估,按点续跑:
#   报告用芯片 100–109:表 3 里有 ADC 一列的 19 条线 × 3 个种子,wta 和 adct 两条轴(各带"只开这一项"),写 results/stress/wta/;
#   复核芯片 800–819(20 块,从没用过):6 条主要的线 × 3 个种子的 wta 轴,写 results/stress/wta_recheck/。
# 运行、基准和硬件改法从 results/stress/eval 里同名文件读。用法:bash run_stress4_wta.sh(DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/wta; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
LINES = ["BR8_s{}_8k_abs2", "BR8_s{}_nonex4", "BR8_s{}_abs2x4", "BR8_s{}_abs3x4", "BR8_s{}_abs4x4", "BR8_s{}_rram1sx4",
         "BR8W_s{}_4k_none", "BR8W_s{}_abs2x4", "BR15_s{}_abs2x4", "TC4_s{}_4k_none", "TC4_s{}_abs2x4", "TC4W_s{}_4k_none",
         "TC4W_s{}_abs2x4", "TC4_s{}_abs2r5x4", "TC4W_s{}_abs2r5x4",
         "BR8_s{}_8k_abs2.pairs2", "TC4_s{}_abs2x4.pairs2", "BR8W_s{}_abs2x4.pairs2", "TC4W_s{}_abs2x4.pairs2"]
MAIN = ["BR8_s{}_8k_abs2", "TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4", "TC4_s{}_abs2r5x4", "TC4W_s{}_abs2r5x4"]
def job(stem, axes, out, extra=""):
    f = Path("results/stress/eval") / f"{stem}.json"
    r = json.loads(f.read_text(encoding="utf-8"))
    assert (r["chips"], r["chip_seed"]) == (10, 100) and "adc=4" in r["rows"], f
    v = r.get("variant")
    name = stem.removesuffix("." + v) if v else stem
    assert stem == f"{name}{'.' + v if v else ''}", f
    print(f".venv/bin/python experiments/stress4.py --name {name} --run {r['run']} --ref {r['ref_run']}"
          f"{' --variant ' + v if v else ''} --axes {axes}{extra} --out {out}")
for line in LINES:
    for s in range(3):
        job(line.format(s), "wta,adct", "results/stress/wta")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "wta", "results/stress/wta_recheck", " --chips 20 --chip-seed 800")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 24 --gpus 8
