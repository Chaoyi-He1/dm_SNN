#!/bin/bash
# 输出头的读出和大读噪声一起测(设计 2026-12-21 17:25 PT 补充),只评估,按点续跑:
#   报告用芯片 100–109:6 条主要的线 × 3 个种子,读噪声 × 5 种读出、每一路增益、固定参考的 ADC(和上端每次知道的对照)、比较器树,写 results/stress/readout/;
#   复核芯片 740–759(20 块,从没用过):同样的轴,再加对照 read、adct、wta,只做其余误差在 N1 值的口径,写 results/stress/readout_recheck/。
# 用法:bash run_stress4_readout.sh(DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/readout; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
MAIN = ["BR8_s{}_8k_abs2", "TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4", "TC4_s{}_abs2r5x4", "TC4W_s{}_abs2r5x4"]
AXES = "read_a6,read_a5,read_t5,read_t4,read_w,hgain,adcf,adcu,tree,treen"
def job(stem, out, extra="", more=""):
    more += ",read_a8,read_a7,read_t7" if stem.startswith("BR8_") else ""      # 现在最好的模型 1% 读噪声下就要 7 位
    r = json.loads((Path("results/stress/eval") / f"{stem}.json").read_text(encoding="utf-8"))
    assert (r["chips"], r["chip_seed"], r.get("variant")) == (10, 100, None), stem
    print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']} --axes {AXES}{more}{extra} --out {out}")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "results/stress/readout")
for line in MAIN:
    for s in range(3):
        job(line.format(s), "results/stress/readout_recheck", " --chips 20 --chip-seed 740 --no-alone", ",read,adct,wta")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 36 --gpus 8
