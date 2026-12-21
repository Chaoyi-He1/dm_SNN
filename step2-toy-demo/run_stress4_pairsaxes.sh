#!/bin/bash
# 2 对器件的线补测其余的轴(设计 2026-12-20 补充),只评估,按点续跑(旧的档不重算):
#   报告用芯片 100–109:TC4 / TC4W / BR8W 训 4 倍注入 2% 和 8000 步模型(BR8_8k_abs2)的 .pairs2 文件加 read,thr,state,offset,gain_lo,gain_hi,adc
#     (stress4.py 同时加各轴的"只开这一项";那些行不含编程误差和坏点,2 对器件不起作用,应和不加器件的文件逐位一样,当作核对);
#   复核芯片 600–619(20 块):TC4 / TC4W / BR8W 训 4 倍注入 2% 不加器件和加 2 对器件的文件加 read 轴(和读噪声注入的新训练对照)。
# 用 GPU 0–1(2–7 留给读噪声注入的训练)。用法:bash run_stress4_pairsaxes.sh(DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/pairsaxes; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
def job(f, axes, extra=""):
    r = json.loads(f.read_text(encoding="utf-8"))
    v = r.get("variant")
    name = f.stem.removesuffix("." + v) if v else f.stem
    assert f.name == f"{name}{'.' + v if v else ''}.json", f
    print(f".venv/bin/python experiments/stress4.py --name {name} --run {r['run']} --ref {r['ref_run']}"
          f"{' --variant ' + v if v else ''} --axes {axes}{extra} --out {f.parent}")
for line in ("TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4", "BR8_s{}_8k_abs2"):
    for s in range(3):
        f = Path("results/stress/eval") / (line.format(s) + ".pairs2.json")
        r = json.loads(f.read_text(encoding="utf-8"))
        assert (r["chips"], r["chip_seed"]) == (10, 100), f
        job(f, "read,thr,state,offset,gain_lo,gain_hi,adc")
for line in ("TC4_s{}_abs2x4", "TC4W_s{}_abs2x4", "BR8W_s{}_abs2x4"):
    for s in range(3):
        for v in ("", ".pairs2"):
            f = Path("results/stress/recheck") / (line.format(s) + v + ".json")
            r = json.loads(f.read_text(encoding="utf-8"))
            assert (r["chips"], r["chip_seed"]) == (20, 600), f
            job(f, "read", " --chips 20 --chip-seed 600")
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 8 --gpus 2
