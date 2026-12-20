#!/bin/bash
# RRAM 1 天曲线加长(设计 2026-12-19 17:04 PT 补充):rram1d 轴在 0.3 之后加 0.4、0.5、0.6、0.75、1(1 = 曲线本身,放一天)。只评估。
# 报告用芯片 100–109:results/stress/eval/ 里跑过 rram1d 的文件都续跑新的档(stress4.py 按点续跑,旧的档不重算);
# 复核芯片 600–619(20 块):results/stress/recheck/ 里的文件都跑整条 rram1d 轴。模型、基准和硬件改法从各自的 json 里读。
# 用 GPU 0–4(5–7 留给三值加宽的训练)。用法:bash run_stress4_rram1d.sh(DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记;以后再加长请换日志目录)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/rram1d; mkdir -p $LOGS
J=$LOGS/jobs.txt
# 任务表已有就不重建:run_queue.py 按行号记 .ok,文件集合变了(例如三值加宽的文件进了 eval/、recheck/)行号会错位
[ -f $J ] || .venv/bin/python - > $J <<'EOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
for d, chips in (("results/stress/eval", (10, 100)), ("results/stress/recheck", (20, 600))):
    for f in sorted(Path(d).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if d.endswith("eval") and not any(k.startswith("rram1d=") for k in r["rows"]):
            continue                                   # 没跑过 rram1d 的(3 对器件、坏点补偿)不加
        assert (r["chips"], r["chip_seed"]) == chips, f
        v = r.get("variant")
        name = f.stem.removesuffix("." + v) if v else f.stem
        assert f.name == f"{name}{'.' + v if v else ''}.json", f
        extra = "" if chips[1] == 100 else " --chips 20 --chip-seed 600"
        print(f".venv/bin/python experiments/stress4.py --name {name} --run {r['run']} --ref {r['ref_run']}"
              f"{' --variant ' + v if v else ''} --axes rram1d{extra} --out {d}")
EOF
wc -l $J; [ -n "$DRY" ] && exit 0          # DRY=1 只生成任务表
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers 20 --gpus 5
