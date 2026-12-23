#!/bin/bash
# 漂移和温度加 2 对器件,HERMES 把放大的电路误差全算上、再加每个极性两个器件的拟合(设计 2026-12-23 13:10 PT 补充),只评估,按点续跑:
#   1. 每个权重 2 对器件(.pairs2):9 条线的 PCM(90 nm 和 HERMES)写 results/stress/aging4/;推荐的三值加宽、注入 6% 的二值加宽、不加宽的三值两条、现在最好的模型的
#      RRAM 漂移和温度、PCM 温度写 results/stress/aging4_rram/,阈值失配、gain cell、失调、增益、ADC 续写 results/stress/eval/ 的同名 .pairs2 文件(没测过的三条线);
#   2. 不加器件:hermfa、hermi20 只给刚编程完能过的三条线;herm2fa、herm2i20(每个权重本来就是 4 个器件)给 9 条线。写 results/stress/aging4/;
#   3. 新芯片 760–779(20 块)复核主要的几条,写 results/stress/aging4_recheck/、aging4_rram_recheck/;现在最好的模型以前没有在这批芯片上测过 pcmfa、pcmi20、pcmi15、pcmi12,一起补上。
# 任务表按 2026-12-23 13:35 PT 补充(开跑前的审查)改过。
# 同一个文件只有一个任务写。用法:bash run_stress4_aging4.sh(DRY=1 只生成任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
LOGS=results/stress/logs/aging4; mkdir -p $LOGS
J=$LOGS/jobs.txt
[ -f $J ] || .venv/bin/python - > $J <<'PYEOF' || { rm -f $J; exit 1; }
import json
from pathlib import Path
S = Path("results/stress")
def job(line, s, axes, out, pairs=False, recheck=False, ev=False):
    stem = line.format(s)
    r = json.loads((S / "eval" / f"{stem}{'.pairs2' if ev else ''}.json").read_text(encoding="utf-8"))
    assert (r["chips"], r["chip_seed"], r.get("variant")) == (10, 100, "pairs2" if ev else None), stem
    print(f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']}{' --variant pairs2' if pairs else ''} --axes {axes} --no-alone"
          f"{' --chips 20 --chip-seed 760' if recheck else ''} --out {S / out}")
BEST, BIN6, TER6 = "TC4W_s{}_abs4r5x4", "BR8W_s{}_abs6x4", "TC4W_s{}_abs6x4"
NARROW, NOW = ("TC4_s{}_abs2r5x4", "TC4_s{}_abs2x4"), "BR8_s{}_8k_abs2"
OLD = ("BR8W_s{}_abs2x4", "TC4W_s{}_abs2r5x4", "TC4W_s{}_abs2x4")
PCM, MORE = "pcmfa,pcmi20,hermf,hermfa,hermi20", ",pcmi15,pcmi12"
RRAM = "cmo,cmoz,cmop,rtmp,rtmpb,rtmpx,rtmpr,rtmprb,rtmprx,ptmp,ptmpr"
for re in (False, True):
    tail = "_recheck" if re else ""
    for line in (BEST, *NARROW, BIN6, NOW):
        for s in range(3):
            job(line, s, PCM + (MORE if line in (*NARROW, NOW) else ""), "aging4" + tail, pairs=True, recheck=re)
    for line in (BEST, BIN6, TER6, *NARROW, *OLD, NOW):
        for s in range(3):
            job(line, s, ("hermfa,hermi20," if line in (BEST, BIN6, TER6) else "") + "herm2fa,herm2i20" + (",pcmfa,pcmi20,pcmi15,pcmi12" if re and line == NOW else ""), "aging4" + tail, recheck=re)
    for line in (BEST, *NARROW, BIN6, NOW):
        for s in range(3):
            job(line, s, "cmo,rtmp" if re else RRAM, "aging4_rram" + tail, pairs=True, recheck=re)
    if not re:
        for line in (BEST, NARROW[0], BIN6):
            for s in range(3):
                job(line, s, "thr,state,offset,gain_lo,gain_hi,adc", "eval", pairs=True, ev=True)
    for line in (TER6, *OLD):
        for s in range(3):
            job(line, s, "pcmfa,pcmi20,hermfa,hermi20", "aging4" + tail, pairs=True, recheck=re)
PYEOF
wc -l $J; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-24} --gpus 8
