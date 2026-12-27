#!/bin/bash
# 三值加宽注入 6% + 读噪声 5%(TC4W_abs6r5x4)的其他轴,只评估(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-27 的补充):
#   1. 1 对器件:导线电阻、输出头读出、漂移和温度、状态保持,轴和芯片同 run_stress4_inject2.sh more;
#   2. HERMES 算上放大的电路误差、两器件的拟合,2 对器件的 PCM、RRAM 和六条其他轴,同 run_stress4_aging4.sh 里推荐的那条;
#   3. 第三批芯片 1200–1219:HERMES 的两种编程方法,TC4W_abs6r5x4、TC4W_abs6x4、TC4W_abs4r5x4 三条线,写 aging4_third/;
#   4. 同样三条线,HERMES 固定放 7 天、30 天,读噪声逐级加大(两样同时有),芯片 100–109 和 1200–1219,写 aging4/ 和 aging4_third/;
#   都跑完合进 results/stress/ 的各个文件夹,再把带校准的导线按全部电路误差放大重算。
# 每条(或几条)轴一个任务,各写各的临时文件($PARTS,在仓库外),同一个文件只有一个任务写。
# 用法:bash run_stress4_inject4.sh(DRY=1 只生成第一批的任务表;可重启,做完的任务有 .ok 标记)
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
export PARTS=${PARTS:-/data/chaoyihe/dm_snn/run-parts/inject4}
S=results/stress; LOGS=$S/logs/inject4; mkdir -p $LOGS/a $LOGS/b "$PARTS"
A=$LOGS/a/jobs.txt; B=$LOGS/b/jobs.txt
[ -f $A ] || .venv/bin/python - > $A <<'PYEOF' || { rm -f $A; exit 1; }
import json, os
from pathlib import Path
S, PARTS, NEW = Path("results/stress"), os.environ["PARTS"], "TC4W_s{}_abs6r5x4"
jobs = []
def job(cost, line, s, axes, out, chips=(10, 100), pairs=False, alone=False):
    stem = line.format(s)
    r = json.loads((S / "eval" / f"{stem}.json").read_text(encoding="utf-8"))
    jobs.append((cost, f".venv/bin/python experiments/stress4.py --name {stem} --run {r['run']} --ref {r['ref_run']}{' --variant pairs2' if pairs else ''} --axes {axes}"
                       f"{'' if alone else ' --no-alone'} --chips {chips[0]} --chip-seed {chips[1]} --out {PARTS}/{out}/{axes.replace(',', '-')}{'.pairs2' if pairs else ''}"))
for s in range(3):
    # 第一个数是以前同一条轴的用时(分钟),只用来把长的排在前面
    for c, a in ((60, "w256co"), (43, "w128co"), (41, "w64o"), (32, "w64co"), (25, "w32co")):
        job(c, NEW, s, a, "wire", alone=True)
    for c, a in ((45, "w256co"), (42, "w64co"), (31, "w128co")):
        job(c, NEW, s, a, "wire_open_recheck", (20, 720))
    for c, a in ((20, "treeq"), (18, "wta"), (13, "hgain"), (10, "adcm"), (15, "read_m6,read_m5")):
        job(c, NEW, s, a, "readout2", alone=True)
    for c, a in ((14, "wta"), (16, "adcm,read_m6")):
        job(c, NEW, s, a, "readout2_recheck", (20, 780))
    for c, a in ((16, "pcmfa,pcmi20"), (20, "pcmi15,pcmi12,hermf"), (24, "cmo,cmoz,cmop"), (20, "rtmp,hold"), (16, "rtmpb,rtmpx"), (17, "rtmpr,rtmprb,rtmprx"), (9, "ptmp,ptmpr")):
        job(c, NEW, s, a, "aging3", alone=True)
    for c, a in ((19, "pcmfa,pcmi20"), (18, "hermf,cmo"), (10, "rtmp")):
        job(c, NEW, s, a, "aging3_recheck", (20, 760))
    for out, chips, k in (("aging4", (10, 100), 1), ("aging4_recheck", (20, 760), 2)):
        for a in ("hermfa,hermi20", "herm2fa,herm2i20"):
            job(14 * k, NEW, s, a, out, chips)
        for c, a in ((14, "pcmfa,pcmi20"), (18, "hermf,hermfa,hermi20")):
            job(c * k, NEW, s, a, out, chips, pairs=True)
    for c, a in ((13, "cmo,cmoz,cmop"), (13, "rtmp,rtmpb,rtmpx"), (16, "rtmpr,rtmprb,rtmprx"), (7, "ptmp,ptmpr")):
        job(c, NEW, s, a, "aging4_rram", pairs=True)
    job(16, NEW, s, "cmo,rtmp", "aging4_rram_recheck", (20, 760), pairs=True)
    job(18, NEW, s, "thr,state,offset,gain_lo,gain_hi,adc", "eval", pairs=True)
    for line in (NEW, "TC4W_s{}_abs6x4", "TC4W_s{}_abs4r5x4"):
        job(16, line, s, "hermfa", "aging4_third", (20, 1200), pairs=True)
        job(15, line, s, "herm2fa", "aging4_third", (20, 1200))
        for k, (out, chips) in enumerate((("aging4", (10, 100)), ("aging4_third", (20, 1200))), 1):
            job(7 * k, line, s, "hermr7,hermr30", out, chips, pairs=True)
            job(7 * k, line, s, "herm2r7,herm2r30", out, chips)
outs = [j.split("--out ")[1] + j.split("--name ")[1].split()[0] for _, j in jobs]
assert len(set(outs)) == len(outs), "有两个任务写同一个文件"
print("\n".join(j for _, j in sorted(jobs, key=lambda x: -x[0])))
PYEOF
wc -l $A; [ -n "$DRY" ] && exit 0
.venv/bin/python experiments/run_queue.py --jobs $A --logs $LOGS/a --workers ${WORKERS:-24} --gpus 8
[ "$(ls $LOGS/a/*.ok 2>/dev/null | wc -l)" = "$(wc -l < $A)" ] || { echo "第一批没有全部跑完"; exit 1; }
for d in wire wire_open_recheck readout2 readout2_recheck aging3 aging3_recheck aging4 aging4_recheck aging4_rram aging4_rram_recheck eval aging4_third; do
  .venv/bin/python experiments/stress4_merge.py --parts "$PARTS/$d" --out $S/$d || exit 1
done
[ -f $B ] || .venv/bin/python - > $B <<'PYEOF' || { rm -f $B; exit 1; }
from experiments.stress4_tables import axis_values, limit, load
from experiments.stress4_wire_amp import KINDS
logs, sets, axes = KINDS["inject2"]
name = "TC4W_abs6r5x4"
for tag, folder, _ in sets:
    R = load(folder)
    for a, _ in axes:
        v = [x for x in axis_values(a) if f"{a}={x}" in R[name][0]["rows"]]
        if v:
            lim, complete, _ = limit(R[name], a)
            assert complete, a
            i = -1 if lim is None else v.index(lim)
            pts = ",".join(f"{a}={x}" for x in v[max(i - 1, 0):i + 2])
            for s in range(3):
                print(f".venv/bin/python experiments/diag/wire_noise.py --eval {folder} --scale all --lines {name} --seeds {s} --points {pts} --out {logs}/amp_{tag}_{name}_{a}_s{s}.json")
PYEOF
wc -l $B
.venv/bin/python experiments/run_queue.py --jobs $B --logs $LOGS/b --workers ${WORKERS:-16} --gpus 8
[ "$(ls $LOGS/b/*.ok 2>/dev/null | wc -l)" = "$(wc -l < $B)" ] || { echo "第二批没有全部跑完"; exit 1; }
.venv/bin/python experiments/stress4_wire_amp.py --kind inject2 > $LOGS/b/amp.log
