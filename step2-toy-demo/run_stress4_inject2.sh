#!/bin/bash
# 加宽的模型接着加大注入(设计 2026-12-22 14:10 PT 补充),训 4 倍,配方同 abs4x4:
#   训练:TC4W 注入 4% + 读噪声 5%(abs4r5x4)、6%(abs6x4)、6% + 读噪声 5%(abs6r5x4),BR8W 注入 6%(abs6x4),各 3 个种子;
#   评估:和 abs4x4 一样的轴(芯片 100–109、复核 600–619,加不加 2 对器件);
#   abs4x4 的两条线和 abs4r5x4 再补导线电阻、输出头读出、漂移和温度,写 results/stress/{wire,readout2,aging3}/ 和各自的复核目录(芯片同以前)。
# 用法:bash run_stress4_inject2.sh    全部(DRY=1 只生成任务表;可重启)
#       bash run_stress4_inject2.sh train <BR8W|TC4W> <abs4r5|abs6|abs6r5> <种子>   |   more <线名,如 TC4W_s0_abs4x4> <运行目录> <基准>
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
PY=.venv/bin/python I=results/improve T=results/stress/train EV=results/stress/eval RC=results/stress/recheck S=results/stress
if [ $# = 0 ]; then
  LOGS=$S/logs/inject2; mkdir -p $LOGS; J=$LOGS/jobs.txt
  [ -f $J ] || {
    for s in 0 1 2; do for t in "TC4W abs4r5" "TC4W abs6" "BR8W abs6" "TC4W abs6r5"; do echo "bash run_stress4_inject2.sh train $t $s"; done; done
    for s in 0 1 2; do for m in TC4W BR8W; do echo "bash run_stress4_inject2.sh more ${m}_s${s}_abs4x4 $T/${m}_s${s}_abs4_x4_b64 $T/${m}_s${s}_int4"; done; done; } > $J
  wc -l $J; [ -n "$DRY" ] && exit 0
  exec $PY experiments/run_queue.py --jobs $J --logs $LOGS --workers ${WORKERS:-16} --gpus 8
fi
pids=(); ev() { $PY experiments/stress4.py --name $name --run $run --ref $ref "$@" & pids+=($!); }
fin() { rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; [ $rc = 0 ] || exit 1; pids=(); }
more() {                                                       # 三组:导线电阻、输出头读出、漂移和温度,各有报告用和复核芯片
  ev --axes w32co,w64o,w64co,w128co,w256co --out $S/wire
  ev --axes adcm,read_m6,read_m5,wta,treeq,hgain --out $S/readout2
  ev --axes pcmfa,pcmi20,pcmi15,pcmi12,hermf,cmo,cmoz,cmop,rtmp,rtmpb,rtmpx,rtmpr,rtmprb,rtmprx,ptmp,ptmpr,hold --out $S/aging3   # 2026-12-23 06:20 PT 以前这里误写成 state,hold 由 run_stress4_hold.sh 补测
  fin
  ev --axes w64co,w128co,w256co --chips 20 --chip-seed 720 --no-alone --out $S/wire_open_recheck
  ev --axes adcm,read_m6,wta --chips 20 --chip-seed 780 --no-alone --out $S/readout2_recheck
  ev --axes pcmfa,pcmi20,hermf,cmo,rtmp --chips 20 --chip-seed 760 --no-alone --out $S/aging3_recheck
  fin
}
if [ "$1" = more ]; then name=$2 run=$3 ref=$4; more; exit 0; fi
M=$2 t=$3 s=$4
sfx=$([ "$s" = 0 ] || echo "_s$s")
case $M in BR8W) init=$I/binres_src_T8_W${sfx}_c/model.pt ;; TC4W) init=$I/ternres_satc_T4_W${sfx}_c/model.pt ;; *) exit 1 ;; esac
case $t in abs4r5) o="0.04 --noise-read 0.05" ;; abs6) o="0.06" ;; abs6r5) o="0.06 --noise-read 0.05" ;; *) exit 1 ;; esac
ref=$T/${M}_s${s}_int4 run=$T/${M}_s${s}_${t}_x4_b64 name=${M}_s${s}_${t}x4
[ -f $init ] && [ -f $ref/check.json ] || { echo "missing $init or $ref"; exit 1; }
[ -f $run/check.json ] ||
  { $PY experiments/quant4.py qat --name $(basename $run) --init $init --out $T --lr 3e-3 --steps 32000 --eval-every 500 --noise abs --noise-sigma $o &&
    $PY experiments/quant4.py check --runs $run; } || exit 1
ev --axes all,prog,read,thr,state,offset,stuck,gain_lo,gain_hi,adc,adct,pcm,rram1s,rram1d --out $EV
ev --variant pairs2 --axes all,prog,read,stuck,pcm,rram1s,rram1d --out $EV
ev --axes all,prog,read,rram1d --chips 20 --chip-seed 600 --out $RC
ev --variant pairs2 --axes all,prog,read,rram1d --chips 20 --chip-seed 600 --out $RC
fin
[ $t = abs4r5 ] && more
exit 0
