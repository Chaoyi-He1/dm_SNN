#!/bin/bash
# 参数 4 bit 的正式运行(设计稿 docs/superpowers/specs/2026-12-15-weight-4bit-design.md):13 个起点 × {int4, 浮点对照},
# 另加浮点 A0 的同步数续训和一个差分对 16 级的消融;之后用 int4.pt 复核,再做整句背对率评估。8 张卡,每张 3 到 4 个运行。
# 启动: tmux -L claude-snn-quant4 new-session -d -s formal ./run_quant4.sh      进度: tail -qn1 results/quant4/logs/*.log
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
PY=.venv/bin/python; OUT=results/quant4; I=results/improve; LR=3e-3; STEPS=4000; NGPU=8
mkdir -p $OUT/logs $OUT/beam
INITS=(BR8_s0=$I/binres_src_T8_c BR8_s1=$I/binres_src_T8_s1_c BR8_s2=$I/binres_src_T8_s2_c
       BR4_s0=$I/binres_src_T4_c BR4_s1=$I/binres_src_T4_s1_c BR4_s2=$I/binres_src_T4_s2_c
       TC4_s0=$I/ternres_satc_T4_c
       T4_s0=$I/T4_c T4_s1=$I/T4_c_s1 T4_s2=$I/T4_c_s2
       T2_s0=$I/T2_c T2_s1=$I/T2_c_s1 T2_s2=$I/T2_c_s2)
n=0
qat() { local name=$1 init=$2; shift 2
  CUDA_VISIBLE_DEVICES=$((n % NGPU)) $PY experiments/quant4.py qat --name "$name" --init "$init" --out $OUT --lr $LR --steps $STEPS "$@" > "$OUT/logs/$name.log" 2>&1 &
  n=$((n + 1)); }
for kv in "${INITS[@]}"; do
  qat "${kv%%=*}_int4" "${kv#*=}/model.pt"
  qat "${kv%%=*}_float" "${kv#*=}/model.pt" --float-control
done
qat A0_float results/ckpt/a0.pt --float-control --seed 0
qat BR8_s0_pair16 $I/binres_src_T8_c/model.pt --qmax 15
wait
echo "training finished $(date '+%F %T')" > $OUT/logs/status.txt

# 只用 4 bit 整数码重建,逐 token 复核
n=0
for kv in "${INITS[@]}"; do
  CUDA_VISIBLE_DEVICES=$((n % NGPU)) $PY experiments/quant4.py check --runs "$OUT/${kv%%=*}_int4" > "$OUT/logs/${kv%%=*}_check.log" 2>&1 &
  n=$((n + 1))
done
wait

# 整句背对率:贪心与 K=4,不按长度归一化。每张卡一份清单
declare -a LIST
add() { LIST[$((n % NGPU))]+="${LIST[$((n % NGPU))]:+,}$1=$2"; n=$((n + 1)); }
n=0
for kv in "${INITS[@]}"; do l=${kv%%=*}
  add "${l}_start" "${kv#*=}/model.pt"; add "${l}_int4" "$OUT/${l}_int4/model.pt"; add "${l}_float" "$OUT/${l}_float/model.pt"
done
add A0_start results/ckpt/a0.pt; add A0_float $OUT/A0_float/model.pt; add BR8_s0_pair16 $OUT/BR8_s0_pair16/model.pt
for g in $(seq 0 $((NGPU - 1))); do
  CUDA_VISIBLE_DEVICES=$g $PY experiments/beam_eval.py --models "${LIST[$g]}" --beams 1,4 --alphas 0 --save "$OUT/beam/part$g.json" > "$OUT/logs/beam$g.log" 2>&1 &
done
wait
echo "all finished $(date '+%F %T')" >> $OUT/logs/status.txt
touch $OUT/logs/DONE
