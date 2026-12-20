#!/bin/bash
# 压力测试第二部分的门槛试验 P0:每步 512 句、1000 步(总句数与 8000 步 × 64 句相同)直接从 C 检查点出发,
# 注入 2% 与不注入,三个种子。用选择专用芯片(种子 200–209)与已有的 8000 步模型比 N1_full,决定后面能不能用每步 512 句。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
Q=results/improve OUT=results/stress/train
run() { local gpu=$1 name=$2 init=$3; shift 3
  ( export CUDA_VISIBLE_DEVICES=$gpu
    .venv/bin/python experiments/quant4.py qat --name "$name" --init $init/model.pt --out $OUT --lr 3e-3 --batch 512 --eval-every 250 "$@" &&
    .venv/bin/python experiments/quant4.py check --runs $OUT/$name &&
    .venv/bin/python experiments/circuit_int4.py --run $OUT/$name --chips 10 --chip-seed 200 --only-configs N1_full --out $OUT/select
  ) > "$OUT/logs/$name.log" 2>&1 || echo "FAILED $name" >> $OUT/logs/FAILED; }
run 0 BR8_s0_abs2_b512x1000 $Q/binres_src_T8_c --steps 1000 --noise abs --noise-sigma 0.02 &
run 1 BR8_s1_abs2_b512x1000 $Q/binres_src_T8_s1_c --steps 1000 --noise abs --noise-sigma 0.02 &
run 2 BR8_s2_abs2_b512x1000 $Q/binres_src_T8_s2_c --steps 1000 --noise abs --noise-sigma 0.02 &
run 3 BR8_s0_none_b512x1000 $Q/binres_src_T8_c --steps 1000 &
run 4 BR8_s1_none_b512x1000 $Q/binres_src_T8_s1_c --steps 1000 &
run 5 BR8_s2_none_b512x1000 $Q/binres_src_T8_s2_c --steps 1000 &
# 已有的 8000 步 × 64 句模型在同一批选择用芯片上的 N1_full(种子 0 的已有,补种子 1、2)
for s in 1 2; do for t in abs2 none; do
  ( CUDA_VISIBLE_DEVICES=$((5 + s)) .venv/bin/python experiments/circuit_int4.py --run results/noise4/BR8_s${s}_${t}_8k --chips 10 \
      --chip-seed 200 --only-configs N1_full --out $OUT/select > $OUT/logs/select_BR8_s${s}_${t}_8k.log 2>&1 ) &
done; done
wait
echo "p0 finished $(date '+%F %T')" | tee $OUT/logs/P0_DONE
