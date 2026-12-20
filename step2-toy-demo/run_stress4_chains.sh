#!/bin/bash
# 压力测试第二部分的"模型改动":新起点(C 检查点)的链 iscan -> A1 -> bscan -> C(与 run_binres.sh 相同的参数),
# 再做 4000 步、每步 64 句、lr 3e-3 的 4 bit 微调(不注入),作为判据的基准(与 results/quant4 的做法相同)。
#   三值 T=4 的种子 1、2(种子 0 已有);二值 T=8 加宽到 d=256 的种子 0–2;二值 T=15 的种子 0–2(T=15 使嵌入表的计数 0..15 仍是 4 bit)。
cd "$(dirname "$0")" || exit 1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
COMMON="--fq-list 0.5,0.75,0.9 --scale-list 1,1.5,2,2.25,2.5,3,4 --lr 3e-3 --steps 12000"
WIDE="--a0 results/improve/W_a0_d256/model.pt --d 256 --dk 64 --dv 64 --d-ff 512 --heads 4"
OUT=results/stress/train
mkdir -p $OUT/logs
one() { local gpu=$1 cname=$2 ref=$3 merge=$4 T=$5 seed=$6; shift 6
  ( export CUDA_VISIBLE_DEVICES=$gpu
    .venv/bin/python experiments/binary_residual.py chain --name $cname --merge $merge --levels $T $COMMON --seed $seed "$@" \
        > results/improve/${cname}_chain.log 2>&1 &&
    .venv/bin/python experiments/quant4.py qat --name $ref --init results/improve/${cname}_c/model.pt --out $OUT --lr 3e-3 --steps 4000 &&
    .venv/bin/python experiments/quant4.py check --runs $OUT/$ref
  ) > $OUT/logs/$ref.log 2>&1 || echo "FAILED $ref" >> $OUT/logs/FAILED; }
one 0 ternres_satc_T4_s1 TC4_s1_int4 satc 4 1 &
one 1 ternres_satc_T4_s2 TC4_s2_int4 satc 4 2 &
one 2 binres_src_T8_W    BR8W_s0_int4 src 8 0 $WIDE &
one 3 binres_src_T8_W_s1 BR8W_s1_int4 src 8 1 $WIDE &
one 4 binres_src_T8_W_s2 BR8W_s2_int4 src 8 2 $WIDE &
one 5 binres_src_T15     BR15_s0_int4 src 15 0 &
one 6 binres_src_T15_s1  BR15_s1_int4 src 15 1 &
one 7 binres_src_T15_s2  BR15_s2_int4 src 15 2 &
wait
echo "chains finished $(date '+%F %T')" | tee $OUT/logs/CHAINS_DONE
