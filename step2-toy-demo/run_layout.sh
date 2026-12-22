#!/bin/bash
# 突触单元的版图和从版图量出来的线电阻(设计 docs/superpowers/specs/2026-12-22-cell-layout-design.md)。只用 CPU,最多约 24 个线程,约 8 分钟。
# 用法:bash run_layout.sh        结果写 results/layout/,中间文件写 $LAYOUT_WORK(默认 /tmp/snn_layout_<用户>,可删)
# 要有:eda/ 里的工具(activate)、step2-toy-demo/.venv。第一次会往中间目录下载约 800 MB 的 KLayout(带 Ruby,跑 PDK 的 KLayout 规则文件);
# 下载不了就跳过这一项,其余照跑。已经有带 Ruby 的 klayout 时可以用 KLAYOUT_RUBY=<路径> 指定。
cd "$(dirname "$0")" || exit 1
source /data/chaoyihe/dm_snn/eda/activate || exit 1
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
WORK=${LAYOUT_WORK:-/tmp/snn_layout_$USER}; mkdir -p "$WORK" results/layout
if [ -z "$KLAYOUT_RUBY" ]; then
  bash experiments/layout/get_klayout_ruby.sh "$WORK/klayout-ruby" > "$WORK/klayout-ruby.log" 2>&1 && KLAYOUT_RUBY=$WORK/klayout-ruby/klayout-ruby \
    || echo "带 Ruby 的 KLayout 没装上(见 $WORK/klayout-ruby.log),跳过 PDK 的 KLayout 规则文件"
fi
set -o pipefail
.venv/bin/python experiments/layout/run_all.py --work "$WORK" --out results/layout --klayout-ruby "$KLAYOUT_RUBY" 2>&1 | tee results/layout/run.log
