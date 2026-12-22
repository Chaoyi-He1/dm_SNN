#!/bin/bash
# 取一份带 Ruby 的 KLayout 0.28.17,只用来跑 PDK 的 KLayout 规则文件(规则文件是 Ruby 写的;eda/ 里 conda-forge 的 0.30.14 编译时没带 Ruby,跑不了)。
# 用法:bash get_klayout_ruby.sh <目录>      装好后 <目录>/klayout-ruby 可以直接用;已经装好就什么也不做。约 1 GB,删掉目录即卸载。
# 包来自 litex-hub(eda/ 里的 netgen 和 PDK 也是从那里取的),核对 SHA-256;它要的 Qt 5.9.7 和 libgit2 1.6 依赖的 openssl 版本冲突,装不进同一个环境,所以分两个目录放库。
set -e
D=$(mkdir -p "$1" && cd "$1" && pwd)
[ -x "$D/klayout-ruby" ] && "$D/klayout-ruby" -v >/dev/null 2>&1 && exit 0
MM=${MICROMAMBA:-/data/chaoyihe/dm_snn/eda/bin/micromamba}
PKG=klayout-0.28.17_212_gfa14afbbf-20240223_100318_py38.tar.bz2
SHA=b40e9acbd6a30b495b291a9499a3dd40e4602f38e8aa11c22bb986a27dfb370c
export HOME="$D/home" MAMBA_ROOT_PREFIX="$D/root" CONDA_PKGS_DIRS="$D/pkgs"      # 不往 ~/.conda、~/.cache 里写东西
mkdir -p "$HOME" "$D/kl"
curl -sSfL --retry 3 -o "$D/$PKG" "https://conda.anaconda.org/litex-hub/linux-64/$PKG"
echo "$SHA  $D/$PKG" | sha256sum -c --quiet
tar xjf "$D/$PKG" -C "$D/kl"
"$MM" create -y -q -p "$D/rb" --no-rc --override-channels -c conda-forge "ruby=3.2" "libgit2=1.6"
"$MM" create -y -q -p "$D/qt" --no-rc --override-channels -c conda-forge "qt=5.9.7" "python=3.8"
cat > "$D/klayout-ruby" <<EOF
#!/bin/bash
export LD_LIBRARY_PATH=$D/kl/lib:$D/rb/lib:$D/qt/lib
exec $D/kl/bin/klayout "\$@"
EOF
chmod +x "$D/klayout-ruby"
rm -rf "$D/pkgs" "$D/$PKG"
"$D/klayout-ruby" -v
