# 检查点清单

这些是 PyTorch `state_dict`(`torch.save(model.state_dict())`),2026-11-15 及以前的用 torch 2.14 保存,"参数 4 bit 量化(2026-12-15)"一节起用 torch 2.15.0+cu132(版本记在同目录的 `result.json`)。路径相对于本目录 `step2-toy-demo/results/`。其余检查点(转换扫描的中间运行等)在 2026-11-14 补入,列在"2026-11-14 补入的其余检查点"一节。

加载:脉冲模型的类型、每 token 最多几个脉冲(levels)、模型尺寸和 leak 都由同目录的 `result.json` 决定,用现成的装载函数即可:

```python
# 在 step2-toy-demo 下
import sys, torch; sys.path.insert(0, '.'); sys.path.insert(0, 'experiments')
from beam_eval import load_model
from toy_demo.data import load_slice
sl = load_slice('data/tinystories-slice')
model, cfg, info = load_model('results/improve/T2_c/model.pt', sl, torch.device('cpu'))
print(info)            # {'kind': 'spiking', 'leak': 0.9, 'levels': 2, ...}
print(model.generate(sl.ids[0][:5], 40))
```

`ckpt/a0.pt` 没有 `result.json`,按文件名识别为浮点模型。数字含义见 `improve/README.md`。

三值残差检查点(`improve/ternres_*`)走同一个 `beam_eval.load_model`,`info['kind']` 是 `ternres`(另带 `info['merge']`:sat 或 and)。

| 文件 | 模型 | 说明 | 大小 | sha256 |
|---|---|---|---|---|
| `ckpt/a0.pt` | 浮点 A0 | 原宽度 d=128,116 万参数,token 准确率 0.842 | 4.4 MiB | `dababbfe97fa5e92` |
| `improve/W_a0_d256/model.pt` | 浮点 A0,加宽 | d=256,297 万参数,0.840 | 11.3 MiB | `9d848a9d0a5bdb56` |
| `conversion-sweep/CL2_l1_lif225_lr3e3_12k/model.pt` | 原来的 C | T=1,A1 12k → C 12k,0.752 | 4.4 MiB | `ea2b0710bbb3b1bf` |
| `improve/T2_a1/model.pt` | T=2 A1,种子 0 | T=2,token 准确率 0.832,demo 5/5 | 4.4 MiB | `2425499734833472` |
| `improve/T2_c/model.pt` | T=2 C,种子 0 | T=2,token 准确率 0.825,demo 5/5 | 4.4 MiB | `fc1bbaf5f9a8b296` |
| `improve/T2_a1_s1/model.pt` | T=2 A1,种子 1 | T=2,token 准确率 0.816,demo 5/5 | 4.4 MiB | `62a12d1ae99d2dad` |
| `improve/T2_c_s1/model.pt` | T=2 C,种子 1 | T=2,token 准确率 0.825,demo 5/5 | 4.4 MiB | `7e8170038df44803` |
| `improve/T2_a1_s2/model.pt` | T=2 A1,种子 2 | T=2,token 准确率 0.828,demo 5/5 | 4.4 MiB | `ec6dd5666b53160a` |
| `improve/T2_c_s2/model.pt` | T=2 C,种子 2 | T=2,token 准确率 0.830,demo 5/5 | 4.4 MiB | `2f0f9dc4438b98c9` |
| `improve/T4_a1/model.pt` | T=4 A1,种子 0 | T=4,token 准确率 0.833,demo 5/5 | 4.4 MiB | `90d93b8e62b8fa1d` |
| `improve/T4_c/model.pt` | T=4 C,种子 0 | T=4,token 准确率 0.832,demo 5/5 | 4.4 MiB | `68d59a7cff5e14de` |
| `improve/T4_a1_s1/model.pt` | T=4 A1,种子 1 | T=4,token 准确率 0.833,demo 5/5 | 4.4 MiB | `c619434dca65f217` |
| `improve/T4_c_s1/model.pt` | T=4 C,种子 1 | T=4,token 准确率 0.835,demo 5/5 | 4.4 MiB | `66da46e2061547a3` |
| `improve/T4_a1_s2/model.pt` | T=4 A1,种子 2 | T=4,token 准确率 0.835,demo 5/5 | 4.4 MiB | `8ed7d0cafc70c741` |
| `improve/T4_c_s2/model.pt` | T=4 C,种子 2 | T=4,token 准确率 0.836,demo 5/5 | 4.4 MiB | `85da7f5fc2dc3166` |
| `improve/T8_c/model.pt` | T=8 C | T=8,token 准确率 0.836,demo 5/5 | 4.4 MiB | `460bd782b446943d` |
| `improve/W_c/model.pt` | 加宽 d=256,T=1 C | T=1,token 准确率 0.801,demo 3/5 | 11.3 MiB | `c50e3e5dc9bbc4e0` |
| `improve/WT4_c/model.pt` | 加宽 d=256,T=4 C | T=4,token 准确率 0.836,demo 5/5 | 11.3 MiB | `036aa569684c02d8` |
| `improve/LT_cont12k_fromCL2/model.pt` | 训练更久:在原来的 C 上续训 | T=1,token 准确率 0.757,demo 5/5 | 4.4 MiB | `f25454cd60420bbd` |
| `improve/LT_c24k_fromL1/model.pt` | 训练更久:A1 12k → C 24k | T=1,token 准确率 0.778,demo 5/5 | 4.4 MiB | `a86988bc042227f5` |
| `improve/LT_c24k_from24k/model.pt` | 训练更久:A1 24k → C 24k | T=1,token 准确率 0.764,demo 3/5 | 4.4 MiB | `998ac8db5a5dd33a` |
| `improve/ternres_sat_T1_a1/model.pt` | 三值残差 sat T=1 A1,种子 0 | sat 规则,T=1,token 准确率 0.568,demo 1/5 | 4.4 MiB | `c4a6935417516c62` |
| `improve/ternres_sat_T1_c/model.pt` | 三值残差 sat T=1 C,种子 0 | sat 规则,T=1,token 准确率 0.625,demo 0/5 | 4.4 MiB | `01974845635b6fa7` |
| `improve/ternres_and_T1_a1/model.pt` | 三值残差 and T=1 A1,种子 0 | and 规则,T=1,token 准确率 0.451,demo 0/5 | 4.4 MiB | `9607a573317bd4fe` |
| `improve/ternres_and_T1_c/model.pt` | 三值残差 and T=1 C,种子 0 | and 规则,T=1,token 准确率 0.429,demo 0/5 | 4.4 MiB | `47ae1edc57690442` |
| `improve/ternres_sat_T2_a1/model.pt` | 三值残差 sat T=2 A1,种子 0 | sat 规则,T=2,token 准确率 0.804,demo 5/5 | 4.4 MiB | `45cf93006434834d` |
| `improve/ternres_sat_T2_c/model.pt` | 三值残差 sat T=2 C,种子 0 | sat 规则,T=2,token 准确率 0.811,demo 5/5 | 4.4 MiB | `1f2e7bfcff0ecef1` |
| `improve/ternres_and_T2_a1/model.pt` | 三值残差 and T=2 A1,种子 0 | and 规则,T=2,token 准确率 0.788,demo 3/5 | 4.4 MiB | `a988950de9a855b8` |
| `improve/ternres_and_T2_c/model.pt` | 三值残差 and T=2 C,种子 0 | and 规则,T=2,token 准确率 0.769,demo 5/5 | 4.4 MiB | `b346ef2a21c1c1c6` |
| `improve/ternres_sat_T2_s1_a1/model.pt` | 三值残差 sat T=2 A1,种子 1 | sat 规则,T=2,token 准确率 0.818,demo 5/5 | 4.4 MiB | `072460bb73e8154b` |
| `improve/ternres_sat_T2_s1_c/model.pt` | 三值残差 sat T=2 C,种子 1 | sat 规则,T=2,token 准确率 0.814,demo 5/5 | 4.4 MiB | `693b029842aac6bc` |
| `improve/ternres_sat_T2_s2_a1/model.pt` | 三值残差 sat T=2 A1,种子 2 | sat 规则,T=2,token 准确率 0.810,demo 5/5 | 4.4 MiB | `ea19a22f192186e5` |
| `improve/ternres_sat_T2_s2_c/model.pt` | 三值残差 sat T=2 C,种子 2 | sat 规则,T=2,token 准确率 0.805,demo 5/5 | 4.4 MiB | `003991daccd97612` |
| `improve/ternres_sat_T1_s1_a1/model.pt` | 三值残差 sat T=1 A1,种子 1 | sat 规则,T=1,token 准确率 0.566,demo 0/5 | 4.4 MiB | `da50c86891bc3ee7` |
| `improve/ternres_sat_T1_s1_c/model.pt` | 三值残差 sat T=1 C,种子 1 | sat 规则,T=1,token 准确率 0.624,demo 0/5 | 4.4 MiB | `f873f416a8813133` |
| `improve/ternres_sat_T1_s2_a1/model.pt` | 三值残差 sat T=1 A1,种子 2 | sat 规则,T=1,token 准确率 0.566,demo 0/5 | 4.4 MiB | `29d5e66af0fa7945` |
| `improve/ternres_sat_T1_s2_c/model.pt` | 三值残差 sat T=1 C,种子 2 | sat 规则,T=1,token 准确率 0.626,demo 0/5 | 4.4 MiB | `9f492efd3ba56c8f` |

合计 37 个文件,184.4 MiB(前面各方向的 21 个 113.6 MiB,三值残差的 16 个 70.8 MiB)。sha256 只列前 16 位。

## 2026-11-14 补入的其余检查点

按“GitHub 保持完整”的要求,下面这些此前不进版本库的检查点也入库了(转换扫描与诊断的中间运行、各改进方向的 A1、默认配置首跑的 A1 / C)。格式同上;有 `result.json` 的走 `beam_eval.load_model`,没有的按“加载”一列。`conversion-sweep/_smoke/`(冒烟测试)与 `tiny/` 仍不进。

| 文件 | 模型 | 说明 | 加载 | 大小 | sha256 |
|---|---|---|---|---|---|
| `ckpt/a1.pt` | A1(leak 0),T=1,9 月 24 日默认配置首跑 | token 准确率 0.511 | `load_model`(按文件名识别) | 4.4 MiB | `785381c2fa9bd928` |
| `ckpt/c.pt` | C(leak 0.9),T=1,9 月 24 日默认配置首跑 | token 准确率 0.407 | `load_model`(按文件名识别) | 4.4 MiB | `96c87fe36343461f` |
| `conversion-sweep/C1_base4k/model.pt` | C(leak 0.9),T=1 | token 准确率 0.516,demo 0/5 | `load_model` | 4.4 MiB | `67dbf27cc629596a` |
| `conversion-sweep/C2_thr15/model.pt` | C(leak 0.9),T=1 | token 准确率 0.540,demo 0/5 | `load_model` | 4.4 MiB | `9e8c3a6829f366cb` |
| `conversion-sweep/C3_anneal1000/model.pt` | C(leak 0.9),T=1 | token 准确率 0.539,demo 0/5 | `load_model` | 4.4 MiB | `83b7b401ec6fae93` |
| `conversion-sweep/C4_lr3e3/model.pt` | C(leak 0.9),T=1 | token 准确率 0.637,demo 0/5 | `load_model` | 4.4 MiB | `11f941f8850f26a1` |
| `conversion-sweep/C6_lif25/model.pt` | C(leak 0.9),T=1 | token 准确率 0.549,demo 0/5 | `load_model` | 4.4 MiB | `6b1672e0405b7562` |
| `conversion-sweep/C7_lif25_lr3e3/model.pt` | C(leak 0.9),T=1 | token 准确率 0.663,demo 1/5 | `load_model` | 4.4 MiB | `95a1504630520db7` |
| `conversion-sweep/CF1_pk4w_lif225_lr3e3/model.pt` | C(leak 0.9),T=1 | token 准确率 0.649,demo 0/5 | `load_model` | 4.4 MiB | `71bca1dd11fc8d98` |
| `conversion-sweep/CF2_pk4w_lif225_lr5e3_w300/model.pt` | C(leak 0.9),T=1 | token 准确率 0.639,demo 0/5 | `load_model` | 4.4 MiB | `77ba5bf285a0111c` |
| `conversion-sweep/CF3_s1_lif225_lr3e3/model.pt` | C(leak 0.9),T=1 | token 准确率 0.653,demo 0/5 | `load_model` | 4.4 MiB | `852c735fb51b03e1` |
| `conversion-sweep/CF4_pk4w_lif225_lr3e3_anneal1000/model.pt` | C(leak 0.9),T=1 | token 准确率 0.624,demo 0/5 | `load_model` | 4.4 MiB | `491f85a3ee7615f8` |
| `conversion-sweep/CL1_l1_lif225_lr3e3/model.pt` | C(leak 0.9),T=1 | token 准确率 0.682,demo 1/5 | `load_model` | 4.4 MiB | `6b8e011f5beec706` |
| `conversion-sweep/L1_fq50_12k/model.pt` | A1(leak 0),T=1 | token 准确率 0.740,demo 1/5 | `load_model` | 4.4 MiB | `b300001b2d9fba16` |
| `conversion-sweep/L2_fq50_lr5e3_w300_12k/model.pt` | A1(leak 0),T=1 | token 准确率 0.746,demo 1/5 | `load_model` | 4.4 MiB | `c39ab02e1919ed0f` |
| `conversion-sweep/PK3_dense/model.pt` | A1(leak 0),T=1 | token 准确率 0.671,demo 1/5 | `load_model` | 4.4 MiB | `b290a44a40899ee7` |
| `conversion-sweep/PK4_kinds/model.pt` | A1(leak 0),T=1 | token 准确率 0.671,demo 2/5 | `load_model` | 4.4 MiB | `8922b2e634e83fba` |
| `conversion-sweep/PK4_lr5e3_w300/model.pt` | A1(leak 0),T=1 | token 准确率 0.701,demo 0/5 | `load_model` | 4.4 MiB | `4b99b2d78169a340` |
| `conversion-sweep/R1_base6k/model.pt` | A1(leak 0),T=1 | token 准确率 0.659,demo 0/5 | `load_model` | 4.4 MiB | `5049542c6336d35a` |
| `conversion-sweep/R2_fq50/model.pt` | A1(leak 0),T=1 | token 准确率 0.677,demo 0/5 | `load_model` | 4.4 MiB | `6707e1595f4184e7` |
| `conversion-sweep/R3_lr1e3/model.pt` | A1(leak 0),T=1 | token 准确率 0.538,demo 0/5 | `load_model` | 4.4 MiB | `08cfd6ccbe8428b2` |
| `conversion-sweep/R4_kd/model.pt` | A1(leak 0),T=1 | token 准确率 0.637,demo 1/5 | `load_model` | 4.4 MiB | `5e0556c623c023ae` |
| `conversion-sweep/S1_fq50_lr5e3_w300/model.pt` | A1(leak 0),T=1 | token 准确率 0.698,demo 1/5 | `load_model` | 4.4 MiB | `f79d23481e9aa295` |
| `conversion-sweep/S2_fq50_kd03_T1/model.pt` | A1(leak 0),T=1 | token 准确率 0.676,demo 2/5 | `load_model` | 4.4 MiB | `b8625a03f6d8582c` |
| `conversion-sweep/S3_fq50_w300/model.pt` | A1(leak 0),T=1 | token 准确率 0.674,demo 1/5 | `load_model` | 4.4 MiB | `be626b8da2894611` |
| `conversion-sweep/S4_fq40/model.pt` | A1(leak 0),T=1 | token 准确率 0.678,demo 1/5 | `load_model` | 4.4 MiB | `644572fbd60fdbd4` |
| `conversion-sweep/S5_fq60/model.pt` | A1(leak 0),T=1 | token 准确率 0.670,demo 0/5 | `load_model` | 4.4 MiB | `2e1df25637a48efa` |
| `conversion-sweep/S6_fq75_lr5e3/model.pt` | A1(leak 0),T=1 | token 准确率 0.677,demo 1/5 | `load_model` | 4.4 MiB | `f6f5584569a861a6` |
| `conversion-sweep/diag/b-recalibration/base_c/model.pt` | C(leak 0.9),T=1 | token 准确率 0.272,demo 0/5 | `load_model` | 4.4 MiB | `9f1be78cffe7ef7a` |
| `conversion-sweep/diag/b-recalibration/base_c_anneal150/model.pt` | C(leak 0.9),T=1 | token 准确率 0.233,demo 0/5 | `load_model` | 4.4 MiB | `641245becf608e64` |
| `conversion-sweep/diag/b-recalibration/init_lif2.pt` | B 再标定诊断用的 C 初始化,T=1 | 见 `conversion-sweep/README.md` 的 B 再标定 | `SpikingLM` 默认配置 + `load_state_dict` | 4.4 MiB | `7dd27204004f649d` |
| `conversion-sweep/diag/b-recalibration/init_uni15.pt` | B 再标定诊断用的 C 初始化,T=1 | 见 `conversion-sweep/README.md` 的 B 再标定 | `SpikingLM` 默认配置 + `load_state_dict` | 4.4 MiB | `fd9ae00a5b85bc48` |
| `conversion-sweep/diag/b-recalibration/lif2_c/model.pt` | C(leak 0.9),T=1 | token 准确率 0.338,demo 0/5 | `load_model` | 4.4 MiB | `ed1e879009ad0d5a` |
| `conversion-sweep/diag/b-recalibration/lif2_c_anneal150/model.pt` | C(leak 0.9),T=1 | token 准确率 0.287,demo 0/5 | `load_model` | 4.4 MiB | `7728cd362bc9a7a1` |
| `conversion-sweep/diag/b-recalibration/uni15_c/model.pt` | C(leak 0.9),T=1 | token 准确率 0.314,demo 0/5 | `load_model` | 4.4 MiB | `9c91d2c794ddd75e` |
| `conversion-sweep/diag/b-recalibration/uni15_c_anneal150/model.pt` | C(leak 0.9),T=1 | token 准确率 0.273,demo 0/5 | `load_model` | 4.4 MiB | `de79ad29e727fbc0` |
| `conversion-sweep/diag/fq-scan/fq050_plain/model.pt` | A1(leak 0),T=1 | token 准确率 0.348,demo 0/5 | `load_model` | 4.4 MiB | `9c7d32c27a480b38` |
| `conversion-sweep/diag/fq-scan/fq050_refit/model.pt` | A1(leak 0),T=1 | token 准确率 0.283,demo 0/5 | `load_model` | 4.4 MiB | `409d7ffbaaaade77` |
| `conversion-sweep/diag/fq-scan/fq060_plain/model.pt` | A1(leak 0),T=1 | token 准确率 0.340,demo 0/5 | `load_model` | 4.4 MiB | `e7dd46f68b198eed` |
| `conversion-sweep/diag/fq-scan/fq075_plain/model.pt` | A1(leak 0),T=1 | token 准确率 0.330,demo 0/5 | `load_model` | 4.4 MiB | `9e244ea1e84251e4` |
| `conversion-sweep/diag/fq-scan/fq075_refit/model.pt` | A1(leak 0),T=1 | token 准确率 0.245,demo 0/5 | `load_model` | 4.4 MiB | `2fdb88a2af2543d2` |
| `improve/LT_a1_24k/model.pt` | A1(leak 0),T=1 | token 准确率 0.782,demo 2/5 | `load_model` | 4.4 MiB | `cd3013251f0b4b49` |
| `improve/T4mem_a1/model.pt` | A1(leak 0),T=4(只在 mem) | token 准确率 0.776,demo 2/5 | `load_model` | 4.4 MiB | `034a0d9f3e5fdd4c` |
| `improve/T4mem_c/model.pt` | C(leak 0.9),T=4(只在 mem) | token 准确率 0.783,demo 3/5 | `load_model` | 4.4 MiB | `5b6ad27e7b5d1178` |
| `improve/T8_a1/model.pt` | A1(leak 0),T=8 | token 准确率 0.836,demo 5/5 | `load_model` | 4.4 MiB | `cbacfe2027abceff` |
| `improve/WT4_a1/model.pt` | A1(leak 0),T=4,d=256 | token 准确率 0.835,demo 5/5 | `load_model` | 11.3 MiB | `ba8c8f4ff79081aa` |
| `improve/W_a1/model.pt` | A1(leak 0),T=1,d=256 | token 准确率 0.831,demo 5/5 | `load_model` | 11.3 MiB | `24305826c590698c` |

本节 47 个文件,221.7 MiB。

## 二值残差流与对照(2026-11-15)

二值(0/1)残差流实验(`improve/README.md` 的“二值残差流”一节、设计稿 `docs/superpowers/specs/2026-11-14-binary-residual-design.md`)的全部检查点,含三值对照(sat T=4;satc = 三值 + 精确梯度合并)。二值模型走 `beam_eval.load_model`,`info['kind']` 是 `binres`(`merge` 为 sr / src / xor);satc 对照是 `ternres` + `merge='satc'`,装载成 `TernaryClampResidualLM`。队列脚本在每条链结束时已把它们提交进版本库,这里补清单。

| 文件 | 模型 | 说明 | 大小 | sha256 |
|---|---|---|---|---|
| `improve/binres_sr_T1_a1/model.pt` | 二值残差,sr,T=1,A1(leak 0) | token 准确率 0.096,demo 0/5 | 4.4 MiB | `5b52576915eb01f8` |
| `improve/binres_sr_T1_c/model.pt` | 二值残差,sr,T=1,C(leak 0.9) | token 准确率 0.264,demo 0/5 | 4.4 MiB | `54d937579de9795d` |
| `improve/binres_sr_T2_a1/model.pt` | 二值残差,sr,T=2,A1(leak 0) | token 准确率 0.666,demo 0/5 | 4.4 MiB | `0efff81853b2273e` |
| `improve/binres_sr_T2_c/model.pt` | 二值残差,sr,T=2,C(leak 0.9) | token 准确率 0.668,demo 0/5 | 4.4 MiB | `1fb41a78e0070dd7` |
| `improve/binres_sr_T4_a1/model.pt` | 二值残差,sr,T=4,A1(leak 0) | token 准确率 0.827,demo 5/5 | 4.4 MiB | `503f93c9f680b4d9` |
| `improve/binres_sr_T4_c/model.pt` | 二值残差,sr,T=4,C(leak 0.9) | token 准确率 0.816,demo 5/5 | 4.4 MiB | `e7ea28af4e823d81` |
| `improve/binres_sr_T8_a1/model.pt` | 二值残差,sr,T=8,A1(leak 0) | token 准确率 0.839,demo 5/5 | 4.4 MiB | `b6a9085255655968` |
| `improve/binres_sr_T8_c/model.pt` | 二值残差,sr,T=8,C(leak 0.9) | token 准确率 0.828,demo 5/5 | 4.4 MiB | `1c770d45e07fc622` |
| `improve/binres_src_T1_W_a1/model.pt` | 二值残差,src,T=1,d=256,A1(leak 0) | token 准确率 0.679,demo 0/5 | 11.3 MiB | `7c8ad1ca3832eeb1` |
| `improve/binres_src_T1_W_c/model.pt` | 二值残差,src,T=1,d=256,C(leak 0.9) | token 准确率 0.492,demo 0/5 | 11.3 MiB | `d6313a0c9b5fa8b0` |
| `improve/binres_src_T1_a1/model.pt` | 二值残差,src,T=1,A1(leak 0) | token 准确率 0.490,demo 0/5 | 4.4 MiB | `e843c48c20ee61dd` |
| `improve/binres_src_T1_c/model.pt` | 二值残差,src,T=1,C(leak 0.9) | token 准确率 0.500,demo 0/5 | 4.4 MiB | `f374fb9c927e34ac` |
| `improve/binres_src_T2_W_a1/model.pt` | 二值残差,src,T=2,d=256,A1(leak 0) | token 准确率 0.833,demo 5/5 | 11.3 MiB | `31716847bf3a4fda` |
| `improve/binres_src_T2_W_c/model.pt` | 二值残差,src,T=2,d=256,C(leak 0.9) | token 准确率 0.817,demo 5/5 | 11.3 MiB | `0ff68ce22d3d021a` |
| `improve/binres_src_T2_a1/model.pt` | 二值残差,src,T=2,A1(leak 0) | token 准确率 0.715,demo 0/5 | 4.4 MiB | `53227af2410f9fe5` |
| `improve/binres_src_T2_c/model.pt` | 二值残差,src,T=2,C(leak 0.9) | token 准确率 0.713,demo 1/5 | 4.4 MiB | `ce5837c107b9f64a` |
| `improve/binres_src_T2_s1_a1/model.pt` | 二值残差,src,T=2,种子 1,A1(leak 0) | token 准确率 0.717,demo 1/5 | 4.4 MiB | `89c0c87264b01588` |
| `improve/binres_src_T2_s1_c/model.pt` | 二值残差,src,T=2,种子 1,C(leak 0.9) | token 准确率 0.714,demo 2/5 | 4.4 MiB | `96c4fd27659fea24` |
| `improve/binres_src_T2_s2_a1/model.pt` | 二值残差,src,T=2,种子 2,A1(leak 0) | token 准确率 0.720,demo 1/5 | 4.4 MiB | `72f05b65e54ab074` |
| `improve/binres_src_T2_s2_c/model.pt` | 二值残差,src,T=2,种子 2,C(leak 0.9) | token 准确率 0.714,demo 1/5 | 4.4 MiB | `a90cc48ddf28aed5` |
| `improve/binres_src_T4_W_a1/model.pt` | 二值残差,src,T=4,d=256,A1(leak 0) | token 准确率 0.834,demo 5/5 | 11.3 MiB | `48372e9f6569a028` |
| `improve/binres_src_T4_W_c/model.pt` | 二值残差,src,T=4,d=256,C(leak 0.9) | token 准确率 0.828,demo 5/5 | 11.3 MiB | `cf0b371d0a8816b0` |
| `improve/binres_src_T4_a1/model.pt` | 二值残差,src,T=4,A1(leak 0) | token 准确率 0.831,demo 5/5 | 4.4 MiB | `902f780a3068aa8f` |
| `improve/binres_src_T4_c/model.pt` | 二值残差,src,T=4,C(leak 0.9) | token 准确率 0.813,demo 5/5 | 4.4 MiB | `9b7e78b0c2ebd74f` |
| `improve/binres_src_T4_s1_a1/model.pt` | 二值残差,src,T=4,种子 1,A1(leak 0) | token 准确率 0.831,demo 5/5 | 4.4 MiB | `6cfe4cfca57d91e8` |
| `improve/binres_src_T4_s1_c/model.pt` | 二值残差,src,T=4,种子 1,C(leak 0.9) | token 准确率 0.820,demo 5/5 | 4.4 MiB | `82b130d0319a046d` |
| `improve/binres_src_T4_s2_a1/model.pt` | 二值残差,src,T=4,种子 2,A1(leak 0) | token 准确率 0.827,demo 5/5 | 4.4 MiB | `e0b68beaa238964e` |
| `improve/binres_src_T4_s2_c/model.pt` | 二值残差,src,T=4,种子 2,C(leak 0.9) | token 准确率 0.821,demo 5/5 | 4.4 MiB | `f2b27c63e7030012` |
| `improve/binres_src_T8_a1/model.pt` | 二值残差,src,T=8,A1(leak 0) | token 准确率 0.835,demo 5/5 | 4.4 MiB | `9b4c62f5af23d460` |
| `improve/binres_src_T8_c/model.pt` | 二值残差,src,T=8,C(leak 0.9) | token 准确率 0.830,demo 5/5 | 4.4 MiB | `0059f75319a463d6` |
| `improve/binres_src_T8_s1_a1/model.pt` | 二值残差,src,T=8,种子 1,A1(leak 0) | token 准确率 0.838,demo 5/5 | 4.4 MiB | `d277398563a795c6` |
| `improve/binres_src_T8_s1_c/model.pt` | 二值残差,src,T=8,种子 1,C(leak 0.9) | token 准确率 0.835,demo 5/5 | 4.4 MiB | `9e23d36fcb49e37c` |
| `improve/binres_src_T8_s2_a1/model.pt` | 二值残差,src,T=8,种子 2,A1(leak 0) | token 准确率 0.830,demo 5/5 | 4.4 MiB | `7bfd8b095ebb7df5` |
| `improve/binres_src_T8_s2_c/model.pt` | 二值残差,src,T=8,种子 2,C(leak 0.9) | token 准确率 0.835,demo 5/5 | 4.4 MiB | `fccd4b437e5bd9ca` |
| `improve/binres_xor_T1_a1/model.pt` | 二值残差,xor,T=1,A1(leak 0) | token 准确率 0.557,demo 0/5 | 4.4 MiB | `43dab3f2565e3404` |
| `improve/binres_xor_T1_c/model.pt` | 二值残差,xor,T=1,C(leak 0.9) | token 准确率 0.533,demo 0/5 | 4.4 MiB | `12ceac86e657177d` |
| `improve/binres_xor_T2_a1/model.pt` | 二值残差,xor,T=2,A1(leak 0) | token 准确率 0.727,demo 3/5 | 4.4 MiB | `aed0b2ee2320b089` |
| `improve/binres_xor_T2_c/model.pt` | 二值残差,xor,T=2,C(leak 0.9) | token 准确率 0.699,demo 1/5 | 4.4 MiB | `496209498a057d55` |
| `improve/binres_xor_T4_a1/model.pt` | 二值残差,xor,T=4,A1(leak 0) | token 准确率 0.800,demo 1/5 | 4.4 MiB | `af5dbd99743b3953` |
| `improve/binres_xor_T4_c/model.pt` | 二值残差,xor,T=4,C(leak 0.9) | token 准确率 0.814,demo 5/5 | 4.4 MiB | `f29e1e609e404fd0` |
| `improve/binres_xor_T8_a1/model.pt` | 二值残差,xor,T=8,A1(leak 0) | token 准确率 0.812,demo 5/5 | 4.4 MiB | `6c773c6ef9532dd6` |
| `improve/binres_xor_T8_c/model.pt` | 二值残差,xor,T=8,C(leak 0.9) | token 准确率 0.832,demo 5/5 | 4.4 MiB | `be8fc50c4f65e4b4` |
| `improve/ternres_sat_T4_a1/model.pt` | 三值残差,sat,T=4,A1(leak 0) | token 准确率 0.832,demo 5/5 | 4.4 MiB | `7f146987ee921e92` |
| `improve/ternres_sat_T4_c/model.pt` | 三值残差,sat,T=4,C(leak 0.9) | token 准确率 0.826,demo 5/5 | 4.4 MiB | `b9c63d437dcd1109` |
| `improve/ternres_satc_T1_a1/model.pt` | 三值残差,satc,T=1,A1(leak 0) | token 准确率 0.661,demo 0/5 | 4.4 MiB | `a52b52f7d62614b1` |
| `improve/ternres_satc_T1_c/model.pt` | 三值残差,satc,T=1,C(leak 0.9) | token 准确率 0.702,demo 0/5 | 4.4 MiB | `9b37b278b7a669c1` |
| `improve/ternres_satc_T2_a1/model.pt` | 三值残差,satc,T=2,A1(leak 0) | token 准确率 0.815,demo 5/5 | 4.4 MiB | `d0ba7dc96f8c79ba` |
| `improve/ternres_satc_T2_c/model.pt` | 三值残差,satc,T=2,C(leak 0.9) | token 准确率 0.816,demo 5/5 | 4.4 MiB | `4e7106d36d7ce489` |
| `improve/ternres_satc_T4_a1/model.pt` | 三值残差,satc,T=4,A1(leak 0) | token 准确率 0.831,demo 5/5 | 4.4 MiB | `44be7a476568bc64` |
| `improve/ternres_satc_T4_c/model.pt` | 三值残差,satc,T=4,C(leak 0.9) | token 准确率 0.830,demo 5/5 | 4.4 MiB | `b6e6c76dda3f929e` |

本节 50 个文件,262.6 MiB。

## 参数 4 bit 量化(2026-12-15)

`quant4/README.md` 的全部检查点。`model.pt` 走 `beam_eval.load_model`(4 bit 运行里存的是量化后的值);`int4.pt` 是打包的 4 bit 整数码,用 `toy_demo.weight_quant.load_codes` 装进同结构的模型。

| 文件 | 说明 | 大小 | sha256 |
|---|---|---|---|
| `quant4/A0_float/model.pt` | 浮点对照,起点 `ckpt/a0.pt`,token 准确率 0.8455,demo 5/5 | 4.42 MiB | `1d3078ddba51ddb3` |
| `quant4/BR4_s0_float/model.pt` | 浮点对照,起点 `improve/binres_src_T4_c/model.pt`,token 准确率 0.8331,demo 5/5 | 4.42 MiB | `c6e275f009da006a` |
| `quant4/BR4_s0_int4/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T4_c/model.pt`,token 准确率 0.8247,demo 4/5 | 0.56 MiB | `97568e586f168686` |
| `quant4/BR4_s0_int4/model.pt` | 4 bit,起点 `improve/binres_src_T4_c/model.pt`,token 准确率 0.8247,demo 4/5 | 4.42 MiB | `dc8bcc14ad60141d` |
| `quant4/BR4_s1_float/model.pt` | 浮点对照,起点 `improve/binres_src_T4_s1_c/model.pt`,token 准确率 0.8335,demo 5/5 | 4.42 MiB | `958fbe3157dfb2cb` |
| `quant4/BR4_s1_int4/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T4_s1_c/model.pt`,token 准确率 0.8270,demo 4/5 | 0.56 MiB | `3cab961d12798db2` |
| `quant4/BR4_s1_int4/model.pt` | 4 bit,起点 `improve/binres_src_T4_s1_c/model.pt`,token 准确率 0.8270,demo 4/5 | 4.42 MiB | `6b12519f2df52c02` |
| `quant4/BR4_s2_float/model.pt` | 浮点对照,起点 `improve/binres_src_T4_s2_c/model.pt`,token 准确率 0.8332,demo 3/5 | 4.42 MiB | `0c9f7cdcf2b181dc` |
| `quant4/BR4_s2_int4/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T4_s2_c/model.pt`,token 准确率 0.8276,demo 3/5 | 0.56 MiB | `25b0c410c3273a1a` |
| `quant4/BR4_s2_int4/model.pt` | 4 bit,起点 `improve/binres_src_T4_s2_c/model.pt`,token 准确率 0.8276,demo 3/5 | 4.42 MiB | `4bc9927c34a27135` |
| `quant4/BR8_s0_float/model.pt` | 浮点对照,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8433,demo 5/5 | 4.42 MiB | `f49991a4cc90cbfb` |
| `quant4/BR8_s0_int4/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8425,demo 5/5 | 0.56 MiB | `0d25b3b53d3ddc52` |
| `quant4/BR8_s0_int4/model.pt` | 4 bit,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8425,demo 5/5 | 4.42 MiB | `6542713b9129b040` |
| `quant4/BR8_s0_pair16/model.pt` | 差分对 16 级,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8430,demo 5/5 | 4.42 MiB | `ac8fe617065426a6` |
| `quant4/BR8_s1_float/model.pt` | 浮点对照,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8436,demo 5/5 | 4.42 MiB | `766bb899dfe367f2` |
| `quant4/BR8_s1_int4/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8415,demo 5/5 | 0.56 MiB | `70ebd9b14b543b2b` |
| `quant4/BR8_s1_int4/model.pt` | 4 bit,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8415,demo 5/5 | 4.42 MiB | `a50f50838d83b094` |
| `quant4/BR8_s2_float/model.pt` | 浮点对照,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8439,demo 5/5 | 4.42 MiB | `317d59d206cc95ac` |
| `quant4/BR8_s2_int4/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8424,demo 5/5 | 0.56 MiB | `452f391ce70d884c` |
| `quant4/BR8_s2_int4/model.pt` | 4 bit,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8424,demo 5/5 | 4.42 MiB | `74386ff7797aeb56` |
| `quant4/T2_s0_float/model.pt` | 浮点对照,起点 `improve/T2_c/model.pt`,token 准确率 0.8368,demo 5/5 | 4.42 MiB | `f974d301cc58953c` |
| `quant4/T2_s0_int4/int4.pt` | 4 bit(整数码),起点 `improve/T2_c/model.pt`,token 准确率 0.8297,demo 4/5 | 0.56 MiB | `412689cea4de447e` |
| `quant4/T2_s0_int4/model.pt` | 4 bit,起点 `improve/T2_c/model.pt`,token 准确率 0.8297,demo 4/5 | 4.42 MiB | `9b624fec6e5cf15b` |
| `quant4/T2_s1_float/model.pt` | 浮点对照,起点 `improve/T2_c_s1/model.pt`,token 准确率 0.8371,demo 5/5 | 4.42 MiB | `1bb77a6478fd053d` |
| `quant4/T2_s1_int4/int4.pt` | 4 bit(整数码),起点 `improve/T2_c_s1/model.pt`,token 准确率 0.8277,demo 4/5 | 0.56 MiB | `1b673e4f1f7eaf6d` |
| `quant4/T2_s1_int4/model.pt` | 4 bit,起点 `improve/T2_c_s1/model.pt`,token 准确率 0.8277,demo 4/5 | 4.42 MiB | `b609c84041a1e503` |
| `quant4/T2_s2_float/model.pt` | 浮点对照,起点 `improve/T2_c_s2/model.pt`,token 准确率 0.8370,demo 4/5 | 4.42 MiB | `76ca3d6112889434` |
| `quant4/T2_s2_int4/int4.pt` | 4 bit(整数码),起点 `improve/T2_c_s2/model.pt`,token 准确率 0.8269,demo 5/5 | 0.56 MiB | `435cb8a69e712edb` |
| `quant4/T2_s2_int4/model.pt` | 4 bit,起点 `improve/T2_c_s2/model.pt`,token 准确率 0.8269,demo 5/5 | 4.42 MiB | `b43dd3ef8fc104c5` |
| `quant4/T4_s0_float/model.pt` | 浮点对照,起点 `improve/T4_c/model.pt`,token 准确率 0.8434,demo 5/5 | 4.42 MiB | `f25eca91ba987a46` |
| `quant4/T4_s0_int4/int4.pt` | 4 bit(整数码),起点 `improve/T4_c/model.pt`,token 准确率 0.8402,demo 5/5 | 0.56 MiB | `22897fde7759ccad` |
| `quant4/T4_s0_int4/model.pt` | 4 bit,起点 `improve/T4_c/model.pt`,token 准确率 0.8402,demo 5/5 | 4.42 MiB | `e3496f8ae4bc1d66` |
| `quant4/T4_s1_float/model.pt` | 浮点对照,起点 `improve/T4_c_s1/model.pt`,token 准确率 0.8435,demo 5/5 | 4.42 MiB | `ee9d2f1c21e2c587` |
| `quant4/T4_s1_int4/int4.pt` | 4 bit(整数码),起点 `improve/T4_c_s1/model.pt`,token 准确率 0.8413,demo 5/5 | 0.56 MiB | `4721dc5d98999f04` |
| `quant4/T4_s1_int4/model.pt` | 4 bit,起点 `improve/T4_c_s1/model.pt`,token 准确率 0.8413,demo 5/5 | 4.42 MiB | `19d22427581ac4f8` |
| `quant4/T4_s2_float/model.pt` | 浮点对照,起点 `improve/T4_c_s2/model.pt`,token 准确率 0.8440,demo 5/5 | 4.42 MiB | `331a5a0b2e719b8b` |
| `quant4/T4_s2_int4/int4.pt` | 4 bit(整数码),起点 `improve/T4_c_s2/model.pt`,token 准确率 0.8407,demo 5/5 | 0.56 MiB | `98183162d733d816` |
| `quant4/T4_s2_int4/model.pt` | 4 bit,起点 `improve/T4_c_s2/model.pt`,token 准确率 0.8407,demo 5/5 | 4.42 MiB | `7d9779b55dafa19b` |
| `quant4/TC4_s0_float/model.pt` | 浮点对照,起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8417,demo 5/5 | 4.42 MiB | `5c8a0fedcd541e7b` |
| `quant4/TC4_s0_int4/int4.pt` | 4 bit(整数码),起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8414,demo 5/5 | 0.56 MiB | `6b9a440391fed1cd` |
| `quant4/TC4_s0_int4/model.pt` | 4 bit,起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8414,demo 5/5 | 4.42 MiB | `2dcaf20beff12ce6` |
| `quant4/pilot/float_lr1e-3/model.pt` | 浮点对照,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8432,demo 5/5 | 4.42 MiB | `e6f5db07a31aae9d` |
| `quant4/pilot/float_lr3e-3/model.pt` | 浮点对照,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8433,demo 5/5 | 4.42 MiB | `f49991a4cc90cbfb` |
| `quant4/pilot/float_lr3e-4/model.pt` | 浮点对照,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8430,demo 5/5 | 4.42 MiB | `71411a1b40006c55` |
| `quant4/pilot/int4_lr1e-3/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8424,demo 5/5 | 0.56 MiB | `39689d2b36befac3` |
| `quant4/pilot/int4_lr1e-3/model.pt` | 4 bit,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8424,demo 5/5 | 4.42 MiB | `5495778fd15d1757` |
| `quant4/pilot/int4_lr1e-3_floatthr/int4.pt` | 4 bit,阈值不量化(整数码),起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8417,demo 5/5 | 0.56 MiB | `765b01682b1facec` |
| `quant4/pilot/int4_lr1e-3_floatthr/model.pt` | 4 bit,阈值不量化,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8417,demo 5/5 | 4.42 MiB | `52009f3611786c63` |
| `quant4/pilot/int4_lr3e-3/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8429,demo 5/5 | 0.56 MiB | `290184b11501fbe3` |
| `quant4/pilot/int4_lr3e-3/model.pt` | 4 bit,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8429,demo 5/5 | 4.42 MiB | `bb3a92fd57c5e54c` |
| `quant4/pilot/int4_lr3e-4/int4.pt` | 4 bit(整数码),起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8418,demo 5/5 | 0.56 MiB | `9eefd8f06c273fe0` |
| `quant4/pilot/int4_lr3e-4/model.pt` | 4 bit,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8418,demo 5/5 | 4.42 MiB | `069e23b0d8687620` |

本节 52 个文件,164.3 MiB。

## 带器件误差的 4 bit 微调(2026-12-16)

`noise4/README.md` 的全部检查点。格式同上一节。

| 文件 | 说明 | 大小 | sha256 |
|---|---|---|---|
| `noise4/BR8_s0_abs2_8k/int4.pt` | 4 bit(整数码),8000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8423 | 0.56 MiB | `824ce7a9009dd457` |
| `noise4/BR8_s0_abs2_8k/model.pt` | 4 bit,8000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8423 | 4.42 MiB | `5fc5d0d40ad22a49` |
| `noise4/BR8_s0_abs3_8k/int4.pt` | 4 bit(整数码),8000 步,注入 abs × 0.03,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8419 | 0.56 MiB | `0b838c045cf7bead` |
| `noise4/BR8_s0_abs3_8k/model.pt` | 4 bit,8000 步,注入 abs × 0.03,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8419 | 4.42 MiB | `c4b8e4b48572302f` |
| `noise4/BR8_s0_pcm_8k/int4.pt` | 4 bit(整数码),8000 步,注入 pcm × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8428 | 0.56 MiB | `096202bd4e8b2ff9` |
| `noise4/BR8_s0_pcm_8k/model.pt` | 4 bit,8000 步,注入 pcm × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8428 | 4.42 MiB | `a98b15d18288a2f0` |
| `noise4/BR8_s0_rram1s_8k/int4.pt` | 4 bit(整数码),8000 步,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8425 | 0.56 MiB | `66f2d7f9bcfe3010` |
| `noise4/BR8_s0_rram1s_8k/model.pt` | 4 bit,8000 步,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8425 | 4.42 MiB | `274008e578fcbf49` |
| `noise4/BR8_s1_abs2/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8424 | 0.56 MiB | `ed76c751f203ba5c` |
| `noise4/BR8_s1_abs2/model.pt` | 4 bit,4000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8424 | 4.42 MiB | `d4f41e9c70f00930` |
| `noise4/BR8_s1_abs2_8k/int4.pt` | 4 bit(整数码),8000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8431 | 0.56 MiB | `36d43a42a4f1af65` |
| `noise4/BR8_s1_abs2_8k/model.pt` | 4 bit,8000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8431 | 4.42 MiB | `c733074e865bd59f` |
| `noise4/BR8_s1_abs3_8k/int4.pt` | 4 bit(整数码),8000 步,注入 abs × 0.03,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8416 | 0.56 MiB | `6cd3053df4307530` |
| `noise4/BR8_s1_abs3_8k/model.pt` | 4 bit,8000 步,注入 abs × 0.03,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8416 | 4.42 MiB | `1d2f6343d825eb7b` |
| `noise4/BR8_s1_none_8k/int4.pt` | 4 bit(整数码),8000 步,不注入,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8436 | 0.56 MiB | `6268077c78ec883e` |
| `noise4/BR8_s1_none_8k/model.pt` | 4 bit,8000 步,不注入,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8436 | 4.42 MiB | `da126bde005328f9` |
| `noise4/BR8_s1_rram1s_8k/int4.pt` | 4 bit(整数码),8000 步,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8427 | 0.56 MiB | `53cd73d6a7adbbde` |
| `noise4/BR8_s1_rram1s_8k/model.pt` | 4 bit,8000 步,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8427 | 4.42 MiB | `ced7005b7514da87` |
| `noise4/BR8_s2_abs2/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8419 | 0.56 MiB | `528e15422f4f1ae4` |
| `noise4/BR8_s2_abs2/model.pt` | 4 bit,4000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8419 | 4.42 MiB | `354a702f23f34767` |
| `noise4/BR8_s2_abs2_8k/int4.pt` | 4 bit(整数码),8000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8432 | 0.56 MiB | `b136f9afb225bfd3` |
| `noise4/BR8_s2_abs2_8k/model.pt` | 4 bit,8000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8432 | 4.42 MiB | `53742dd6b1ce2be4` |
| `noise4/BR8_s2_abs3_8k/int4.pt` | 4 bit(整数码),8000 步,注入 abs × 0.03,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8406 | 0.56 MiB | `dd805e11c0bcd71d` |
| `noise4/BR8_s2_abs3_8k/model.pt` | 4 bit,8000 步,注入 abs × 0.03,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8406 | 4.42 MiB | `a992019699a82a65` |
| `noise4/BR8_s2_none_8k/int4.pt` | 4 bit(整数码),8000 步,不注入,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8422 | 0.56 MiB | `bf07f6ce49465e41` |
| `noise4/BR8_s2_none_8k/model.pt` | 4 bit,8000 步,不注入,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8422 | 4.42 MiB | `6daba596d6e97b99` |
| `noise4/BR8_s2_rram1s_8k/int4.pt` | 4 bit(整数码),8000 步,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8427 | 0.56 MiB | `828cc7af51fb4462` |
| `noise4/BR8_s2_rram1s_8k/model.pt` | 4 bit,8000 步,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8427 | 4.42 MiB | `fd11aaea8fdcf03a` |
| `noise4/T4_s0_abs2/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.02,起点 `improve/T4_c/model.pt`,token 准确率 0.8396 | 0.56 MiB | `c862d2b178bb77df` |
| `noise4/T4_s0_abs2/model.pt` | 4 bit,4000 步,注入 abs × 0.02,起点 `improve/T4_c/model.pt`,token 准确率 0.8396 | 4.42 MiB | `7199a7f7e31c07d3` |
| `noise4/T4_s1_abs2/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.02,起点 `improve/T4_c_s1/model.pt`,token 准确率 0.8396 | 0.56 MiB | `73d84fefa4d2aede` |
| `noise4/T4_s1_abs2/model.pt` | 4 bit,4000 步,注入 abs × 0.02,起点 `improve/T4_c_s1/model.pt`,token 准确率 0.8396 | 4.42 MiB | `26f2bcfc91835f2c` |
| `noise4/T4_s2_abs2/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.02,起点 `improve/T4_c_s2/model.pt`,token 准确率 0.8310 | 0.56 MiB | `35451bd0558d6ddc` |
| `noise4/T4_s2_abs2/model.pt` | 4 bit,4000 步,注入 abs × 0.02,起点 `improve/T4_c_s2/model.pt`,token 准确率 0.8310 | 4.42 MiB | `4dbe240c409f121e` |
| `noise4/TC4_s0_abs2/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.02,起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8403 | 0.56 MiB | `3f3aa9e675fd45d1` |
| `noise4/TC4_s0_abs2/model.pt` | 4 bit,4000 步,注入 abs × 0.02,起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8403 | 4.42 MiB | `108426963a3923f2` |
| `noise4/pilot/abs2/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8421 | 0.56 MiB | `f8268b794436851a` |
| `noise4/pilot/abs2/model.pt` | 4 bit,4000 步,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8421 | 4.42 MiB | `b1397aa2abd6187d` |
| `noise4/pilot/abs3/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.03,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8398 | 0.56 MiB | `eea210d37ecce212` |
| `noise4/pilot/abs3/model.pt` | 4 bit,4000 步,注入 abs × 0.03,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8398 | 4.42 MiB | `235b1676fe3c6f4e` |
| `noise4/pilot/abs4/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.04,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8387 | 0.56 MiB | `6049e3d71cbbab90` |
| `noise4/pilot/abs4/model.pt` | 4 bit,4000 步,注入 abs × 0.04,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8387 | 4.42 MiB | `4c4599af2b29ade1` |
| `noise4/pilot/abs4_8k/int4.pt` | 4 bit(整数码),8000 步,注入 abs × 0.04,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8409 | 0.56 MiB | `dee1a49ca3e25b96` |
| `noise4/pilot/abs4_8k/model.pt` | 4 bit,8000 步,注入 abs × 0.04,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8409 | 4.42 MiB | `4b0e73e8cb274b33` |
| `noise4/pilot/abs6/int4.pt` | 4 bit(整数码),4000 步,注入 abs × 0.06,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8286 | 0.56 MiB | `dadba9955bfc8238` |
| `noise4/pilot/abs6/model.pt` | 4 bit,4000 步,注入 abs × 0.06,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8286 | 4.42 MiB | `d9a29409f9561424` |
| `noise4/pilot/none_8k/int4.pt` | 4 bit(整数码),8000 步,不注入,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8413 | 0.56 MiB | `7e643a1ccb5e8c2b` |
| `noise4/pilot/none_8k/model.pt` | 4 bit,8000 步,不注入,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8413 | 4.42 MiB | `e10a150e8a15c969` |
| `noise4/pilot/pcm/int4.pt` | 4 bit(整数码),4000 步,注入 pcm × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8406 | 0.56 MiB | `3f97a07b733b18d1` |
| `noise4/pilot/pcm/model.pt` | 4 bit,4000 步,注入 pcm × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8406 | 4.42 MiB | `c46bb07d6108e89c` |
| `noise4/pilot/rram1s/int4.pt` | 4 bit(整数码),4000 步,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8411 | 0.56 MiB | `7f28f40df61344a1` |
| `noise4/pilot/rram1s/model.pt` | 4 bit,4000 步,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8411 | 4.42 MiB | `ec1d25cfc7288691` |

本节 52 个文件,129.5 MiB。

## 硬件误差压力测试(2026-12-18)

`stress/README.md` 新产生的检查点(它也用到前面 quant4 一节的基准和 noise4 一节的 8000 步模型):训练改动(二值 T=8 的 2 倍、4 倍训练和门槛试验 P0 的每步 512 句)、新模型(加宽 d=256、二值 T=15、三值 T=4)的起点链(`improve/` 下;三值只有种子 1、2)、4000 步不注入的基准(三值只有种子 1、2)和 4 倍训练(三个种子)。4 bit 运行的格式同上两节;起点链的 `model.pt` 走 `beam_eval.load_model`,加宽的模型要 `result.json` 里的尺寸(已存)。

| 文件 | 说明 | 大小 | sha256 |
|---|---|---|---|
| `improve/binres_src_T15_a1/model.pt` | 二值残差,src,T=15,A1(leak 0),种子 0,起点链(run_stress4_chains.sh),token 准确率 0.8387,demo 5/5 | 4.42 MiB | `97649b942c50192f` |
| `improve/binres_src_T15_c/model.pt` | 二值残差,src,T=15,C(leak 0.9),种子 0,起点链(run_stress4_chains.sh),token 准确率 0.8361,demo 5/5 | 4.42 MiB | `7ca9fb0ba6fd4831` |
| `improve/binres_src_T15_s1_a1/model.pt` | 二值残差,src,T=15,A1(leak 0),种子 1,起点链(run_stress4_chains.sh),token 准确率 0.8386,demo 5/5 | 4.42 MiB | `ba03e633679ef9b6` |
| `improve/binres_src_T15_s1_c/model.pt` | 二值残差,src,T=15,C(leak 0.9),种子 1,起点链(run_stress4_chains.sh),token 准确率 0.8349,demo 5/5 | 4.42 MiB | `791a1055aedce687` |
| `improve/binres_src_T15_s2_a1/model.pt` | 二值残差,src,T=15,A1(leak 0),种子 2,起点链(run_stress4_chains.sh),token 准确率 0.8380,demo 5/5 | 4.42 MiB | `ecb3348f864ebadc` |
| `improve/binres_src_T15_s2_c/model.pt` | 二值残差,src,T=15,C(leak 0.9),种子 2,起点链(run_stress4_chains.sh),token 准确率 0.8374,demo 5/5 | 4.42 MiB | `3cc0da102bc29d4b` |
| `improve/binres_src_T8_W_a1/model.pt` | 二值残差,src,T=8,d=256,A1(leak 0),种子 0,起点链(run_stress4_chains.sh),token 准确率 0.8375,demo 5/5 | 11.33 MiB | `4df7301291e9f223` |
| `improve/binres_src_T8_W_c/model.pt` | 二值残差,src,T=8,d=256,C(leak 0.9),种子 0,起点链(run_stress4_chains.sh),token 准确率 0.8368,demo 5/5 | 11.33 MiB | `cdd7dc85851c5056` |
| `improve/binres_src_T8_W_s1_a1/model.pt` | 二值残差,src,T=8,d=256,A1(leak 0),种子 1,起点链(run_stress4_chains.sh),token 准确率 0.8370,demo 5/5 | 11.33 MiB | `94c423f9845ba5f7` |
| `improve/binres_src_T8_W_s1_c/model.pt` | 二值残差,src,T=8,d=256,C(leak 0.9),种子 1,起点链(run_stress4_chains.sh),token 准确率 0.8360,demo 5/5 | 11.33 MiB | `902b6f5784494174` |
| `improve/binres_src_T8_W_s2_a1/model.pt` | 二值残差,src,T=8,d=256,A1(leak 0),种子 2,起点链(run_stress4_chains.sh),token 准确率 0.8335,demo 5/5 | 11.33 MiB | `8a647e15af6628a4` |
| `improve/binres_src_T8_W_s2_c/model.pt` | 二值残差,src,T=8,d=256,C(leak 0.9),种子 2,起点链(run_stress4_chains.sh),token 准确率 0.8341,demo 5/5 | 11.33 MiB | `895e4cc4c8c9065d` |
| `improve/ternres_satc_T4_s1_a1/model.pt` | 三值残差,satc,T=4,A1(leak 0),种子 1,起点链(run_stress4_chains.sh),token 准确率 0.8275,demo 5/5 | 4.42 MiB | `86bef349269a60ee` |
| `improve/ternres_satc_T4_s1_c/model.pt` | 三值残差,satc,T=4,C(leak 0.9),种子 1,起点链(run_stress4_chains.sh),token 准确率 0.8322,demo 5/5 | 4.42 MiB | `2a689ad06073e46c` |
| `improve/ternres_satc_T4_s2_a1/model.pt` | 三值残差,satc,T=4,A1(leak 0),种子 2,起点链(run_stress4_chains.sh),token 准确率 0.8309,demo 5/5 | 4.42 MiB | `b099e68490c153a5` |
| `improve/ternres_satc_T4_s2_c/model.pt` | 三值残差,satc,T=4,C(leak 0.9),种子 2,起点链(run_stress4_chains.sh),token 准确率 0.8278,demo 5/5 | 4.42 MiB | `50bca1d9f931b5cd` |
| `stress/train/BR15_s0_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=15,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T15_c/model.pt`,token 准确率 0.8445 | 0.56 MiB | `df23961774783247` |
| `stress/train/BR15_s0_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=15,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T15_c/model.pt`,token 准确率 0.8445 | 4.42 MiB | `82fbf1ea23c7a2d3` |
| `stress/train/BR15_s0_int4/int4.pt` | 4 bit(整数码),二值残差,src,T=15,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T15_c/model.pt`,token 准确率 0.8432 | 0.56 MiB | `5c9eabd1d1897e7c` |
| `stress/train/BR15_s0_int4/model.pt` | 4 bit,二值残差,src,T=15,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T15_c/model.pt`,token 准确率 0.8432 | 4.42 MiB | `0178d813b54246f5` |
| `stress/train/BR15_s1_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=15,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T15_s1_c/model.pt`,token 准确率 0.8447 | 0.56 MiB | `9034bd60eb4ad7f1` |
| `stress/train/BR15_s1_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=15,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T15_s1_c/model.pt`,token 准确率 0.8447 | 4.42 MiB | `28179ae89eba768a` |
| `stress/train/BR15_s1_int4/int4.pt` | 4 bit(整数码),二值残差,src,T=15,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T15_s1_c/model.pt`,token 准确率 0.8441 | 0.56 MiB | `82266d015e7f7564` |
| `stress/train/BR15_s1_int4/model.pt` | 4 bit,二值残差,src,T=15,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T15_s1_c/model.pt`,token 准确率 0.8441 | 4.42 MiB | `ca0597b70c156550` |
| `stress/train/BR15_s2_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=15,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T15_s2_c/model.pt`,token 准确率 0.8447 | 0.56 MiB | `22a2c23d31d53cf1` |
| `stress/train/BR15_s2_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=15,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T15_s2_c/model.pt`,token 准确率 0.8447 | 4.42 MiB | `20a7bcfb6c1e5214` |
| `stress/train/BR15_s2_int4/int4.pt` | 4 bit(整数码),二值残差,src,T=15,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T15_s2_c/model.pt`,token 准确率 0.8432 | 0.56 MiB | `5d8692e5a05b5484` |
| `stress/train/BR15_s2_int4/model.pt` | 4 bit,二值残差,src,T=15,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T15_s2_c/model.pt`,token 准确率 0.8432 | 4.42 MiB | `a6fc0d29bc9ec0fc` |
| `stress/train/BR8W_s0_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8447 | 1.42 MiB | `c55bd009385faf3f` |
| `stress/train/BR8W_s0_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8447 | 11.33 MiB | `39a73b35c21aa387` |
| `stress/train/BR8W_s0_int4/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8447 | 1.42 MiB | `107ab494093a2165` |
| `stress/train/BR8W_s0_int4/model.pt` | 4 bit,二值残差,src,T=8,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8447 | 11.33 MiB | `2daf6e6b3e334fb2` |
| `stress/train/BR8W_s1_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8452 | 1.42 MiB | `af67df8ea6f2edbd` |
| `stress/train/BR8W_s1_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8452 | 11.33 MiB | `1f9a0b9cab42d52d` |
| `stress/train/BR8W_s1_int4/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8442 | 1.42 MiB | `ab0b1861f9b24c35` |
| `stress/train/BR8W_s1_int4/model.pt` | 4 bit,二值残差,src,T=8,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8442 | 11.33 MiB | `a757a48f58be48cb` |
| `stress/train/BR8W_s2_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8451 | 1.42 MiB | `41b7040d72df3f46` |
| `stress/train/BR8W_s2_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8451 | 11.33 MiB | `e83019afb031d9fa` |
| `stress/train/BR8W_s2_int4/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8446 | 1.42 MiB | `45d255b360f69153` |
| `stress/train/BR8W_s2_int4/model.pt` | 4 bit,二值残差,src,T=8,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8446 | 11.33 MiB | `53f131c12ebf6c3d` |
| `stress/train/BR8_s0_abs2_b512x1000/int4.pt` | 4 bit(整数码),二值残差,src,T=8,1000 步 × 每步 512 句,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8414 | 0.56 MiB | `db3be38309ed82bc` |
| `stress/train/BR8_s0_abs2_b512x1000/model.pt` | 4 bit,二值残差,src,T=8,1000 步 × 每步 512 句,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8414 | 4.42 MiB | `55b5047c9fd20146` |
| `stress/train/BR8_s0_abs2_x2_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,16000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8433 | 0.56 MiB | `c671a7904a9ab1bb` |
| `stress/train/BR8_s0_abs2_x2_b64/model.pt` | 4 bit,二值残差,src,T=8,16000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8433 | 4.42 MiB | `4388ad44fbf02aae` |
| `stress/train/BR8_s0_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8436 | 0.56 MiB | `0c24536d814ab9ea` |
| `stress/train/BR8_s0_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8436 | 4.42 MiB | `df199dd30312248b` |
| `stress/train/BR8_s0_abs3_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8425 | 0.56 MiB | `279b8a585be43513` |
| `stress/train/BR8_s0_abs3_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8425 | 4.42 MiB | `1df8b3b2bd3dddf8` |
| `stress/train/BR8_s0_abs4_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8432 | 0.56 MiB | `e4b64009a838d96d` |
| `stress/train/BR8_s0_abs4_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8432 | 4.42 MiB | `dea5f81264390ef2` |
| `stress/train/BR8_s0_none_b512x1000/int4.pt` | 4 bit(整数码),二值残差,src,T=8,1000 步 × 每步 512 句,不注入,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8427 | 0.56 MiB | `646a70a3847cbc6b` |
| `stress/train/BR8_s0_none_b512x1000/model.pt` | 4 bit,二值残差,src,T=8,1000 步 × 每步 512 句,不注入,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8427 | 4.42 MiB | `7ca511ad3c2b8fa6` |
| `stress/train/BR8_s0_none_x2_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,16000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8436 | 0.56 MiB | `8fbfa85bcedcedf4` |
| `stress/train/BR8_s0_none_x2_b64/model.pt` | 4 bit,二值残差,src,T=8,16000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8436 | 4.42 MiB | `12d9ce44cd918b3f` |
| `stress/train/BR8_s0_none_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8439 | 0.56 MiB | `879e45765eb8a7cf` |
| `stress/train/BR8_s0_none_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8439 | 4.42 MiB | `b229fa6ccc67df93` |
| `stress/train/BR8_s0_rram1s_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8434 | 0.56 MiB | `607815b46353fd24` |
| `stress/train/BR8_s0_rram1s_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_c/model.pt`,token 准确率 0.8434 | 4.42 MiB | `b8694cf41d87b520` |
| `stress/train/BR8_s1_abs2_b512x1000/int4.pt` | 4 bit(整数码),二值残差,src,T=8,1000 步 × 每步 512 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8413 | 0.56 MiB | `ae25b1e63ca0bed3` |
| `stress/train/BR8_s1_abs2_b512x1000/model.pt` | 4 bit,二值残差,src,T=8,1000 步 × 每步 512 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8413 | 4.42 MiB | `93050627061965dc` |
| `stress/train/BR8_s1_abs2_x2_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,16000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8437 | 0.56 MiB | `cf1f06b6826e9440` |
| `stress/train/BR8_s1_abs2_x2_b64/model.pt` | 4 bit,二值残差,src,T=8,16000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8437 | 4.42 MiB | `87a617ff47f0897a` |
| `stress/train/BR8_s1_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8436 | 0.56 MiB | `d6d6bd3c9f95e5d2` |
| `stress/train/BR8_s1_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8436 | 4.42 MiB | `1179a91afc6b3fe9` |
| `stress/train/BR8_s1_abs3_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8438 | 0.56 MiB | `b2863b5d9b262afc` |
| `stress/train/BR8_s1_abs3_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8438 | 4.42 MiB | `f748fc290ea9c5cb` |
| `stress/train/BR8_s1_abs4_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8430 | 0.56 MiB | `a77fef0f4d471c2e` |
| `stress/train/BR8_s1_abs4_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8430 | 4.42 MiB | `47edc0abe1c87c29` |
| `stress/train/BR8_s1_none_b512x1000/int4.pt` | 4 bit(整数码),二值残差,src,T=8,1000 步 × 每步 512 句,不注入,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8417 | 0.56 MiB | `16eab2f09c105818` |
| `stress/train/BR8_s1_none_b512x1000/model.pt` | 4 bit,二值残差,src,T=8,1000 步 × 每步 512 句,不注入,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8417 | 4.42 MiB | `3431b8a8f8cf58af` |
| `stress/train/BR8_s1_none_x2_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,16000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8441 | 0.56 MiB | `f233c41fca760324` |
| `stress/train/BR8_s1_none_x2_b64/model.pt` | 4 bit,二值残差,src,T=8,16000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8441 | 4.42 MiB | `32eedbc2cda0ec45` |
| `stress/train/BR8_s1_none_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8442 | 0.56 MiB | `61956f513b62e443` |
| `stress/train/BR8_s1_none_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8442 | 4.42 MiB | `fef9feed8f4b6764` |
| `stress/train/BR8_s1_rram1s_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8437 | 0.56 MiB | `8d40cfb5162bfbb5` |
| `stress/train/BR8_s1_rram1s_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_s1_c/model.pt`,token 准确率 0.8437 | 4.42 MiB | `31a6b58fa69c9d7a` |
| `stress/train/BR8_s2_abs2_b512x1000/int4.pt` | 4 bit(整数码),二值残差,src,T=8,1000 步 × 每步 512 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8422 | 0.56 MiB | `510373661ae80a2a` |
| `stress/train/BR8_s2_abs2_b512x1000/model.pt` | 4 bit,二值残差,src,T=8,1000 步 × 每步 512 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8422 | 4.42 MiB | `2525cd5814b21605` |
| `stress/train/BR8_s2_abs2_x2_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,16000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8434 | 0.56 MiB | `21cd9e28aafdd713` |
| `stress/train/BR8_s2_abs2_x2_b64/model.pt` | 4 bit,二值残差,src,T=8,16000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8434 | 4.42 MiB | `122bb322a0adcb63` |
| `stress/train/BR8_s2_abs2_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8433 | 0.56 MiB | `20e8a48c1a1d715e` |
| `stress/train/BR8_s2_abs2_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8433 | 4.42 MiB | `b8baa7f3f0a0f14c` |
| `stress/train/BR8_s2_abs3_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8437 | 0.56 MiB | `8d4d14e16a382bbc` |
| `stress/train/BR8_s2_abs3_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8437 | 4.42 MiB | `fb8ae47029b9aefa` |
| `stress/train/BR8_s2_abs4_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8421 | 0.56 MiB | `4528019edfd3f298` |
| `stress/train/BR8_s2_abs4_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8421 | 4.42 MiB | `0d4cc2116b2a348d` |
| `stress/train/BR8_s2_none_b512x1000/int4.pt` | 4 bit(整数码),二值残差,src,T=8,1000 步 × 每步 512 句,不注入,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8418 | 0.56 MiB | `549fb3e6e4f5edeb` |
| `stress/train/BR8_s2_none_b512x1000/model.pt` | 4 bit,二值残差,src,T=8,1000 步 × 每步 512 句,不注入,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8418 | 4.42 MiB | `3fd3271f8f5259e7` |
| `stress/train/BR8_s2_none_x2_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,16000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8432 | 0.56 MiB | `3b27a0571a3bd988` |
| `stress/train/BR8_s2_none_x2_b64/model.pt` | 4 bit,二值残差,src,T=8,16000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8432 | 4.42 MiB | `2a1e6a1d74769ac1` |
| `stress/train/BR8_s2_none_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8431 | 0.56 MiB | `a2376d97c887455e` |
| `stress/train/BR8_s2_none_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,不注入,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8431 | 4.42 MiB | `f2bf854aca0a42b3` |
| `stress/train/BR8_s2_rram1s_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,32000 步 × 每步 64 句,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8433 | 0.56 MiB | `c492c62eacc1d8a5` |
| `stress/train/BR8_s2_rram1s_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,32000 步 × 每步 64 句,注入 rram_1s × 1.0,起点 `improve/binres_src_T8_s2_c/model.pt`,token 准确率 0.8433 | 4.42 MiB | `72e3a0dedc5bf7e7` |
| `stress/train/TC4_s0_abs2_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8430 | 0.56 MiB | `e1566d228835315a` |
| `stress/train/TC4_s0_abs2_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8430 | 4.42 MiB | `df26b4760ed1476a` |
| `stress/train/TC4_s1_abs2_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_s1_c/model.pt`,token 准确率 0.8432 | 0.56 MiB | `8c7f6bdc2907b661` |
| `stress/train/TC4_s1_abs2_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_s1_c/model.pt`,token 准确率 0.8432 | 4.42 MiB | `0d7756fff7b7cca1` |
| `stress/train/TC4_s1_int4/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_s1_c/model.pt`,token 准确率 0.8410 | 0.56 MiB | `c08ff584bc92369e` |
| `stress/train/TC4_s1_int4/model.pt` | 4 bit,三值残差,satc,T=4,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_s1_c/model.pt`,token 准确率 0.8410 | 4.42 MiB | `c1b168431d4424c1` |
| `stress/train/TC4_s2_abs2_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_s2_c/model.pt`,token 准确率 0.8435 | 0.56 MiB | `1fd49b18b8a92fa8` |
| `stress/train/TC4_s2_abs2_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_s2_c/model.pt`,token 准确率 0.8435 | 4.42 MiB | `25ff2f2c49ec34bb` |
| `stress/train/TC4_s2_int4/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_s2_c/model.pt`,token 准确率 0.8414 | 0.56 MiB | `3527430391328f28` |
| `stress/train/TC4_s2_int4/model.pt` | 4 bit,三值残差,satc,T=4,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_s2_c/model.pt`,token 准确率 0.8414 | 4.42 MiB | `e78b8d8d34fbfbc3` |

本节 104 个文件,378.0 MiB。

## 三值加宽(2026-12-19)

`stress/README.md` 结论 10 新产生的检查点:三值 T=4 加宽到 d=256(TC4W)的起点链(`improve/` 下,从 `improve/W_a0_d256` 出发,三个种子)、4000 步不注入的基准和 4 倍训练(三个种子)。格式同上一节;加宽的模型要 `result.json` 里的尺寸(已存)。

| 文件 | 说明 | 大小 | sha256 |
|---|---|---|---|
| `improve/ternres_satc_T4_W_a1/model.pt` | 三值残差,satc,T=4,d=256,A1(leak 0),种子 0,起点链(run_stress4_tc4w.sh),token 准确率 0.8352,demo 5/5 | 11.33 MiB | `c40c96893199f2f0` |
| `improve/ternres_satc_T4_W_c/model.pt` | 三值残差,satc,T=4,d=256,C(leak 0.9),种子 0,起点链(run_stress4_tc4w.sh),token 准确率 0.8345,demo 5/5 | 11.33 MiB | `faafac738220b6bc` |
| `improve/ternres_satc_T4_W_s1_a1/model.pt` | 三值残差,satc,T=4,d=256,A1(leak 0),种子 1,起点链(run_stress4_tc4w.sh),token 准确率 0.8365,demo 5/5 | 11.33 MiB | `5d30e405e92613fc` |
| `improve/ternres_satc_T4_W_s1_c/model.pt` | 三值残差,satc,T=4,d=256,C(leak 0.9),种子 1,起点链(run_stress4_tc4w.sh),token 准确率 0.8359,demo 5/5 | 11.33 MiB | `8f6d03757008684e` |
| `improve/ternres_satc_T4_W_s2_a1/model.pt` | 三值残差,satc,T=4,d=256,A1(leak 0),种子 2,起点链(run_stress4_tc4w.sh),token 准确率 0.8384,demo 5/5 | 11.33 MiB | `0d72220a42eeb262` |
| `improve/ternres_satc_T4_W_s2_c/model.pt` | 三值残差,satc,T=4,d=256,C(leak 0.9),种子 2,起点链(run_stress4_tc4w.sh),token 准确率 0.8336,demo 5/5 | 11.33 MiB | `21ee0fd067cb1de7` |
| `stress/train/TC4W_s0_abs2_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8440 | 1.42 MiB | `b8d55e427eceb7e2` |
| `stress/train/TC4W_s0_abs2_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8440 | 11.33 MiB | `6b1239c4f229211a` |
| `stress/train/TC4W_s0_int4/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8442 | 1.42 MiB | `a07565fe445974b0` |
| `stress/train/TC4W_s0_int4/model.pt` | 4 bit,三值残差,satc,T=4,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8442 | 11.33 MiB | `e09a07b18068a4a5` |
| `stress/train/TC4W_s1_abs2_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8447 | 1.42 MiB | `bde5470f22f8d8ab` |
| `stress/train/TC4W_s1_abs2_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8447 | 11.33 MiB | `ce74f9e7b36740d4` |
| `stress/train/TC4W_s1_int4/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8440 | 1.42 MiB | `ffa8f1764d614399` |
| `stress/train/TC4W_s1_int4/model.pt` | 4 bit,三值残差,satc,T=4,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8440 | 11.33 MiB | `75aba4a529c3c648` |
| `stress/train/TC4W_s2_abs2_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8444 | 1.42 MiB | `52bb6666c6f757db` |
| `stress/train/TC4W_s2_abs2_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8444 | 11.33 MiB | `f14c5ffebb6bde38` |
| `stress/train/TC4W_s2_int4/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8438 | 1.42 MiB | `099245d569bbf3d2` |
| `stress/train/TC4W_s2_int4/model.pt` | 4 bit,三值残差,satc,T=4,d=256,4000 步 × 每步 64 句,不注入,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8438 | 11.33 MiB | `bdbe9e473e43c912` |

本节 18 个文件,144.5 MiB。

## 三值训练时多注入读噪声(2026-12-20)

`stress/README.md` 结论 12 新产生的检查点:三值 T=4(TC4)和它加宽到 d=256(TC4W)的 4 倍训练,配方同上两节的 4 倍训练,只把训练时注入的读噪声从 1% 加到 5%(`--noise-read 0.05`,run_stress4_read.sh),三个种子。格式同上一节;加宽的模型要 `result.json` 里的尺寸(已存)。

| 文件 | 说明 | 大小 | sha256 |
|---|---|---|---|
| `stress/train/TC4_s0_abs2r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8434 | 0.56 MiB | `8985e40e6ea91f20` |
| `stress/train/TC4_s0_abs2r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_c/model.pt`,token 准确率 0.8434 | 4.42 MiB | `aec0c97097227dce` |
| `stress/train/TC4_s1_abs2r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_s1_c/model.pt`,token 准确率 0.8431 | 0.56 MiB | `42ad3af51d400c9d` |
| `stress/train/TC4_s1_abs2r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_s1_c/model.pt`,token 准确率 0.8431 | 4.42 MiB | `9684291055bf714e` |
| `stress/train/TC4_s2_abs2r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_s2_c/model.pt`,token 准确率 0.8430 | 0.56 MiB | `fa2b38e06ddbdda4` |
| `stress/train/TC4_s2_abs2r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_s2_c/model.pt`,token 准确率 0.8430 | 4.42 MiB | `72c1451a4bac7cff` |
| `stress/train/TC4W_s0_abs2r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8444 | 1.42 MiB | `4ea32e1fd7d4cced` |
| `stress/train/TC4W_s0_abs2r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8444 | 11.33 MiB | `3fb71c5c9250ad69` |
| `stress/train/TC4W_s1_abs2r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8445 | 1.42 MiB | `aeeb43b7794d2785` |
| `stress/train/TC4W_s1_abs2r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8445 | 11.33 MiB | `3f9f1252624fd711` |
| `stress/train/TC4W_s2_abs2r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8444 | 1.42 MiB | `a163e185cc13a750` |
| `stress/train/TC4W_s2_abs2r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.02 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8444 | 11.33 MiB | `f20802d93b46223e` |

本节 12 个文件,53.2 MiB。

## 加宽的模型注入 3%、4%(2026-12-22)

`stress/README.md` 结论 19 新产生的检查点:二值加宽(BR8W)和三值加宽(TC4W)的 4 倍训练,配方同前,只把注入的编程误差从 2% 改成 3% 或 4%(`--noise-sigma`,run_stress4_wide_inject.sh),三个种子。格式同上一节。

| 文件 | 说明 | 大小 | sha256 |
|---|---|---|---|
| `stress/train/BR8W_s0_abs3_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8448 | 1.42 MiB | `d5aafd4fc3c0e9b5` |
| `stress/train/BR8W_s0_abs3_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8448 | 11.33 MiB | `af5c2a92f02d30d2` |
| `stress/train/BR8W_s0_abs4_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8448 | 1.42 MiB | `157ad9860a2a5fbb` |
| `stress/train/BR8W_s0_abs4_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8448 | 11.33 MiB | `9af572d0fd1a31c6` |
| `stress/train/BR8W_s1_abs3_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8450 | 1.42 MiB | `963d0180ed12afad` |
| `stress/train/BR8W_s1_abs3_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8450 | 11.33 MiB | `92a9e3d57789bec9` |
| `stress/train/BR8W_s1_abs4_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8449 | 1.42 MiB | `e7977cdf262b0141` |
| `stress/train/BR8W_s1_abs4_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8449 | 11.33 MiB | `0f040e54fb095257` |
| `stress/train/BR8W_s2_abs3_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8447 | 1.42 MiB | `9acf0dedcbc93cf0` |
| `stress/train/BR8W_s2_abs3_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8447 | 11.33 MiB | `993c33511c2ffbbe` |
| `stress/train/BR8W_s2_abs4_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8446 | 1.42 MiB | `e4e0d6e909c21284` |
| `stress/train/BR8W_s2_abs4_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8446 | 11.33 MiB | `0e9d0aeb8aa760a5` |
| `stress/train/TC4W_s0_abs3_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8446 | 1.42 MiB | `9b0e6b4465d32c3e` |
| `stress/train/TC4W_s0_abs3_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8446 | 11.33 MiB | `e0ec3ce889e08723` |
| `stress/train/TC4W_s0_abs4_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8449 | 1.42 MiB | `b2f33c375f4d3481` |
| `stress/train/TC4W_s0_abs4_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8449 | 11.33 MiB | `07250e6423e065d2` |
| `stress/train/TC4W_s1_abs3_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8448 | 1.42 MiB | `be8c12cbf2416c97` |
| `stress/train/TC4W_s1_abs3_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8448 | 11.33 MiB | `3b0f9f555e4099f8` |
| `stress/train/TC4W_s1_abs4_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8444 | 1.42 MiB | `9d4823a8dd6d46be` |
| `stress/train/TC4W_s1_abs4_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8444 | 11.33 MiB | `87cbcd0ab205f9c1` |
| `stress/train/TC4W_s2_abs3_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8442 | 1.42 MiB | `7dd64fd4f0c7892f` |
| `stress/train/TC4W_s2_abs3_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.03,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8442 | 11.33 MiB | `59b39bca917056a7` |
| `stress/train/TC4W_s2_abs4_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8447 | 1.42 MiB | `57507f2ddfa4636c` |
| `stress/train/TC4W_s2_abs4_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8447 | 11.33 MiB | `b35d83deccb89150` |

## 加宽的模型注入 6%,和同时注入 5% 读噪声(2026-12-23)

`stress/README.md` 结论 20 新产生的检查点:二值加宽(BR8W)注入 6%,三值加宽(TC4W)注入 4% + 读噪声 5%(`--noise-read 0.05`)、6%、6% + 读噪声 5%;其余配方同上一节(run_stress4_inject2.sh),三个种子。格式同上一节。

| 文件 | 说明 | 大小 | sha256 |
|---|---|---|---|
| `stress/train/BR8W_s0_abs6_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8448 | 1.42 MiB | `048a84cdfaf091d6` |
| `stress/train/BR8W_s0_abs6_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/binres_src_T8_W_c/model.pt`,token 准确率 0.8448 | 11.33 MiB | `4296269526eedd11` |
| `stress/train/BR8W_s1_abs6_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8447 | 1.42 MiB | `9cf4619a727ac232` |
| `stress/train/BR8W_s1_abs6_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/binres_src_T8_W_s1_c/model.pt`,token 准确率 0.8447 | 11.33 MiB | `d9183f3f9d580ea8` |
| `stress/train/BR8W_s2_abs6_x4_b64/int4.pt` | 4 bit(整数码),二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8445 | 1.42 MiB | `536850889de4ae03` |
| `stress/train/BR8W_s2_abs6_x4_b64/model.pt` | 4 bit,二值残差,src,T=8,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/binres_src_T8_W_s2_c/model.pt`,token 准确率 0.8445 | 11.33 MiB | `713155db03b255ae` |
| `stress/train/TC4W_s0_abs4r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04 加读噪声 5%,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8441 | 1.42 MiB | `6a7b0624dd282670` |
| `stress/train/TC4W_s0_abs4r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04 加读噪声 5%,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8441 | 11.33 MiB | `1c0d373fc59bc8ff` |
| `stress/train/TC4W_s0_abs6_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8444 | 1.42 MiB | `a82bb522cf67a4b9` |
| `stress/train/TC4W_s0_abs6_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8444 | 11.33 MiB | `ba73972c916cf024` |
| `stress/train/TC4W_s0_abs6r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06 加读噪声 5%,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8441 | 1.42 MiB | `703c81cfb5851c10` |
| `stress/train/TC4W_s0_abs6r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06 加读噪声 5%,起点 `improve/ternres_satc_T4_W_c/model.pt`,token 准确率 0.8441 | 11.33 MiB | `00ef31b3a10e68fa` |
| `stress/train/TC4W_s1_abs4r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8446 | 1.42 MiB | `6807a66b7e1ec4cf` |
| `stress/train/TC4W_s1_abs4r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8446 | 11.33 MiB | `50af178002d240c7` |
| `stress/train/TC4W_s1_abs6_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8443 | 1.42 MiB | `74df08b6e053dd27` |
| `stress/train/TC4W_s1_abs6_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8443 | 11.33 MiB | `352967c7a0b34f33` |
| `stress/train/TC4W_s1_abs6r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8442 | 1.42 MiB | `279b4f91ecfe4bf5` |
| `stress/train/TC4W_s1_abs6r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s1_c/model.pt`,token 准确率 0.8442 | 11.33 MiB | `c6b4e2a679285ee3` |
| `stress/train/TC4W_s2_abs4r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8438 | 1.42 MiB | `5655533cf7a569b7` |
| `stress/train/TC4W_s2_abs4r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.04 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8438 | 11.33 MiB | `827379098b1686a0` |
| `stress/train/TC4W_s2_abs6_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8447 | 1.42 MiB | `6775ff401c2f10d5` |
| `stress/train/TC4W_s2_abs6_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8447 | 11.33 MiB | `64780d2cbb970837` |
| `stress/train/TC4W_s2_abs6r5_x4_b64/int4.pt` | 4 bit(整数码),三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8440 | 1.42 MiB | `0fe8682a03164ae1` |
| `stress/train/TC4W_s2_abs6r5_x4_b64/model.pt` | 4 bit,三值残差,satc,T=4,d=256,32000 步 × 每步 64 句,注入 abs × 0.06 加读噪声 5%,起点 `improve/ternres_satc_T4_W_s2_c/model.pt`,token 准确率 0.8440 | 11.33 MiB | `c018488ac596b6e6` |

本节 24 个文件,153.0 MiB。
