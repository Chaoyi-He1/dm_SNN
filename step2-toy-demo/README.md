# Step 2:玩具模型 demo

设计与验收标准见上级目录 `toy-demo-plan.md`。结果页 `results/toy-demo.md`,原始数字 `results/toy-demo.json`,检查点 `results/ckpt/`。

## 运行

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt        # torch + 可编辑安装 ../step1-spiking-layer
.venv/bin/python -m pytest -q                              # 全部离线、秒级
.venv/bin/python -m toy_demo.run --tiny                    # 合成切片上几秒跑通流水线
.venv/bin/python -m toy_demo.run                           # 真实切片:A0 → A1 → B → C → 电路(CPU 数小时)
.venv/bin/python -m toy_demo.run --reuse                   # 复用检查点,只重跑评估与电路
.venv/bin/python -m toy_demo.demo                          # 5 个前缀在各阶段的补全 + 指标表
.venv/bin/python -m toy_demo.demo --prompt "Once upon a"   # 新前缀(需要 requirements-data.txt)
```

重建数据切片(需要网络):`.venv/bin/python -m pip install -r requirements-data.txt && .venv/bin/python -m toy_demo.build_slice`。切片说明见 `data/tinystories-slice/README.md`。

## 模块

`config.py` 配置;`data.py` 切片与批处理;`build_slice.py` 一次性构建;`model.py` A0 浮点模型与 A1/B/C 脉冲模型;`convert.py` 权重转移、阈值标定、leak 切换;`train.py` 训练与统一评估;`circuit.py` 多块电路模型与 teacher forcing 对照;`report.py` 结果页;`run.py` 流水线;`demo.py` demo 命令。

`toy_demo` 导入时会把同一代码树的 `../step1-spiking-layer` 放到 `sys.path` 最前面,所以无论从主 checkout 还是 git worktree 运行,用的都是同一棵树里的 `snn_spec`,不需要设 `PYTHONPATH`(venv 里的可编辑安装只作后备)。

`experiments/` 里是流水线之外的实验:`convert_lab.py` 转换实验台,`multilevel.py` 每 token 多个脉冲的脉冲点,`beam_eval.py` 束搜索,`circuit_levels.py` 任意 T 的电路验收、误差隔离、容限扫描与诊断(`circuit_tables.py` 汇总),其余见各文件开头的说明。

## 本次结果

- **默认配置流水线(2026-09-24,`results/toy-demo-default-run.json`)**:A0 acc 0.842、5/5;A1 0.511、C 0.407,三个种子都失败,补全 0/5;理想电路与 C 逐脉冲一致;标称电路不通过。验收 3 项通过、5 项不通过。
- **转换扫描(2026-09-26,`results/conversion-sweep/README.md`、`diagnostics.md`)**:诊断确认不是代码错误,而是第 4 节的 25% 发放工作点;放宽步数、提高学习率、分位数 0.5、C 训练前 LIF 阈值 ×2.25 后,A1 最好 0.746、C 最好 0.752("C 在 A1 的 1 个百分点内"通过),仍未达到 5/5。主结果页 `results/conversion-v2-fq50-12k/`(A1 0.740 → C 0.752 → 电路),对照页 `results/conversion-v2-fq50/`。
- **每 token 多个脉冲与电路验收(2026-10-15 至 19,`results/improve/README.md`)**:每个脉冲点每 token 最多 2 个脉冲时 C 为 0.825 到 0.830,3 个种子都 5/5;T = 4 为 0.832 到 0.836。理想电路对 T = 2、T = 4 与软件逐位相同;标称电路的逐脉冲判据所有模型都不通过,自由运行时(5 个噪声种子平均)比软件低 T = 1 11.7、T = 2 4.8 到 6.5、T = 4 1.2 到 1.4 个百分点;T = 1 与 T = 2 最大的单项误差来源是比较器失调,T = 4 各项都不到 1 个百分点,电导量化略大于失调。
- **参数 4 bit(2026-12-15,`results/quant4/README.md`)**:二值残差流 T = 8 的全部参数压到 4 bit,微调后 token 准确率 0.8415–0.8425,比同步数的浮点对照低 0.1–0.2 个百分点,整句背对率 0.99;每通道只有 5 个电平的模型(二值 T = 4)和实值 T = 2 压不动。存储是 float32 的 1/8,crossbar 能量不降反升。
- **4 bit 模型在器件误差下(2026-12-15,`results/circuit4/README.md`)**:旧验收的误差大小下二值 T = 8 不掉;编程误差按整个电导窗 2% 算时掉 0.4–0.6 个百分点、整句掉 3.5–4.8,略超判据;编程误差的容限约 1%。按文献的 RRAM 误差掉得多,还不能直接上真实器件。
- **带器件误差的 4 bit 微调(2026-12-16,`results/noise4/README.md`)**:二值 T = 8 训 8000 步并注入 2% 误差,三个种子在上述误差下只掉 0.1–0.2 个百分点、整句掉约 1,过判据;主要功劳是训练更久。文献的 PCM、RRAM 误差仍没过。
- **硬件误差压力测试(2026-12-18,`results/stress/README.md`)**:现在最好的模型(二值 T = 8,8000 步注入 2%)的编程误差上限 2%,所有误差一起放大到 1 倍就是边;编程误差是主要限制。加宽到 d = 256 并训 4 倍到编程误差 5%、所有误差放大 2 倍(器件 2.6 倍);不加器件时训 4 倍注入 3–4% 到 3.5%,三值 T = 4 训 4 倍到 4%;每个权重 4 对器件到 4%。到 2.5% 以上的都在 20 块新芯片上复核过(编程误差和所有误差一起放大两条轴)。2026-12-19 测了组合:每个权重 2 对器件和这些改法效果相加(按插值的越线位置,编程误差上限约乘 1.3–1.4 倍;只有训 4 倍注入 3% 在报告用芯片上的编程误差是部分相加),三值 T = 4 训 4 倍 + 2 对器件到 6%、所有误差放大 2.5 倍(器件 2 倍),加宽 + 2 对器件到 7%、2.5 倍(器件 5.1 倍)。RRAM 1 天曲线加长到曲线本身(放一天)后,只有加宽 + 2 对器件(二值或三值)能过,其余最好到曲线的 0.75 倍,现在最好的模型 0.3 倍。三值 T = 4 加宽到 d = 256 训 4 倍到编程误差 6%、所有误差放大 2.5 倍,加 2 对器件到 8%、3 倍(网格最高一档),都比二值加宽高一档,器件一样多,每 token 脉冲只有二值加宽的 0.6 倍(和不加宽的二值 T = 8 差不多)。2026-12-20:按 65 nm 能量模型重算了每 token 能量(脉冲数不等于能量),以现在最好的模型为 1,三值训 4 倍 0.79 倍、三值加宽 1.93 倍、二值加宽 2.21 倍,训得越久、编程误差注入越大能量越高;现在最好的模型加 2 对器件后读噪声、阈值失配等七条轴都提高一档以上,4 倍训练的几条线不变;三值的弱项读噪声(只到 5%,二值加宽 ≥ 10%)在训练时把读噪声注入从 1% 加到 5% 后补上了(三值 7%、三值加宽 ≥ 10%,编程误差和所有误差一起放大不降,能量差不到 1.5%),代价是输出头 ADC 至少要 5 位(注入 1% 时 4 位也够);读噪声和 ADC 是分开测的,5 位 ADC 加大读噪声的组合没测。ADC 低位数变差的原因:注入 5% 后整排 logit 一起往下移,很负的一端定了 ADC 的满量程,约差 1 位(二值的线不注入就这样,这是二值 4 位 token 准确率过不了的主要原因);满量程改取最大的 logit,只开 ADC、离线算 token 准确率,注入 5% 的两条三值线 4 位就够,二值加宽仍不够;有几条线的 ADC 上限靠并列时取下标小的 token(见 `results/stress/README.md` 结论 14)。2026-12-21:判据只看谁最大,输出头可以不用 ADC,改成模拟的赢者通吃(3226 选最大);每一列的静态失调在约 0.5 个 logit 以内都过(摆幅只装下最大的 logit 时约为摆幅的 1.3–2.3%,在 65 nm 比较器的失调范围里,但 3226 路没有实测,要留出校准),省下的 ADC 能量只是每 token 的 2–4%;ADC 的满量程改取最大的 logit 后按完整判据在芯片上测:注入 5% 读噪声的三值线 3 位就够,二值训 4 倍的几条少 1–2 位,现在最好的模型仍要 7 位(两种 ADC 都按每次读出的精确最大值定满量程,位数偏乐观)。
- **逐芯片读回再微调(2026-12-19,`results/readback/README.md`)**:按 NeuRRAM 的做法逐段编程、读回、微调后面的段。试跑(每段 500 步,每块芯片约 10 分钟)只把编程误差 3% 时的整句掉幅从 5.8 降到 4.6 个百分点,4% 从 17.4 到 14.2,3% 也过不了,按事先定的规则停了;只调阈值没有用。原因:输出头最后编程,它的误差没人补(4% 时占 4–5 个百分点);前面各段也补不够,训得更久在整块芯片上也没有更好。
- `python -m toy_demo.run` 与 `config.py` 未改,仍是计划默认值;采纳配方经 `experiments/convert_lab.py` 与 `experiments/assemble.py` 复现(见扫描 README 的"复现")。
