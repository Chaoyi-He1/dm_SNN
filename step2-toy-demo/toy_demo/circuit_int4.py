"""4 bit 模型的行为级电路(设计 docs/superpowers/specs/2026-12-15-circuit-4bit-design.md)。

与 toy_demo.circuit.CircuitLM 的差别:
  - 权重由 int4.pt 的整数码给出,按器件建模(snn_spec.circuit.CrossbarModel 的 step 用法),不按 max|W| 再量化;
  - 支持残差流量化的模型(二值 src、三值 satc / sat):残差流是数字计数,没有块入口和输出头的比较器,只有嵌入表之后的一组;
  - 误差项多了:嵌入表与门的 crossbar、神经元阈值失配;两种电导映射 full / low;
  - 每个矩阵、每个神经元组用各自的随机种子(CircuitLM 里一块的 7 个矩阵共用一个种子);
  - 张量都在模型所在的设备上,可在 GPU 上成批跑。
误差全为 0 时与软件模型逐预测相同。一个 (errors, seed) 就是一块芯片:编程误差与阈值失配固定,读噪声与 gain cell 噪声每次重抽。
"""
import math
from dataclasses import dataclass, replace

import torch

from snn_spec.binary_residual import BinaryQuantizer
from snn_spec.circuit import G_WINDOW, BehavioralBlock, ComparatorModel, CrossbarModel, IdealLIFModel, MismatchLIFModel
from snn_spec.delay import V_READ, Timing, tail

from .model import greedy_generate
from .weight_quant import count_levels

LOW_LEVELS = 15            # low 映射:码 n 编程成 16 级器件的第 |n| 级
SYNAPSES = ("Wq", "Wk", "Wv", "Wo", "W1", "W3", "W2")


@dataclass(frozen=True)
class Errors:
    """误差配置。sigma_g 与 prog 见 CrossbarModel;offset 是比较器失调占阈值的比例(同一组共用、正向);
    thr_sigma 是神经元阈值的静态失配;side = True 时嵌入表与门的 crossbar 也加误差。
    嵌入表单独映射:总是铺满电导窗、用完整读窗,所以 mapping 不影响它,它的读噪声是 emb_read_noise(None = 同 read_noise)。
    stuck 是坏点比例(突触、输出头,side 时含嵌入表与门);gain 是突触、门 crossbar 共同的增益(整体漂移);
    adc_bits 是输出头 ADC 的位数(None = 理想);adc_fs 是它的满量程:"abs" = 该次读出的最大绝对值,
    "top" = 该次读出最大的 logit(更负的截到 -满量程;最大的 logit ≤ 0 时退回 "abs");
    "fixed" = 固定参考,每个模型一个量程 [lo, hi](Int4CircuitLM 的参数 adc_range),量程外截断,量程内均匀 2^位数 级;
    adc_margin:"fixed" 的量程再往外留多少(占 hi − lo 的比例):上端总是留,下端只在 lo < 0 时留;
    "topu" = 下端同 "fixed",上端取该次读出最大的 logit(最大的 logit 不高于下端时上端退回固定的那个),同样均匀 2^位数 级。
    wta:输出头不用 ADC,改成模拟的赢者通吃电路,直接给出最大的那一列(one-hot);每一列一个静态失调(每块芯片固定,高斯),
    标准差 = wta × wta_ref(Int4CircuitLM 的参数,压力测试里取该模型理想电路上每次读出最大绝对值的平均,即 ADC 的平均满量程)。
    None = 不用。不能和 adc_bits 同时用;输出是 one-hot,困惑度没有意义。
    tree、tree_noise:赢者通吃改成两两比较的比较器树(不能和 wta、adc_bits 同时用),赢的那一路的电压原样传到下一级;
    tree = 每个比较器一个静态失调,tree_noise = 每次比较一个动态噪声,都是高斯,标准差 = 值 × wta_ref;两个都给 0 时是理想的树。
    tree_pass = 每个比较器把赢的电压传到下一级时加的静态误差(采样保持或缓冲器自己的失调,和赢的是哪一路无关),同样的单位,逐级累加;轮空的那一路直接接到下一级,不加。
    head_gain:输出头每一列的读出增益 1 + head_gain·高斯(每块芯片固定)。
    pairs 是每个权重用几对器件(冗余,取平均;有误差的 crossbar 都用,突触读出能量随之乘 pairs)。
    r_wire:行线和位线每过一个单元的线电阻(Ω,配 G_on = 100 µS;0 = 理想导线);tile:每个矩阵切成 tile × tile 个单元的小块(0 = 不切);
    tile_cal:每块的每个输出校准一次增益。突触和输出头都加,side 时嵌入表和门也加;见 snn_spec.circuit.wired_codes。
    wire_row:行线每个单元的电阻是位线(r_wire)的几倍;wire_drive、wire_clamp:每块每条行线驱动器、每条位线钳位的电阻(Ω)。默认两种线一样、驱动和钳位理想。
    不输入的行默认接 0 V;emb_open:嵌入表一次只选一行,其余行断开(只影响线电阻)。
    age、age_x:编程之后电导的变化,age 是种类(随时间漂移或温度,见 snn_spec.aging),age_x 是秒数或温差(K);所有有误差的 crossbar 都加。
    age_comp:每个矩阵用一个增益补偿("mean" 或 "fit",每块每个输出一个增益用 tile_cal);age_cal:增益在哪个大小测的(None = 就在用的那一刻)。
    延迟(见 snn_spec.delay,时间以读窗为 1;所有有误差的 crossbar 和记忆表都加):late_tau 位线到膜电容的时间常数,late_gap 停多久再比较,
    late_keep 晚到的电荷留在神经元里(False = 丢掉);pulse 每个脉冲都长(负 = 短)多少,pulse_row 每行一个固定随机量的标准差;
    i_max 64 行小块每条位线的电流上限(mA,加在突触、输出头和门的权重上,嵌入表和门的偏置一次只有一行;一个权重用几对器件时,几对的电流在同一条位线上相加);cmp_noise 每次比较的随机噪声(以阈值为 1);
    reset_short 每次减阈值少减的比例;leak_shift 神经元和记忆表的泄漏窗长了多少个 RC(负 = 短;leak_shift_mem 给了就只管记忆表,leak_shift 只管神经元);
    cmp_slot 比一次、减一次占多少个读窗(晚到的电荷边比边到;0 = 比较不花时间);emb_long 嵌入表那一次读用几倍长的读窗(只有一个窗,没有后面的窗等电荷到齐);
    emb_ref 嵌入表后面的比较器阈值按到得了的比例(1 − 晚到的,所有码都一样,事先知道)调低,比较器自己的失调和噪声不跟着变小;emb_cmp_noise 嵌入表比较器的噪声(None = 同 cmp_noise)。
    stuck_comp:坏点由差分对的另一只器件补偿(编程时已知坏点)。emb_exact:嵌入表改成数字查表,没有编程误差、读噪声和比较器失调。"""
    sigma_g: float = 0.0
    prog: str = "rel"
    mapping: str = "full"
    read_noise: float = 0.0
    write_err: float = 0.0
    read_err: float = 0.0
    eps_hold: float = 1.0
    offset: float = 0.0
    thr_sigma: float = 0.0
    side: bool = False
    emb_read_noise: float | None = None
    stuck: float = 0.0
    gain: float = 1.0
    adc_bits: int | None = None
    adc_fs: str = "abs"
    adc_margin: float = 0.0
    wta: float | None = None
    tree: float | None = None
    tree_noise: float | None = None
    tree_pass: float | None = None
    head_gain: float = 0.0
    pairs: int = 1
    stuck_comp: bool = False
    emb_exact: bool = False
    r_wire: float = 0.0
    tile: int = 0
    tile_cal: bool = False
    emb_open: bool = False
    wire_row: float = 1.0
    wire_drive: float = 0.0
    wire_clamp: float = 0.0
    age: str | None = None
    age_x: float = 0.0
    age_comp: str | None = None
    age_cal: float | None = None
    late_tau: float = 0.0
    late_gap: float = 0.0
    late_keep: bool = True
    pulse: float = 0.0
    pulse_row: float = 0.0
    i_max: float = 0.0
    cmp_noise: float = 0.0
    reset_short: float = 0.0
    leak_shift: float = 0.0
    leak_shift_mem: float | None = None
    cmp_slot: float = 0.0
    emb_long: float = 1.0
    emb_ref: bool = False
    emb_cmp_noise: float | None = None


IDEAL = Errors()
N0 = Errors(sigma_g=0.02, prog="rel", read_noise=0.01, write_err=0.02, read_err=0.02, eps_hold=0.999, offset=0.02)
N1 = replace(N0, prog="abs", thr_sigma=0.02, side=True)


def short_read(e, ref=7):
    """满窗映射,但读窗缩到 ref/15:信号电荷与低 7 级映射相同,外围电路绝对误差不变,所以读噪声与阈值失配相对信号放大 15/ref;
    编程误差和信号一起缩小,相对值不变。"""
    k = LOW_LEVELS / ref
    return replace(e, read_noise=e.read_noise * k, thr_sigma=e.thr_sigma * k, emb_read_noise=e.read_noise)


def low_mapping(e, ref=7):
    """低 7 级映射:外围误差同 short_read;编程误差(prog = "abs"、文献曲线)由 CrossbarModel 按 n_full = 15 再放大 15/ref。"""
    return replace(short_read(e, ref), mapping="low")


CONFIGS = {"ideal": IDEAL, "N0": N0, "N1_full": N1, "N1_short": short_read(N1), "N1_low": low_mapping(N1),
           "N1_low_rel": low_mapping(replace(N1, prog="rel")),
           "PCM": replace(N1, prog="pcm", sigma_g=1.0), "RRAM_1s": replace(N1, prog="rram_1s", sigma_g=1.0),
           "RRAM_1d": replace(N1, prog="rram_1d", sigma_g=1.0)}


def code_steps(model, packed=None):
    """{权重名: (step, 最大码)}。packed 是 int4.pt;为 None 时(没量化的模型)电导连续可调,max|W| 编程到 G_on。"""
    out = {}
    for name, p in model.named_parameters():
        if p.dim() >= 1:
            if packed is None:
                out[name] = (p.detach().abs().max().item() / 7, 7)
            elif "packed" in packed[name]:
                out[name] = (packed[name]["scale"], 7)
    if getattr(model, "q_emb", None) is not None and packed is not None:
        out["emb.weight"] = (1.0, model.q_emb.levels)       # 计数码本身
    return out


class NoisyGates:
    """门:权重与偏置各一个 crossbar,sigmoid 与 alpha 的上下限是理想的。"""

    def __init__(self, gates, weight_kw):
        self.lo, self.hi = gates.alpha_min, gates.alpha_max
        self.xb = {n: (CrossbarModel(lin.weight, **weight_kw(f"{n}.weight")),
                       CrossbarModel(lin.bias[:, None], **weight_kw(f"{n}.bias"))) for n, lin in (("Wa", gates.Wa), ("Wb", gates.Wb))}

    def logit(self, n, x):
        w, b = self.xb[n]
        return w(x) + b(x.new_ones(x.shape[0], 1))

    def __call__(self, x, ext=None):
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.logit("Wa", x)), torch.sigmoid(self.logit("Wb", x))


class Int4CircuitLM:
    def __init__(self, model, packed=None, errors=IDEAL, seed=0, wta_ref=None, adc_range=None):
        e, self.errors, self.seed = errors, errors, seed
        if e.adc_fs not in ("abs", "top", "fixed", "topu"):
            raise ValueError(e.adc_fs)
        if e.adc_fs in ("fixed", "topu") and e.adc_bits is not None and not (adc_range and adc_range[1] > adc_range[0]):
            raise ValueError("固定参考的 ADC 要给 adc_range = (下端, 上端)")
        if e.adc_margin and e.adc_fs != "fixed":
            raise ValueError("adc_margin 只用于固定参考的 ADC")
        if adc_range and e.adc_margin:
            lo, hi = adc_range
            adc_range = (lo - e.adc_margin * (hi - lo) if lo < 0 else lo, hi + e.adc_margin * (hi - lo))
        self.adc_range, tree = adc_range, any(x is not None for x in (e.tree, e.tree_noise, e.tree_pass))
        if tree and (e.wta is not None or e.adc_bits is not None or wta_ref is None):
            raise ValueError("比较器树不能和 wta、adc_bits 同时用,而且要给 wta_ref")
        if e.wta is not None and (e.adc_bits is not None or wta_ref is None):
            raise ValueError("wta 不能和 adc_bits 同时用,而且要给 wta_ref")
        self.device, self.vocab = model.device, model.vocab
        steps = code_steps(model, packed)
        counter = [seed * 1_000_003]

        def next_seed():
            counter[0] += 1
            return counter[0]

        def xkw(name, on=True):
            step, top = steps[name]
            emb = name == "emb.weight"
            kw = dict(seed=next_seed(), step=step, n_full=top if e.mapping == "full" or emb else LOW_LEVELS, prog=e.prog)
            noise = e.emb_read_noise if emb and e.emb_read_noise is not None else e.read_noise
            if not on:
                return kw
            kw = dict(kw, sigma_g=e.sigma_g, read_noise=noise, stuck=e.stuck)
            if e.i_max:
                if e.r_wire or e.tile_cal or e.age or e.gain != 1.0:
                    raise ValueError("电流上限目前不能和导线电阻、漂移、整体增益一起用")
                kw["keep_pair"] = True
            if e.pairs != 1:
                kw["pairs"] = e.pairs
            if e.stuck_comp:
                kw["stuck_comp"] = True
            if e.r_wire or e.tile_cal or e.wire_drive or e.wire_clamp:
                kw.update(r_wire=e.r_wire, tile=e.tile, tile_cal=e.tile_cal, by_input=emb, one_row=emb and e.emb_open, ends=(e.wire_row, e.wire_drive, e.wire_clamp))
            if e.age:
                kw.update(age=(e.age, e.age_x), age_comp=e.age_comp, age_cal=e.age_cal, by_input=emb)
            return kw

        slow = dict(short=e.reset_short, noise=e.cmp_noise, shift=e.leak_shift)
        rest = math.exp(-e.cmp_slot / e.late_tau) if e.cmp_slot and e.late_tau else 1.0

        def neuron(thr, leak, ternary, levels=1):
            if e.thr_sigma == 0 and not any(slow.values()) and rest == 1.0:
                return IdealLIFModel(thr, leak, ternary, levels)
            return MismatchLIFModel(thr, leak, ternary, levels, sigma=e.thr_sigma, seed=next_seed() if e.thr_sigma else 0, rest=rest, **slow)

        self.q_emb = getattr(model, "q_emb", None)
        with torch.no_grad():
            self.sims = []
            for i, blk in enumerate(model.blocks):
                own = {n: f"blocks.{i}.{'attn' if n in ('Wq', 'Wk', 'Wv', 'Wo') else 'ffn'}.{n}.weight" for n in SYNAPSES}
                sim = BehavioralBlock(
                    blk, neuron_factory=neuron, crossbar_kw={n: xkw(p) for n, p in own.items()},
                    gain_cell_kw=dict(write_err=e.write_err, read_err=e.read_err, eps_hold=e.eps_hold, seed=next_seed()),
                    gates=NoisyGates(blk.attn.gates, lambda n, i=i: xkw(f"blocks.{i}.attn.gates.{n}")) if e.side else None)
                if e.gain != 1.0:
                    for xb in list(sim.xb.values()) + ([x for pair in sim.gates.xb.values() for x in pair] if e.side else []):
                        xb.W_eff = xb.W_eff * e.gain
                if not sim.digital_residual:
                    for c in ("cmp1", "cmp2"):
                        old = getattr(sim, c)
                        setattr(sim, c, ComparatorModel(old.thr, offset=e.offset * old.thr, levels=old.levels))
                self.sims.append(sim)
            self.head_cmp = None
            if self.q_emb is None:
                self.head_cmp = ComparatorModel(model.q_out.thr.item(), offset=e.offset * model.q_out.thr.item(),
                                                levels=int(getattr(model.q_out, "levels", 1)))
            self.head_xb = CrossbarModel(model.head.weight, **xkw("head.weight"))
            table = model.emb.weight.detach()
            if self.q_emb is not None:                          # 计数码 c;没量化的模型用它的 q_emb 先算出 c(无损)
                self.T = self.q_emb.levels
                table = torch.round(self.q_emb(table) * self.T)
                steps["emb.weight"] = (1.0, self.T)
            self.emb_xb = CrossbarModel(table, **xkw("emb.weight", on=e.side and not e.emb_exact))
            self.wta_offset = None
            if e.wta is not None:                               # 最后取种子:同一块芯片的其余误差和不用赢者通吃时完全一样
                g = torch.Generator(device=self.device).manual_seed(next_seed())
                self.wta_offset = torch.randn(self.vocab, generator=g, device=self.device) * (e.wta * float(wta_ref))
            self.col_gain = None
            if e.head_gain:                                     # 同样在最后取种子
                g = torch.Generator(device=self.device).manual_seed(next_seed())
                self.col_gain = 1.0 + e.head_gain * torch.randn(self.vocab, generator=g, device=self.device)
            self.tree = None
            if tree:
                g = torch.Generator(device=self.device).manual_seed(next_seed())
                self.tree, n = [], self.vocab                   # 每一级的静态失调:n 路两两比,单数时最后一路轮空
                while n > 1:
                    self.tree.append(torch.randn(n // 2, generator=g, device=self.device) * ((e.tree or 0.0) * float(wta_ref)))
                    n -= n // 2
                self.tree_sigma = (e.tree_noise or 0.0) * float(wta_ref)
                self.tree_gen = torch.Generator(device=self.device).manual_seed(next_seed())
                self.tree_pass = None
                if e.tree_pass is not None:                     # 最后取种子:比较器的失调和不加这一项时一样
                    g = torch.Generator(device=self.device).manual_seed(next_seed())
                    self.tree_pass = [torch.randn(len(t), generator=g, device=self.device) * (e.tree_pass * float(wta_ref)) for t in self.tree]
            self.emb_timing, self.cmp_gen = None, None
            if any((e.late_tau, e.pulse, e.pulse_row, e.i_max, e.cmp_noise, e.leak_shift, e.leak_shift_mem)):       # 最后取种子:别的误差和没有延迟时一样
                self._add_delay(e, steps, next_seed)

    def _add_delay(self, e, steps, next_seed):
        """给每个 crossbar 和记忆表加上时间误差。"""
        def rows(n):
            if not e.pulse_row:
                return None
            g = torch.Generator(device=self.device).manual_seed(next_seed())
            return e.pulse_row * torch.randn(n, generator=g, device=self.device)

        def timing(top, n, keep=True):
            return Timing(top=int(top), tau=e.late_tau, gap=e.late_gap, keep=keep and e.late_keep, width=e.pulse, w_row=rows(n))

        def attach(xb, name, top, keep=True):
            t = timing(top, xb.W_eff.shape[1], keep)
            if e.i_max:                                         # 两只器件各自的电导:没有编程误差时是名义值,有的话按 split 重抽
                t = replace(t, i_max=e.i_max, unit_mA=V_READ * G_WINDOW / xb.n_full * 1e3 * e.pairs, g=xb.pair_g, step=steps[name][0])
            xb.timing = t

        for i, sim in enumerate(self.sims):
            L = sim.levels
            src = L["m1"] if sim.digital_residual else L["q_in1"]
            src2 = L["m2"] if sim.digital_residual else L["q_in2"]
            tops = dict(Wq=src, Wk=src, Wv=src, Wo=L["pre"], W1=src2, W3=src2, W2=L["g"] * L["u"])
            for n, xb in sim.xb.items():
                attach(xb, f"blocks.{i}.{'attn' if n in ('Wq', 'Wk', 'Wv', 'Wo') else 'ffn'}.{n}.weight", tops[n])
            if e.side:
                for n, (w, b) in sim.gates.xb.items():
                    attach(w, f"blocks.{i}.attn.gates.{n}.weight", src, keep=False)
                    b.timing = timing(src, 1, keep=False)
            a = sim.block.attn
            w_row = rows(a.Hv * a.dk)                           # 记忆表每行一个驱动器,k 和 q 的脉冲共用
            cell = lambda top, keep: replace(timing(top, 1, keep), w_row=None if w_row is None else w_row.view(a.Hv, a.dk))
            sim.gain_cell_kw = dict(sim.gain_cell_kw, shift=e.leak_shift if e.leak_shift_mem is None else e.leak_shift_mem, timing=(cell(L["k"], False), cell(L["q"], True), float(a.c_k)))
        attach(self.head_xb, "head.weight", self.sims[-1].levels["m2"] if self.sims[-1].digital_residual else self.head_cmp.levels, keep=False)
        if e.side and not e.emb_exact:
            t, n = timing(1, self.vocab, keep=False), e.emb_long
            self.emb_timing = replace(t, tau=t.tau / n, gap=t.gap / n, width=t.width / n, w_row=None if t.w_row is None else t.w_row / n)
        if e.cmp_noise:
            for sim in self.sims:
                for nn in sim.neu.values():
                    nn.noise_seed = next_seed()
            self.cmp_gen = torch.Generator(device=self.device).manual_seed(next_seed())

    def _embed(self, tok):
        e = self.emb_xb.noisy(self.emb_xb.W_eff[tok]) if self.emb_timing is None else self.emb_timing.one_row(self.emb_xb, tok)
        if self.q_emb is None:
            return e                                            # 累加器初值
        z = e - (0.0 if self.errors.emb_exact else self.errors.offset) * self.T   # 失调按满幅阈值 θ(= T 个计数)的比例
        if self.cmp_gen is not None and self.emb_timing is not None:          # 每个通道一排比较器,一次比完,共用一次噪声
            z = z + (self.errors.cmp_noise if self.errors.emb_cmp_noise is None else self.errors.emb_cmp_noise) * self.T * torch.randn(z.shape, generator=self.cmp_gen, device=z.device)
        if self.emb_timing is not None and self.errors.emb_ref and self.emb_timing.tau:
            z = z / (1.0 - tail(1, self.emb_timing.tau, self.emb_timing.gap)[1].item())
        return count_levels(z, self.T) if isinstance(self.q_emb, BinaryQuantizer) else count_levels(z, self.T) - count_levels(-z, self.T)

    def _adc(self, y):
        if self.errors.adc_bits is None:
            return y
        if self.errors.adc_fs in ("fixed", "topu"):
            lo, hi = self.adc_range
            if self.errors.adc_fs == "topu":
                m = y.amax(-1, keepdim=True)
                hi = torch.where(m > lo, m, torch.full_like(m, hi))
            top = 2 ** self.errors.adc_bits - 1
            lsb = (hi - lo) / top
            return lo + lsb * torch.clamp(torch.round((y - lo) / lsb), 0, top)
        n = 2 ** (self.errors.adc_bits - 1) - 1
        fs = y.abs().amax(-1, keepdim=True)
        if self.errors.adc_fs == "top":
            top = y.amax(-1, keepdim=True)
            fs = torch.where(top > 0, top, fs)
        lsb = fs.clamp(min=1e-12) / n
        return torch.clamp(torch.round(y / lsb), -n, n) * lsb

    def _wta(self, y):
        """赢者通吃:加上每一列的静态失调后最大的那一列为 1,其余为 0。"""
        win = (y + self.wta_offset).argmax(-1)
        return torch.nn.functional.one_hot(win, y.shape[-1]).to(y.dtype)

    def _tree(self, y):
        """两两比较:第 2k 路加上这个比较器的失调(和这一次的噪声)≥ 第 2k+1 路时第 2k 路赢(并列时下标小的赢,和 argmax 一样)。"""
        v, idx = y, torch.arange(y.shape[-1], device=y.device).expand(y.shape)
        for k, off in enumerate(self.tree):
            m = off.shape[0]
            a, b = v[..., 0:2 * m:2], v[..., 1:2 * m:2]
            d = a - b + off
            if self.tree_sigma:
                d = d + self.tree_sigma * torch.randn(d.shape, generator=self.tree_gen, device=d.device)
            first = d >= 0
            ia, ib = idx[..., 0:2 * m:2], idx[..., 1:2 * m:2]
            w = torch.where(first, a, b)
            if self.tree_pass is not None:
                w = w + self.tree_pass[k]
            v = torch.cat((w, v[..., 2 * m:]), -1)
            idx = torch.cat((torch.where(first, ia, ib), idx[..., 2 * m:]), -1)
        return torch.nn.functional.one_hot(idx[..., 0], y.shape[-1]).to(y.dtype)

    def init_state(self, B, device=None):
        return [sim.init_state(B, self.device) for sim in self.sims]

    @torch.no_grad()
    def step(self, tok, st, record=False):
        h = self._embed(tok)
        recs = []
        for i, sim in enumerate(self.sims):
            h, st[i], rec = sim.step(h, st[i], record=record)
            recs.append(rec)
        y = self.head_xb(h if self.head_cmp is None else self.head_cmp(h))
        if self.col_gain is not None:
            y = y * self.col_gain
        if self.tree is not None:
            return self._tree(y), st, recs
        return (self._adc(y) if self.wta_offset is None else self._wta(y)), st, recs

    @torch.no_grad()
    def forward(self, tokens):
        st = self.init_state(tokens.shape[0])
        outs = []
        for t in range(tokens.shape[1]):
            logits, st, _ = self.step(tokens[:, t], st)
            outs.append(logits)
        return torch.stack(outs, dim=1)

    __call__ = forward

    def generate(self, prefix, max_new):
        return greedy_generate(self, prefix, max_new)
