"""脉冲语言模型的参数 4 bit 量化:假量化(训练用)、直接量化(不训练)与整数码的导出 / 装载。

每个参数张量写成 w = n·s,n 是 4 bit 整数码,s 是整个张量共用的一个缩放系数("一个矩阵一个 s"):

  线性层权重、门的偏置   n ∈ {-7, ..., 7}(对称 int4,qmax = 7)。
                        比"每个忆阻器 16 级、差分对"(n ∈ {-15, ..., 15},qmax = 15)更严:int4 的电平是后者的子集,
                        所以 int4 成立时 16 级差分 crossbar 一定放得下。
  嵌入表                残差流本身是量化的模型(二值 binres、三值 ternres):查表后立刻过 q_emb,残差流只看得到
                        c = T·q_emb(e),c ∈ {0..T}(二值)或 {-T..T}(三值)。表里直接存 c,前向逐位不变,是无损的;
                        T = 8 的二值是 9 个电平,4 bit 装得下。训练时不需要假量化:q_emb 自己就是带代理梯度的量化器。
                        残差流是实值的模型(SpikingLM):与线性层一样做对称 int4。
  神经元阈值            每层一个标量。进 LIF 的电流是 s·(整数),所以只有 θ/s 起作用;θ/s(sn_pre 前面没有权重矩阵,用 θ 本身)
                        写成 m·2^e,m ∈ {8, ..., 15}(4 bit 尾数)。

s 大多不增加电路:线性层后面接 LIF 的,s 并进该层阈值;输出头贪心解码取 argmax,与 s 无关(束搜索和困惑度要用它,
是 ADC 之后的一个数字常数)。要单独实现的是门(sigmoid 之前)的模拟增益,权重与偏置各一个,每块四个;
残差流是实值的模型还多一个嵌入表的电荷比例。常数(leak 0.9、1/sqrt(dk)、alpha 的上下限)不是参数,不量化;
状态 S 与膜电位是模拟量,也不量化。

放到 16 级差分 crossbar 上时满量程要取 15·s(码 n 就编程成第 |n| 级):crossbar.quantize_weights 传 w_max = 15·s。
它和 circuit.CrossbarModel 的默认满量程是 max|W|,会把 int4 再量化一遍,权重就变了。

平局:权重是整数码时电流落在 s/T 的整数倍上,阈值 m·2^e·s 也在这些格点上,膜电位会恰好等于阈值,是否发放不能交给浮点舍入决定。
所以 (1) s 只留 8 bit 尾数,n·s·c 的乘加在 float32 里是精确的(泄漏、状态 S、sigmoid 仍有舍入,换精度或设备会差几个到几十个 token);(2) 阈值统一乘 (1 - 1e-5)(TIE_EPS),膜电位恰好等于阈值时发放。LIF 的复位量用的是同一个数,也带这个系数,
所以后面的 token 里有一部分平局因为带着上次复位的余量而不发放;要逐脉冲复现软件结果,比较和复位都得用 m·2^e·(1 - 1e-5)。
输出头:并列最大的 logit 是精确相等的,argmax 取下标最小的。电路里平局由噪声决定:阈值的平局用 tie 参数翻转约定来测,
输出头的并列由 experiments/quant4.py 的 head_ties 单独统计。

训练用的假量化是 LSQ(可学步长):前向 s·round(clamp(w/s, -qmax, qmax)),反向 round 直通、clamp 外权重梯度为 0;
步长存成 log_s(恒正),梯度乘 1/sqrt(N·qmax),免得它在梯度裁剪的总范数里占大头。
实现用 torch 的 parametrize 挂在现有模块的 weight / bias / log_thr 上,不改模型代码。
"""
import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from dataclasses import dataclass

from snn_spec.binary_residual import BinaryQuantizer
from snn_spec.circuit import program_pair

QMAX_INT4 = 7              # 对称 int4
QMAX_PAIR16 = 15           # 差分对、每个器件 16 级(experiments/spice/crossbar.py 的 LEVELS = 16)
THR_MANT_BITS = 4
SCALE_MANT_BITS = 8
TIE_EPS = 1e-5             # 阈值的相对偏移;正 = 相等时发放


# ----------------------------------------------------------------------------- 取整与步长

def round_ste(x):
    return torch.round(x).detach() + (x - x.detach())       # 加的一项数值恒为 0,取整后的值是精确的整数


def fake_quant(w, s, qmax):
    """s·round(clamp(w/s, -qmax, qmax))。对 w 直通(夹住的为 0),对 s 的梯度就是 LSQ 的公式。"""
    return round_ste(torch.clamp(w / s, -qmax, qmax)) * s


def codes_of(w, s, qmax):
    return torch.round(torch.clamp(w / s, -qmax, qmax)).to(torch.int8)


@torch.no_grad()
def mse_step(w, qmax, n_grid=200):
    """使 ||w - fake_quant(w, s)||² 最小的 s:在 (0.02 … 1)·max|w|/qmax 上对数扫描。全零张量返回 1。"""
    top = w.abs().max().item()
    if top == 0:
        return 1.0
    best, best_s = math.inf, top / qmax
    for r in torch.logspace(math.log10(0.02), 0.0, n_grid).tolist():
        s = r * top / qmax
        err = (w - torch.clamp(torch.round(w / s), -qmax, qmax) * s).pow(2).sum().item()
        if err < best:
            best, best_s = err, s
    return best_s


def max_step(w, qmax):
    """最大绝对值映射到 qmax(crossbar.quantize_weights 的做法)。"""
    top = w.abs().max().item()
    return top / qmax if top > 0 else 1.0


STEP_INIT = {"mse": mse_step, "max": max_step}


def mantissa_round(x, bits=THR_MANT_BITS):
    """正数 x → 最近的 m·2^e,m ∈ [2^(bits-1), 2^bits - 1]。返回 (值, m, e),后两个是整数张量。"""
    e = torch.floor(torch.log2(x)) - (bits - 1)
    m = torch.round(x / 2.0 ** e)
    over = m >= 2 ** bits                                   # 进位:16·2^e = 8·2^(e+1)
    m, e = torch.where(over, m / 2, m), torch.where(over, e + 1, e)
    return m * 2.0 ** e, m.to(torch.int64), e.to(torch.int64)


def log_threshold(m, e, unit, tie=TIE_EPS):
    """θ = m·2^e·unit → log_thr(float32)。训练、取下、重建都走这一个函数;内部用 float64 再取整,
    免得 CPU 与 GPU 的 float32 log 末位不同。"""
    as_f = lambda x: torch.as_tensor(x, dtype=torch.float64)
    return ((as_f(m) * 2.0 ** as_f(e) * as_f(unit)).log() - tie).float()


# ----------------------------------------------------------------------------- parametrize 用的模块

@dataclass(frozen=True)
class TrainNoise:
    """微调时注入的器件误差(设计 docs/superpowers/specs/2026-12-15-noise-aware-4bit-design.md)。只在 model.training 时生效。
    prog、sigma:编程误差,见 snn_spec.circuit.program_pair("abs" 时 sigma 是电导窗的比例,文献曲线时是倍数);
    read:读噪声(乘在线性层输出上);offset:比较器失调占满幅阈值的比例。"""
    prog: str = "abs"
    sigma: float = 0.02
    read: float = 0.01
    offset: float = 0.02


class WeightFakeQuant(nn.Module):
    """挂在 weight / bias 上:输入是浮点潜变量,输出 n·s。noise 不为 None 且在训练模式时输出 (n + δ)·s,
    δ 是编程误差(每次前向抽一次,整个 batch、所有 token 共用);对潜变量直通,对 s 的梯度包含 δ。"""

    def __init__(self, w, qmax=QMAX_INT4, init="mse"):
        super().__init__()
        self.noise = None
        self.fixed = None          # 逐芯片微调:已编程、读回的实际值(权重单位);不为 None 时前向直接给它(不量化、不注入)
        self.qmax = int(qmax)
        self.log_s = nn.Parameter(torch.tensor(math.log(STEP_INIT[init](w.detach(), self.qmax)),
                                               dtype=w.dtype, device=w.device))
        self.grad_scale = 1.0 / math.sqrt(w.numel() * self.qmax)

    @property
    def step(self):
        """8 bit 尾数的步长;对 log_s 的梯度按直通算,再乘 grad_scale。"""
        s = self.log_s.exp()
        with torch.no_grad():
            q = mantissa_round(s, SCALE_MANT_BITS)[0]
        return q + (s - s.detach()) * self.grad_scale

    def forward(self, w):
        if self.fixed is not None:
            return self.fixed
        s = self.step
        q = fake_quant(w, s, self.qmax)
        if self.noise is None or not self.training:
            return q
        with torch.no_grad():
            n = torch.round(torch.clamp(w / s, -self.qmax, self.qmax))
            delta = program_pair(n, float(self.qmax), self.noise.sigma, self.noise.prog) - n
        return q + delta * s


class ThresholdFakeQuant(nn.Module):
    """挂在 log_thr 上:θ/s → m·2^e(4 bit 尾数),s 是前面那个权重矩阵的步长(没有就是 1)。直通梯度。"""

    def __init__(self, weight_quant=None, bits=THR_MANT_BITS, tie=TIE_EPS):
        super().__init__()
        self._wq = (weight_quant,)                          # 放进元组,不注册成子模块(步长归权重管)
        self.bits, self.tie = bits, tie

    @torch.no_grad()
    def quantise(self, log_thr):
        """-> (m, e, unit):θ = m·2^e·unit。"""
        unit = self._wq[0].step.detach() if self._wq[0] is not None else torch.ones_like(log_thr)
        _, m, e = mantissa_round(log_thr.exp() / unit, self.bits)
        return m, e, unit

    def forward(self, log_thr):
        with torch.no_grad():
            q = log_threshold(*self.quantise(log_thr), self.tie)
        return q + (log_thr - log_thr.detach())


# ----------------------------------------------------------------------------- 找出要量化的张量

def emb_quantizer(model):
    """残差流本身量化的模型返回 q_emb,实值残差的返回 None。"""
    return getattr(model, "q_emb", None)


def weight_tensors(model):
    """[(名字, 模块, 张量名)]:全部线性层的 weight / bias;实值残差模型再加嵌入表。"""
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            out.append((f"{name}.weight", mod, "weight"))
            if mod.bias is not None:
                out.append((f"{name}.bias", mod, "bias"))
    if emb_quantizer(model) is None:
        out.insert(0, ("emb.weight", model.emb, "weight"))
    return out


def threshold_tensors(model):
    """[(名字, 持有 log_thr 的模块, 前面的线性层或 None)]。合并处固定为 1 的阈值不是参数,不在内;
    q_emb 的阈值在导出成计数码之后就不存在了,也不在内。"""
    out = []
    for i, blk in enumerate(model.blocks):
        a, f = blk.attn, blk.ffn
        pts = [("sn_q", a.sn_q, a.Wq), ("sn_k", a.sn_k, a.Wk), ("sn_v", a.sn_v, a.Wv), ("sn_pre", a.sn_pre, None),
               ("sn_out", a.sn_out, a.Wo), ("sn_1", f.sn_1, f.W1), ("sn_3", f.sn_3, f.W3), ("sn_2", f.sn_2, f.W2)]
        out += [(f"blocks.{i}.{n}", lif._thr, lin) for n, lif, lin in pts]
        for n in ("q_in1", "q_in2"):                        # 实值残差模型的块入口量化器,作用在实值 h 上
            if hasattr(blk, n):
                out.append((f"blocks.{i}.{n}", getattr(blk, n), None))
    if hasattr(model, "q_out"):
        out.append(("q_out", model.q_out, None))
    return out


def group_of(name):
    """消融用的分组:emb / head / gates / gdn / ffn。"""
    if name.startswith("emb"):
        return "emb"
    if name.startswith("head"):
        return "head"
    if ".gates." in name:
        return "gates"
    return "gdn" if ".attn." in name else "ffn"


GROUPS = ("emb", "head", "gates", "gdn", "ffn")


# ----------------------------------------------------------------------------- 挂上 / 取下假量化

def count_levels(z, T):
    """嵌入表之后的比较器组:z(以计数为单位)>= j - 1/2 的个数 / T,j = 1..T。"""
    j = torch.arange(1, T + 1, device=z.device, dtype=z.dtype) - 0.5
    return (z.unsqueeze(-1) >= j).to(z.dtype).mean(-1)


def add_train_noise(model, noise, emb_table=True):
    """给已经 attach 的模型加上训练时的误差注入,返回钩子句柄(bake 会清掉)。
    emb_table = False:残差量化模型不在 q_emb 上挂嵌入表的注入(嵌入表已编程、由调用者换成读回值时用)。"""
    handles = []
    for _, mod, attr in weight_tensors(model):
        if parametrize.is_parametrized(mod, attr):
            mod.parametrizations[attr][0].noise = noise

    def read_hook(mod, args, out):
        return out * (1.0 + noise.read * torch.randn_like(out)) if mod.training and noise.read else out

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(read_hook))
    q = emb_quantizer(model)
    if q is not None and emb_table:
        def table_hook(mod, args, out):                     # out = c/T;换成带误差的表读出来的计数,梯度直通
            if not mod.training:
                return out
            T = mod.levels
            with torch.no_grad():
                c = torch.round(out * T)
                z = program_pair(c, float(T), noise.sigma, noise.prog)
                z = z * (1.0 + noise.read * torch.randn_like(z)) - noise.offset * T
                y = count_levels(z, T) if isinstance(mod, BinaryQuantizer) else count_levels(z, T) - count_levels(-z, T)
            return y + (out - out.detach())
        handles.append(q.register_forward_hook(table_hook))
    elif q is None:
        def offset_hook(mod, args):
            return (args[0] - noise.offset * mod.thr.detach(),) if mod.training else None
        for mod in [getattr(b, n) for b in model.blocks for n in ("q_in1", "q_in2")] + [model.q_out]:
            handles.append(mod.register_forward_pre_hook(offset_hook))
    model._noise_handles = handles
    return handles


def attach(model, qmax=QMAX_INT4, init="mse", groups=GROUPS, thresholds=True, tie=TIE_EPS, noise=None):
    """给 model 挂上假量化(就地),返回 model。之后 model.parameters() 是浮点潜变量、log_s 与 log_thr,直接可训练。
    forward 包了一层 parametrize.cached():一次前向里每个权重只量化一次(逐 token 的循环会反复读 weight)。"""
    for name, mod, attr in weight_tensors(model):
        if group_of(name) in groups:
            parametrize.register_parametrization(mod, attr, WeightFakeQuant(getattr(mod, attr), qmax, init))
    if thresholds:
        for _, holder, lin in threshold_tensors(model):
            wq = lin.parametrizations.weight[0] if lin is not None and parametrize.is_parametrized(lin, "weight") else None
            parametrize.register_parametrization(holder, "log_thr", ThresholdFakeQuant(wq, tie=tie))
    plain_forward = type(model).forward

    def forward(tokens, record=False):
        with parametrize.cached():
            return plain_forward(model, tokens, record=record)

    model.forward = forward
    if noise is not None:
        add_train_noise(model, noise)
    return model


@torch.no_grad()
def snap_embedding(model):
    """量化残差模型:把嵌入表换成计数码对应的值,前向逐位不变。返回码 c(int8)。
    q_emb 判的是 |e| >= j·θ/T,所以存 (|c| + 1/2)·θ/T,离两侧阈值各半格;c = 0 存 0。"""
    q = emb_quantizer(model)
    T = q.levels
    c = torch.round(q(model.emb.weight) * T)
    model.emb.weight.copy_(torch.sign(c) * (c.abs() + 0.5) * q.thr / T)
    return c.to(torch.int8)


@torch.no_grad()
def bake(model):
    """取下假量化,把量化后的值写进普通的 weight / bias / log_thr。之后 state_dict 的键与原模型相同,
    beam_eval、energy_estimate 能照常装载(行为级电路只支持实值残差模型,且见文件开头关于满量程的说明)。返回整数码 dict(见 export_codes 的说明)。"""
    for h in model.__dict__.pop("_noise_handles", []):     # 先关掉误差注入,免得噪声被写进权重
        h.remove()
    codes = {}
    for name, mod, attr in weight_tensors(model):
        if parametrize.is_parametrized(mod, attr):
            mod.parametrizations[attr][0].noise = None
            wq = mod.parametrizations[attr][0]
            w = mod.parametrizations[attr].original
            codes[name] = dict(codes=codes_of(w, wq.step, wq.qmax).cpu(), scale=wq.step.item(), qmax=wq.qmax)
    for name, holder, lin in threshold_tensors(model):
        if parametrize.is_parametrized(holder, "log_thr"):
            m, e, unit = holder.parametrizations.log_thr[0].quantise(holder.parametrizations.log_thr.original)
            codes[f"{name}.thr"] = dict(mantissa=int(m), exponent=int(e), unit=float(unit))
            rebuilt = log_threshold(int(m), int(e), float(unit), holder.parametrizations.log_thr[0].tie)
            assert rebuilt.item() == holder.log_thr.item(), f"{name}: 由 (m, e, unit) 重建的阈值与模型用的不同"
    for mod in list(model.modules()):
        if parametrize.is_parametrized(mod):
            for attr in list(mod.parametrizations):
                parametrize.remove_parametrizations(mod, attr, leave_parametrized=True)
    model.__dict__.pop("forward", None)
    if emb_quantizer(model) is not None:
        q = emb_quantizer(model)
        c = snap_embedding(model)
        codes["emb.weight"] = dict(codes=c.cpu(), scale=q.thr.item() / q.levels, qmax=q.levels,
                                   signed=not isinstance(q, BinaryQuantizer))
    return codes


def ptq(model, qmax=QMAX_INT4, init="mse", groups=GROUPS, thresholds=True, tie=TIE_EPS):
    """直接量化(不训练):挂上再取下。返回整数码。"""
    return bake(attach(model, qmax, init, groups, thresholds, tie))


# ----------------------------------------------------------------------------- 整数码 → 模型,打包

def pack4(codes):
    """int8 码(-8 … 15 之内)→ 每字节两个 4 bit。负数按补码存。"""
    flat = codes.flatten().to(torch.int16) & 0xF
    if flat.numel() % 2:
        flat = torch.cat([flat, flat.new_zeros(1)])
    return (flat[0::2] | (flat[1::2] << 4)).to(torch.uint8)


def unpack4(packed, shape, signed=True):
    p = packed.to(torch.int16)
    flat = torch.stack([p & 0xF, p >> 4], dim=1).flatten()[:math.prod(shape)]
    if signed:
        flat = torch.where(flat >= 8, flat - 16, flat)
    return flat.to(torch.int8).view(shape)


def export_codes(codes):
    """bake / ptq 返回的整数码 → 可 torch.save 的打包形式。每项:
    权重、偏置、嵌入:packed(每字节两个码)、shape、signed、scale;阈值:mantissa(4 bit)、exponent、unit。"""
    out = {}
    for name, c in codes.items():
        if "codes" in c:
            signed = c.get("signed", True)
            lo, hi = int(c["codes"].min()), int(c["codes"].max())
            if not (-8 <= lo and hi <= 7 if signed else 0 <= lo and hi <= 15):
                raise ValueError(f"{name}: codes [{lo}, {hi}] do not fit {'signed' if signed else 'unsigned'} 4 bit")
            out[name] = dict(packed=pack4(c["codes"]), shape=tuple(c["codes"].shape), signed=signed, scale=c["scale"])
        else:
            out[name] = dict(c)
    return out


@torch.no_grad()
def load_codes(model, packed, tie=TIE_EPS):
    """只用打包的 4 bit 码、每张量一个 scale 和阈值的 (m, e) 重建 model 的全部参数(就地)。
    model 是同结构的新模型;packed 没有覆盖到的可训练参数会报错。tie 取 -TIE_EPS 就是"相等时不发放",用来测平局的影响。"""
    done = set()
    for name, c in packed.items():
        if "packed" not in c:
            continue
        n = unpack4(c["packed"], c["shape"], c["signed"]).float()
        mod_name, attr = name.rsplit(".", 1)
        p = getattr(model.get_submodule(mod_name), attr)
        if name == "emb.weight" and emb_quantizer(model) is not None:
            q = emb_quantizer(model)
            q.log_thr.fill_(math.log(c["scale"] * q.levels))
            p.copy_(torch.sign(n) * (n.abs() + 0.5) * c["scale"])
            done.add("q_emb.log_thr")
        else:
            p.copy_(n * c["scale"])
        done.add(name)
    for name, holder, _ in threshold_tensors(model):
        c = packed.get(f"{name}.thr")
        if c is None:                                       # 阈值没量化的消融:交给最后的检查报错
            continue
        holder.log_thr.copy_(log_threshold(c["mantissa"], c["exponent"], c["unit"], tie))
        done.add(next(n for n, p in model.named_parameters() if p is holder.log_thr))
    missing = [n for n, p in model.named_parameters() if p.requires_grad and n not in done]
    if missing:
        raise ValueError(f"packed codes do not cover {missing}")
    return model


def storage_bits(packed):
    """{weights, scales, thresholds}:码、每张量一个 32 bit 缩放系数、阈值(4 bit 尾数 + 8 bit 指数)各占多少 bit,以及参数个数。"""
    w = [c for c in packed.values() if "packed" in c]
    t = [c for c in packed.values() if "mantissa" in c]
    return dict(n_weights=sum(math.prod(c["shape"]) for c in w), weights=4 * sum(math.prod(c["shape"]) for c in w),
                scales=32 * len(w), n_thresholds=len(t), thresholds=12 * len(t))
