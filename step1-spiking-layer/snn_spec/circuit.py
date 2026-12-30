"""行为级电路原语与按 φ0–φ8 相位表执行的行为级仿真器(S1.2、S1.3、S2.3)。

每个原语都有一组"理想参数",在理想参数下整个仿真器与 S0.9 的软件层逐脉冲一致;
Stage 1 用 SPICE 标定出的参数替换理想参数,得到带物理非理想性的仿真器。
"""
import math
import torch

from .aging import aged
from .delay import shifted
from .gdn import ExternalGates
from .neurons import BinaryLIF


def alpha_from_tgap(t_gap, tau_leak):
    """gain cell 的衰减门:alpha = exp(-t_gap / tau_leak),tau_leak 由泄漏管栅压设定。"""
    return math.exp(-t_gap / tau_leak)


# ----------------------------------------------------------------------------- 神经元模型

def _level_count(U, theta, levels):
    """(1/T) Σ_{j=1..T} 1[U >= j·theta/T]:T 个子时隙里每次 U >= theta/T 就发一个脉冲并减 theta/T,
    子时隙间不泄漏,总数等于这个计数。比较的算式与 snn_spec.neurons.level_steps 完全相同,逐位一致。"""
    j = torch.arange(1, levels + 1, device=U.device, dtype=U.dtype) / levels
    return (U.unsqueeze(-1) - theta * j >= 0).to(U.dtype).mean(-1)


def _fire(U, theta, ternary, levels=1):
    if levels == 1:
        if ternary:
            return (U >= theta).float() - (U <= -theta).float()
        return (U >= theta).float()
    if ternary:
        return _level_count(U, theta, levels) - _level_count(-U, theta, levels)
    return _level_count(U, theta, levels)


class IdealLIFModel:
    """S0.9 的 LIF(减阈值软复位、无不应期),作为行为级仿真器的理想神经元。接口与 DMNeuronModel 相同。
    levels=T:每 token 最多 T 个脉冲(token 内 T 个子时隙,每次 U >= thr/T 发放并减 thr/T),输出 c/T。"""

    def __init__(self, thr, leak, ternary=False, levels=1):
        self.thr, self.leak, self.ternary = float(thr), float(leak), bool(ternary)
        self.levels = int(levels)

    def init_state(self, shape, device="cpu"):
        return dict(U=torch.zeros(shape, device=device))

    def step(self, I, st):
        U = self.leak * st["U"] + I
        S = _fire(U, self.thr, self.ternary, self.levels)
        return S, dict(U=U - self.thr * S)


class MismatchLIFModel:
    """IdealLIFModel 加静态的阈值失配:每个神经元(三值时正、负支路各自)的阈值是 thr·(1 + sigma·ε),发放与复位用同一个值。
    第一次 init_state 时按神经元个数抽样,之后固定(同一块芯片)。sigma = 0 时与 IdealLIFModel 相同。
    和延迟有关的三项(默认 0,见 snn_spec.delay):short 每次减阈值少减的比例(没减完就进了下一次比较);
    noise 每次比较的随机噪声(标准差,以 thr 为 1;每个子时隙各抽一次);shift 泄漏窗长了多少个 RC;
    rest 晚到的电荷过一个子时隙(比一次、减一次)还剩多少没到(1 = 比较不花时间,全在比完之后才到)。"""

    def __init__(self, thr, leak, ternary=False, levels=1, sigma=0.0, seed=0, short=0.0, noise=0.0, noise_seed=0, shift=0.0, rest=1.0):
        self.thr, self.leak, self.ternary, self.levels = float(thr), shifted(float(leak), shift), bool(ternary), int(levels)
        self.sigma, self.seed, self.th = float(sigma), int(seed), None
        self.short, self.noise, self.noise_seed, self.gen = float(short), float(noise), int(noise_seed), None
        self.rest = float(rest)

    def init_state(self, shape, device="cpu"):
        if self.th is None:
            gen = torch.Generator(device=device).manual_seed(self.seed)
            eps = torch.randn((2, shape[-1]), generator=gen, device=device)
            self.th = self.thr * (1.0 + self.sigma * eps).clamp(min=0.05)
        return dict(U=torch.zeros(shape, device=device))

    def _count(self, U, th):
        j = torch.arange(1, self.levels + 1, device=U.device, dtype=U.dtype)
        j = (1.0 + (j - 1.0) * (1.0 - self.short)) / self.levels if self.short else j / self.levels      # 前 j − 1 次每次只减了 1 − short
        return (U.unsqueeze(-1) - th.unsqueeze(-1) * j >= 0).to(U.dtype).mean(-1)

    def _slots(self, U, late=None):
        """逐个子时隙算:每次比较各抽一次噪声,过了就发一个脉冲、减一次阈值;late 是第一次比较时还没到的电荷,边比边到。"""
        if self.gen is None:
            self.gen = torch.Generator(device=U.device).manual_seed(self.noise_seed)
        S, T = torch.zeros_like(U), self.levels
        for j in range(T):
            if j and late is not None:
                U, late = U + late * (1.0 - self.rest), late * self.rest
            z = U + self.noise * self.thr * torch.randn(U.shape, generator=self.gen, device=U.device) if self.noise else U
            up = (z - self.th[0] / T >= 0).to(U.dtype)
            dn = (-z - self.th[1] / T >= 0).to(U.dtype) if self.ternary else torch.zeros_like(up)
            U = U - (1.0 - self.short) * (self.th[0] * up - self.th[1] * dn) / T
            S = S + (up - dn)
        return S / T, dict(U=U if late is None else U + late)

    def step(self, I, st, late=None):
        """late:比较开始时还没到、之后留在膜电容上的电荷(None = 没有)。"""
        U = self.leak * st["U"] + I
        if self.noise or (late is not None and self.rest < 1.0):
            return self._slots(U, late)
        S, st = self._at_once(U)
        if late is not None:
            st["U"] = st["U"] + late
        return S, st

    def _at_once(self, U):
        pos = self._count(U, self.th[0])
        cut = 1.0 - self.short
        if not self.ternary:
            return pos, dict(U=U - self.th[0] * pos * cut if self.short else U - self.th[0] * pos)
        neg = self._count(-U, self.th[1])
        if self.short:
            return pos - neg, dict(U=U - cut * (self.th[0] * pos - self.th[1] * neg))
        return pos - neg, dict(U=U - self.th[0] * pos + self.th[1] * neg)


class DMNeuronModel:
    """S1.2 的六参数状态模型 (beta_m, g_m, theta, U_hold, rho, n_ref):
        U_t = beta_m U_{t-1} + g_m I_t;  S_t = 1[c_{t-1} = 0] · fire(U_t)
        发放时 U_t <- U_hold·sign(S_t) + rho (U_t - theta·sign(S_t)),c_t <- n_ref;否则 c_t <- max(c_{t-1}-1, 0)
    复位律的物理图像:器件导通把膜电容放电到保持电压 U_hold 后关断,越阈的剩余部分 (U_t - theta) 中有比例 rho
    在周期剩余时间里继续积分进来。rho = 0 为硬复位到 U_hold;rho = 1、U_hold = 0 即"减阈值"软复位。
    三值神经元的负支路对称。"""

    def __init__(self, beta_m, g_m, theta, U_hold, rho, n_ref, ternary=False):
        self.beta_m, self.g_m, self.theta = float(beta_m), float(g_m), float(theta)
        self.U_hold, self.rho, self.n_ref = float(U_hold), float(rho), int(n_ref)
        self.ternary = bool(ternary)

    def init_state(self, shape, device="cpu"):
        return dict(U=torch.zeros(shape, device=device), c=torch.zeros(shape, dtype=torch.long, device=device))

    def step(self, I, st):
        U = self.beta_m * st["U"] + self.g_m * I
        c = st["c"]
        S = _fire(U, self.theta, self.ternary) * (c == 0).float()
        fired = S != 0
        sgn = torch.sign(S)
        U = torch.where(fired, self.U_hold * sgn + self.rho * (U - self.theta * sgn), U)
        c = torch.where(fired, torch.full_like(c, self.n_ref), (c - 1).clamp(min=0))
        return S, dict(U=U, c=c)


def _robust_lstsq(A, b, k=5.0):
    """两遍最小二乘:第一遍拟合后剔除 |残差| > k·MAD 的样本再拟合一遍(边界采样落在放电中途的少数周期是离群点)。"""
    x = torch.linalg.lstsq(A, b.unsqueeze(1)).solution.squeeze(1)
    r = (A @ x - b).abs()
    mad = r.median().item()
    keep = r <= k * max(mad, 1e-9)
    if keep.sum() >= A.shape[1] + 1 and keep.sum() < len(b):
        x = torch.linalg.lstsq(A[keep], b[keep].unsqueeze(1)).solution.squeeze(1)
    return x.tolist()


def _best_threshold(mag, fired):
    """在候选阈值里选使 `fire ⇔ |U_pre| >= theta` 分类错误最少的那个,取相邻样本的中点。"""
    vals, order = torch.sort(mag)
    f = fired[order].double()
    n = len(vals)
    cum_f = torch.cat([torch.zeros(1, dtype=torch.double), torch.cumsum(f, 0)])          # 位置 j 之前发放的个数
    cum_nf = torch.cat([torch.zeros(1, dtype=torch.double), torch.cumsum(1 - f, 0)])
    err = cum_f[:n + 1] + (cum_nf[n] - cum_nf[:n + 1])                                   # 阈值放在位置 j
    j = int(torch.argmin(err).item())
    if j == 0:
        return vals[0].item() - 1e-6
    if j >= n:
        return vals[-1].item() + 1e-6
    return 0.5 * (vals[j - 1].item() + vals[j].item())


def fit_dm_neuron(I, U, S, ternary=False, n_ref_max=8):
    """S1.2 的拟合:I: [T, N] 每周期一个电流值;U: [T+1, N] 周期边界上的膜电压;S: [T, N] 发放事件。
    返回六参数字典。非发放步做线性最小二乘得 (beta_m, g_m);n_ref 取最小发放间隔减一;
    theta 在非不应期样本上按"fire ⇔ |U_pre| >= theta"分类错误最少来选;最小二乘均为剔除离群点的两遍拟合;
    发放步按 U_next·sgn = (U_hold - rho·theta) + rho·(U_pre·sgn) 做线性最小二乘得 (rho, U_hold)。"""
    I, U, S = I.double(), U.double(), S.double()
    U_prev, U_next = U[:-1], U[1:]
    T, N = S.shape
    fired = S != 0
    # 1) beta_m, g_m
    m = ~fired
    A = torch.stack([U_prev[m], I[m]], dim=1)
    beta_m, g_m = _robust_lstsq(A, U_next[m])
    U_pre = beta_m * U_prev + g_m * I
    # 2) n_ref:最小发放间隔 - 1
    n_ref = 0
    isis = []
    for j in range(N):
        t = torch.nonzero(fired[:, j]).squeeze(1)
        if len(t) > 1:
            isis.append((t[1:] - t[:-1]).min().item())
    if isis:
        n_ref = max(0, min(min(isis) - 1, n_ref_max))
    # 3) theta:排除不应期内的步
    refr = torch.zeros_like(fired)
    for d in range(1, n_ref + 1):
        refr[d:] |= fired[:-d]
    mag = U_pre.abs()
    theta = _best_threshold(mag[~refr], fired[~refr]) if fired.any() else mag.max().item() + 1e-6
    # 4) rho, U_hold(发放步:U_next·sgn = (U_hold - rho·theta) + rho·U_pre·sgn)
    sgn = torch.sign(S[fired])
    A2 = torch.stack([torch.ones_like(sgn), U_pre[fired] * sgn], dim=1)
    a, rho = _robust_lstsq(A2, U_next[fired] * sgn)
    U_hold = a + rho * theta
    return dict(beta_m=beta_m, g_m=g_m, theta=theta, U_hold=U_hold, rho=rho, n_ref=int(n_ref))


# ----------------------------------------------------------------------------- gain cell 阵列

class GainCellArray:
    """3T1C gain cell 阵列承载状态 S: [B, H, dk, dv]。按相位工作:
        phi1_decay:泄漏窗,S <- S·alpha^f_pre(f_pre = leak_before_retrieve,规范为 1)
        phi3_retrieve:r = S^T k;phi4_write:S <- S + k Δv^T;phi5_readout:o = S^T q
        end_of_cycle:S <- S·alpha^(1-f_pre)·eps_hold(写入后仍在泄漏的部分,规范为 0)
    retrieve_before_decay=True 表示检索发生在泄漏窗之前(形式 B 的时序错误)。
    write_err、read_err 为相对误差的标准差;eps_hold 为 φ2–φ8 期间的本征保持因子。
    timing = (k 的 Timing, q 的 Timing, k 的单位):延迟(见 snn_spec.delay),检索晚到的丢掉(采样保持),读出晚到的放在 deferred,
    写入晚到的在读出时还没到、之后补上;shift:泄漏窗长了多少个 RC。"""

    def __init__(self, B, H, dk, dv, leak_before_retrieve=1.0, retrieve_before_decay=False,
                 write_err=0.0, read_err=0.0, eps_hold=1.0, seed=0, device="cpu", timing=None, shift=0.0):
        self.timing, self.shift, self.deferred = timing, float(shift), None
        self.shape = (B, H, dk, dv)
        self.f_pre = float(leak_before_retrieve)
        self.retrieve_before_decay = bool(retrieve_before_decay)
        self.write_err, self.read_err, self.eps_hold = float(write_err), float(read_err), float(eps_hold)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.device = device
        self.reset()

    def reindex(self, idx):
        """batch 维按 idx 重排(束搜索、批量生成用);噪声生成器沿用。"""
        self.S = self.S.index_select(0, idx)
        return self

    def reset(self, S0=None):
        self.S = torch.zeros(self.shape, device=self.device) if S0 is None else S0.detach().clone().to(self.device)

    def _noise(self, x, sigma):
        if sigma == 0.0:
            return x
        return x * (1.0 + sigma * torch.randn(x.shape, generator=self.gen, device=self.gen.device).to(x.device))

    def phi1_decay(self, alpha):
        self.S = self.S * alpha[..., None, None] ** self.f_pre

    def phi3_retrieve(self, k):
        return self._noise(torch.einsum("bhij,bhi->bhj", self.S, k), self.read_err)

    def phi4_write(self, k, dv):
        self.S = self.S + self._noise(torch.einsum("bhi,bhj->bhij", k, dv), self.write_err)

    def phi5_readout(self, q):
        return self._noise(torch.einsum("bhij,bhi->bhj", self.S, q), self.read_err)

    def end_of_cycle(self, alpha):
        self.S = self.S * (alpha[..., None, None] ** (1.0 - self.f_pre)) * self.eps_hold

    def cycle(self, k, v, q, alpha, beta):
        """一个 token 周期里与状态阵列有关的全部相位。返回 (o, S)。"""
        alpha = shifted(alpha, self.shift)
        if self.timing is not None:
            return self._timed_cycle(k, v, q, alpha, beta)
        if self.retrieve_before_decay:
            r = self.phi3_retrieve(k)
            self.phi1_decay(alpha)
        else:
            self.phi1_decay(alpha)
            r = self.phi3_retrieve(k)
        self.phi4_write(k, beta[..., None] * (v - r))
        o = self.phi5_readout(q)
        self.end_of_cycle(alpha)
        return o, self.S.clone()

    def _timed_cycle(self, k, v, q, alpha, beta):
        """同 cycle(先衰减再检索),k、q 的脉冲有宽度误差,电荷晚到。"""
        if self.retrieve_before_decay:
            raise ValueError("延迟只支持先衰减再检索")
        tk, tq, unit = self.timing
        (k, k_late), (q, q_late) = tk.shape(k, unit), tq.shape(q)
        self.phi1_decay(alpha)
        r = self.phi3_retrieve(k)
        if k_late is not None:
            r = r - torch.einsum("bhij,bhi->bhj", self.S, k_late)
        dv = beta[..., None] * (v - r)
        self.phi4_write(k, dv)
        done = self.S
        if k_late is not None:
            self.S = done - torch.einsum("bhi,bhj->bhij", k_late, dv)
        o = self.phi5_readout(q)
        self.deferred = None
        if q_late is not None:
            late = torch.einsum("bhij,bhi->bhj", self.S, q_late)
            o, self.deferred = o - late, late if tq.keep else None
        self.S = done
        self.end_of_cycle(alpha)
        return o, self.S.clone()


# ----------------------------------------------------------------------------- crossbar、比较器、锁存

G_OFF_RATIO = 1.0 / 99.0            # G_off / (G_on − G_off),G_on = 100 µS、G_off = 1 µS
# 文献器件的编程误差标准差:多项式(自变量 g/g_max,常数项在前,单位 µS)与拟合用的 g_max。抄自 IBM AIHWKit 源码
# inference/noise/{pcm,reram}.py(注明出处为 Nandakumar et al. ICECS 2019;Wan et al. Nature 2022),原论文没有核对。
PROG_CURVES = {"pcm": ((0.26348, 1.9650, -1.1731), 25.0),
               "rram_1s": ((0.348, 16.030, -43.853, 45.393, -16.815), 40.0),
               "rram_1d": ((0.701, 22.086, -50.773, 47.095, -16.458), 40.0),
               "hermes": ((0.15781817, 2.32443916, -2.16310839, 0.68841818), 10.35),     # AIHWKit HermesNoiseModel,一个器件
               "hermes2": ((0.16603222, 4.71806468, -8.48101252, 4.68961419), 20.7),     # 同上,每个极性两个器件(num_devices = 2)
               "cmo": ((0.00081107, 0.106879), 100.0)}                                   # AIHWKit ReRamCMONoiseModel,0.2% 接受范围
AGE_SEED = 1 << 31                       # 漂移的随机数和编程、读噪声的错开;CPU 的发生器只用种子的低 32 位,不能更大


def program_pair(n, n_full, sigma, prog, stuck=0.0, gen=None, stuck_comp=False, split=False):
    """一对差分器件编程成码 n 之后实际的码(以一级 ΔG 为单位,浮点)。参数含义见 CrossbarModel 的"按器件建模"。
    split = True 时返回两只器件各自的电导 (g⁺, g⁻)(差就是默认的返回值,随机数的抽法相同)。
    电路评估(CrossbarModel)与带误差的微调(toy_demo.weight_quant)共用这一个函数。
    stuck_comp:编程前已知坏点(写-校验时读出),一只器件卡住时把另一只的目标改成"卡住的电导 ∓ n"(截在电导窗内),
    再照常加编程误差;两只都卡住时没法补。随机数的抽法与不补偿时不同(只在坏点不为 0 时生效)。"""
    g_off = n_full * G_OFF_RATIO
    g_on = n_full + g_off

    def write(g, e):
        if prog == "rel":
            g = g * (1.0 + e)
        elif prog == "abs":
            g = g + n_full * e
        else:
            coeff, g_ref = PROG_CURVES[prog]
            x = (g / g_on).clamp(max=1.0)
            g = g + e * g_on * sum(c * x ** i for i, c in enumerate(coeff)) / g_ref
        return g.clamp(min=0.0)

    def cell(level):
        g = write(level + g_off, torch.randn(level.shape, generator=gen, device=level.device) * sigma)
        if stuck:
            u = torch.rand(g.shape, generator=gen, device=g.device)
            g = torch.where(u < stuck / 2, torch.full_like(g, g_on), torch.where(u < stuck, torch.full_like(g, g_off), g))
        return g

    if not (stuck and stuck_comp):
        g_p = cell(n.clamp(min=0))
        g_n = cell((-n).clamp(min=0))
        return (g_p, g_n) if split else g_p - g_n
    draw = lambda f: f(n.shape, generator=gen, device=n.device)
    e_p, e_n, u_p, u_n = draw(torch.randn) * sigma, draw(torch.randn) * sigma, draw(torch.rand), draw(torch.rand)
    at = lambda u: torch.where(u < stuck / 2, torch.full_like(n, g_on), torch.full_like(n, g_off))
    s_p, s_n, k_p, k_n = at(u_p), at(u_n), u_p < stuck, u_n < stuck
    t_p, t_n = n.clamp(min=0) + g_off, (-n).clamp(min=0) + g_off
    t_n = torch.where(k_p & ~k_n, (s_p - n).clamp(g_off, g_on), t_n)
    t_p = torch.where(k_n & ~k_p, (n + s_n).clamp(g_off, g_on), t_p)
    g_p, g_n = torch.where(k_p, s_p, write(t_p, e_p)), torch.where(k_n, s_n, write(t_n, e_n))
    return (g_p, g_n) if split else g_p - g_n


G_WINDOW = 99e-6                    # G_on − G_off(S):一级 ΔG = G_WINDOW / n_full


def solve_wires(K, row=1.0, drive=0.0, clamp=0.0):
    """一批小块的电阻网络精确解。K: [块, 行, 列](物理单元)的 r·G(无量纲,r 是位线每过一个单元的线电阻)。
    行线从第 0 列一侧驱动(驱动点到第 0 列一段),位线在最后一行之后钳在 0 V(最后一行到钳位点一段)。
    row:行线每个单元的电阻;drive:每条行线驱动器的电阻;clamp:每条位线钳位的电阻。都以 r 为 1,默认行线位线一样、驱动和钳位理想。
    返回 [块, 行, 列] 的等效 r·G:行 i 加单位电压、其余行 0 V 时列 j 的钳位电流 × r。r → 0 时等于 K。
    做法:逐列消去位线节点,行线方向用 [行 × 行] 的块三对角(追赶法),float64。"""
    B, M, N = K.shape
    K = K.double()
    eye = torch.eye(M, dtype=K.dtype, device=K.device)
    lap = 2.0 * eye - torch.diag(torch.ones(M - 1, dtype=K.dtype, device=K.device), 1) - torch.diag(torch.ones(M - 1, dtype=K.dtype, device=K.device), -1)
    lap[0, 0] = 1.0                                          # 离钳位最远的一行只有一段位线
    lap[M - 1, M - 1] -= 1.0 - 1.0 / (1.0 + clamp)           # 最后一段串上钳位的电阻
    first = row / (row + drive)                              # 第一段行线串上驱动器的电阻
    P, R = [None] * N, [None] * N
    for j in range(N - 1, -1, -1):
        D = torch.diag_embed(K[:, :, j])
        P[j] = D - K[:, :, j, None] * torch.linalg.solve(lap + D, D)      # 消去位线后行节点看到的导纳
        A = ((first if j == 0 else 1.0) + (j < N - 1)) * eye + row * P[j]
        R[j] = torch.linalg.inv(A if j == N - 1 else A - R[j + 1])
    out = torch.empty_like(K)
    U = first * eye.expand(B, M, M)                          # 各行驱动电压 = 单位阵:一次解出所有行
    for j in range(N):
        U = R[j] @ U
        out[:, :, j] = (P[j].sum(1, keepdim=True) @ U).squeeze(1)
    return out


def solve_wires_one_row(K, row=1.0, drive=0.0, clamp=0.0):
    """同 solve_wires,但一次只有一行有输入、其余行断开(选通管关断)。每行各是一条电阻梯子:行线上每过一个单元一段,
    每个单元串上它到钳位点的那段位线(最后一行 1 段,第 0 行 M 段)和钳位的电阻再接 0 V。逐列递推,精确。"""
    K = K.double()
    M, N = K.shape[-2:]
    b = K / (1.0 + K * (torch.arange(M, 0, -1, dtype=K.dtype, device=K.device) + clamp)[:, None])      # 单元 + 位线的导纳
    Y = [None] * N                                           # 从第 j 列的行节点往右看(含本列)的导纳
    for j in range(N - 1, -1, -1):
        Y[j] = b[..., j] if j == N - 1 else b[..., j] + Y[j + 1] / (1.0 + row * Y[j + 1])
    out, u = torch.empty_like(K), 1.0
    for j in range(N):
        u = u / (1.0 + (row + (drive if j == 0 else 0.0)) * Y[j])
        out[..., j] = b[..., j] * u
    return out


def wired_codes(g_p, g_n, r, n_full, tile, codes=None, one_row=False, ends=(1.0, 0.0, 0.0)):
    """线电阻下的等效码(以一级 ΔG 为单位)。g_p、g_n: [输出, 输入] 两只器件的电导(ΔG 为单位);r:每个单元的线电阻(Ω)。
    一个权重占行线上相邻的两列(正、负各一条位线)。切成 tile × tile 个单元的小块(0 = 不切),各块独立,按行切开的几块电流相加。
    codes(名义码)给出时做增益校准:每块的每个输出除以"实际对名义"的回归斜率(输入各行等方差、不相关)。
    one_row:一次只有一行有输入、其余行断开(见 solve_wires_one_row);默认其余行接 0 V。
    ends:(行线每个单元的电阻是位线的几倍, 每块每条行线驱动器的电阻 Ω, 每块每条位线钳位的电阻 Ω);r 是位线的,只要驱动器或钳位有电阻,r 就不能是 0。"""
    if (ends[1] or ends[2]) and not r:
        raise ValueError("驱动器、钳位有电阻时 r 不能是 0(要看只有它们的影响,给一个很小的 r)")
    n_out, n_in = g_p.shape
    if tile and tile % 2:
        raise ValueError("tile 要是偶数(一个权重占两列)")
    rows, cols = tile or n_in, (tile or 2 * n_out) // 2
    chunks_i, chunks_o = -(-n_in // rows), -(-n_out // cols)
    pad = lambda g: torch.nn.functional.pad(g, (0, chunks_i * rows - n_in, 0, chunks_o * cols - n_out))
    # [行块, 列块, 行, 输出];填充的行放在离钳位最远的一侧、填充的列在行线末端,电导为 0,不影响别的单元
    cut = lambda g: pad(g).T.reshape(chunks_i, rows, chunks_o, cols).permute(0, 2, 1, 3).flip(2)
    gp, gn = cut(g_p.double()), cut(g_n.double())
    k = float(r) * G_WINDOW / float(n_full)
    if k > 0:
        phys = torch.stack((gp, gn), -1).flatten(-2).flatten(0, 1)          # [块, 行, 2 × 输出]
        w = ((solve_wires_one_row if one_row else solve_wires)(phys * k, ends[0], ends[1] / r, ends[2] / r) / k).reshape(chunks_i, chunks_o, rows, cols, 2)
        w = w[..., 0] - w[..., 1]
    else:
        w = gp - gn
    if codes is not None:
        nom = cut(codes.double())
        power = (nom * nom).sum(2, keepdim=True)
        slope = torch.where(power > 0, (nom * w).sum(2, keepdim=True) / power.clamp(min=1e-30), torch.ones_like(power))
        w = w / torch.where(slope > 0.05, slope, torch.ones_like(slope))     # 斜率 ≤ 0.05 当作测不出,不校
    w = w.flip(2).permute(0, 2, 1, 3).reshape(chunks_i * rows, chunks_o * cols)
    return w[:n_in, :n_out].T.to(g_p.dtype)


class CrossbarModel:
    """1T1R 差分 crossbar 承载一个权重矩阵 W: [out, in]。输入为脉冲(单位幅度),输出为 bitline 电流 x @ W_eff^T。

    按权重建模(默认):电导量化到 n_levels 级(满量程 max|W|)、编程误差 sigma_g(相对权重)、读噪声 read_noise(相对输出)。
    按器件建模(给出 step):W = n·step,n 是码;一对器件的电导(以一级 ΔG 为单位)是 max(±n, 0) + g0,
    g0 = G_off/ΔG = n_full/99,n_full 是整个电导窗分成几级(码 7 编程到 G_on 时 n_full = 7,只用 16 级的低 7 级时 15)。
    编程误差 prog = "rel":每个器件相对自身电导 sigma_g;"abs":每个器件相对整个电导窗 sigma_g,即 sigma_g·n_full 级;
    PROG_CURVES 的键:标准差随电导变化的文献曲线,sigma_g 是倍数(1 = 原曲线)。误差是独立高斯,电导截到 0 以上
    ("abs"、2% 时约 31% 的 G_off 器件被截,它们的实际标准差约为窗口的 1.5%)。
    stuck:坏点比例,一半卡在 G_on、一半卡在 G_off。不再量化。
    pairs(只用于按器件建模):每个权重用几对器件(各自独立编程成同一个码,取平均);1 = 原来的做法,随机数序列不变。
    和 age 一起用时每个器件各自漂移,增益按平均之后的有效权重定(一个矩阵仍只有一个);不能和线电阻、每个输出的增益校准一起用。
    stuck_comp:坏点由差分对的另一只器件补偿,见 program_pair。
    r_wire(Ω / 单元)、tile、tile_cal、ends:导线电阻、切块、增益校准、行线位线不同和驱动器钳位的电阻,见 wired_codes(只用于按器件建模、pairs = 1;随机数与不加线电阻时相同)。
    keep_pair:另外留下两只器件各自的电导 pair_g(以一级 ΔG 为单位;位线的电流上限用),随机数不变;不能和线电阻、漂移一起用。
    by_input = True:W 的第 0 维是输入(嵌入表,按行查),只影响线电阻里哪一维是行线。
    one_row = True:一次只有一行有输入、其余行断开(只影响线电阻)。
    age = (种类, 大小):编程之后电导随时间或温度的变化,见 snn_spec.aging(只用于按器件建模;随机数用单独的发生器,别的误差不变);
    age_comp:整个矩阵一个增益(测量没有误差),"mean" = 有效权重绝对值的平均补回刚编程好时的,"fit" = 有效权重对名义码的回归斜率补回 1;
    age_cal:增益在哪个大小(时间、温差)测的,None = 就在用的那一刻。每块每个输出一个增益用 tile_cal。"""

    def __init__(self, W, n_levels=None, sigma_g=0.0, read_noise=0.0, seed=0, step=None, n_full=None, prog="rel", stuck=0.0,
                 pairs=1, stuck_comp=False, r_wire=0.0, tile=0, tile_cal=False, by_input=False, one_row=False, age=None, age_comp=None, age_cal=None, ends=(1.0, 0.0, 0.0), keep_pair=False):
        W = W.detach().clone().float()
        self.n_full, self.pair_g = n_full, None
        self.gen = torch.Generator(device=W.device).manual_seed(seed)
        if step is not None:
            if n_levels or not n_full:
                raise ValueError("按器件建模时要给 n_full,不能给 n_levels")
            if prog not in ("rel", "abs") and prog not in PROG_CURVES:
                raise ValueError(prog)
            if (ends[1] or ends[2]) and not r_wire:
                raise ValueError("驱动器、钳位有电阻时 r_wire 不能是 0")
            if r_wire or tile_cal or age:
                k = int(pairs)
                if k != 1 and (r_wire or tile_cal):
                    raise ValueError("线电阻和增益校准目前只支持 pairs = 1")
                if age and stuck:
                    raise ValueError("漂移和温度目前不能和坏点一起用:坏点和补偿它的器件,目标电导不是名义的")
                n = W / step
                if sigma_g or stuck:
                    made = [program_pair(n, float(n_full), float(sigma_g), prog, float(stuck), self.gen, stuck_comp, split=True) for _ in range(k)]
                else:
                    g0 = n_full * G_OFF_RATIO
                    made = [(n.clamp(min=0) + g0, (-n).clamp(min=0) + g0)] * k
                mean = lambda gs: gs[0] if k == 1 else sum(gs) / k           # k 对器件的电流相加后按 1/k 读
                g_p, g_n = (mean([m[i] for m in made]) for i in range(2))
                scale = 1.0
                if age:
                    g_off, fresh = n_full * G_OFF_RATIO, g_p - g_n
                    g_on, gen = n_full + g_off, torch.Generator(device=W.device).manual_seed(seed + AGE_SEED)
                    draws = [[[torch.randn(n.shape, generator=gen, device=W.device) for _ in range(2)] for _ in range(2)] for _ in range(k)]
                    at = lambda x: [mean([aged(m[i] / g_on, (s.clamp(min=0) + g_off) / g_on, age[0], x, *d[i]) * g_on for m, d in zip(made, draws)])
                                    for i, s in enumerate((n, -n))]
                    now = at(age[1])
                    cal = now if age_cal is None else at(age_cal)
                    if age_comp == "mean":
                        scale = (fresh.abs().sum() / (cal[0] - cal[1]).abs().sum().clamp(min=1e-12)).item()
                    elif age_comp == "fit":
                        scale = ((n * n).sum() / ((cal[0] - cal[1]) * n).sum().clamp(min=1e-12)).item()
                    elif age_comp:
                        raise ValueError(age_comp)
                    g_p, g_n = now
                if not (r_wire or tile_cal):
                    self.W_eff, self.read_noise = (g_p - g_n) * scale * step, float(read_noise)
                    return
                t = (lambda a: a.T) if by_input else (lambda a: a)
                W = t(wired_codes(t(g_p), t(g_n), r_wire, n_full, int(tile), t(n) if tile_cal else None, one_row, ends)) * scale * step
            elif sigma_g or stuck:                           # pairs 对器件各自编程成同一个码,电流相加后按 1/pairs 读
                n, k = W / step, int(pairs)
                if keep_pair:                                # 同一组随机数再抽一次,留下两只器件各自的电导(pairs 对取平均)
                    gen = torch.Generator(device=W.device).manual_seed(seed)
                    made = [program_pair(n, float(n_full), float(sigma_g), prog, float(stuck), gen, stuck_comp, split=True) for _ in range(k)]
                    self.pair_g = tuple(sum(m[i] for m in made) / k for i in range(2))
                W = sum(program_pair(n, float(n_full), float(sigma_g), prog, float(stuck), self.gen, stuck_comp)
                        for _ in range(k)) / k * step
            elif keep_pair:
                g0 = n_full * G_OFF_RATIO
                self.pair_g = ((W / step).clamp(min=0) + g0, (-W / step).clamp(min=0) + g0)
            self.W_eff, self.read_noise = W, float(read_noise)
            return
        if n_levels:
            step = W.abs().max() / n_levels
            W = torch.round(W / step) * step
        if sigma_g:
            W = W * (1.0 + sigma_g * torch.randn(W.shape, generator=self.gen, device=W.device))
        self.W_eff, self.read_noise = W, float(read_noise)

    timing = None                       # snn_spec.delay.Timing;None = 没有延迟
    deferred = None                     # 有延迟时:上一次读出里比较之后才到、留给神经元的电荷

    def noisy(self, y):
        if self.read_noise:
            y = y * (1.0 + self.read_noise * torch.randn(y.shape, generator=self.gen, device=y.device))
        return y

    def __call__(self, x):
        if self.timing is not None:
            return self.timing.read(self, x)
        return self.noisy(x @ self.W_eff.T)


class ComparatorModel:
    """块入口 Q_in 的两个比较器:输出 sign(h)·1[|h - offset| >= thr]。hysteresis > 0 时需传入上一输出 prev。
    levels=T:2T 个比较器,阈值 ±j·thr/T(j = 1..T),输出 (1/T)(Σ_j 1[z >= j·thr/T] − Σ_j 1[−z >= j·thr/T]);
    失调 offset 对全部比较器相同;T > 1 不支持迟滞。"""

    def __init__(self, thr, offset=0.0, hysteresis=0.0, levels=1):
        self.thr, self.offset, self.hys = float(thr), float(offset), float(hysteresis)
        self.levels = int(levels)
        if self.levels > 1 and self.hys != 0.0:
            raise ValueError("ComparatorModel: levels > 1 不支持迟滞")

    def __call__(self, h, prev=None):
        z = h - self.offset
        if self.levels > 1:
            return _level_count(z, self.thr, self.levels) - _level_count(-z, self.thr, self.levels)
        if self.hys == 0.0 or prev is None:
            return torch.sign(z) * (z.abs() >= self.thr).float()
        turn_on = torch.sign(z) * (z.abs() >= self.thr + self.hys).float()
        stay = (z.abs() >= self.thr - self.hys).float() * prev
        return torch.where(prev != 0, stay, turn_on)


def latch_and(g, u):
    """锁存 + AND:幅度 AND,符号取 u(g >= 0)。每 token 多个脉冲时 g = c_g/T_g、u = ±c_u/T_u,
    乘积就是两个脉冲计数之积 c_g·c_u/(T_g·T_u):W_2 的该字线收到 c_g·c_u 个事件(最多 T_g·T_u 个),仍只做加法。"""
    return g * u


def _levels_of(mod):
    return int(getattr(mod, "levels", 1))


MATRICES = ("Wq", "Wk", "Wv", "Wo", "W1", "W3", "W2")


# ----------------------------------------------------------------------------- 行为级仿真器

class BehavioralBlock:
    """把 S0.9 的 SpikingBlock 逐原语替换成电路模型,按 S0.7 的相位表逐 token 执行。
    neuron_factory(thr, leak, ternary) 返回神经元模型;默认 IdealLIFModel。脉冲点的 levels(每 token 最多几个脉冲)
    从软件模块读出:levels > 1 的点以 neuron_factory(thr, leak, ternary, levels=T) 调用,比较器相应变为 2T 个。
    crossbar_kw:一个字典(7 个矩阵共用),或按矩阵名给出的字典 {"Wq": {...}, ..., "W2": {...}}(未列出的矩阵为理想),
    用于把非理想性只加在某个子块上做误差隔离。
    残差流量化的块(BinaryResidualBlock、TernaryResidualBlock,有合并 m1、m2)也支持:残差流 h 是数字的脉冲计数,
    没有块入口比较器和累加器,两处合并直接用软件块的 m1、m2(饱和计数,精确)。
    gates:替换软件门函数的可调用对象 x → (alpha, beta),用于给门的 crossbar 加误差;默认用 block.attn.gates。"""

    def __init__(self, block, neuron_factory=None, crossbar_kw=None, gain_cell_kw=None, comparator_kw=None, gates=None):
        self.block = block
        self.digital_residual = hasattr(block, "m1")
        self.gates = gates if gates is not None else block.attn.gates
        nf = neuron_factory or (lambda thr, leak, ternary, levels=1: IdealLIFModel(thr, leak, ternary, levels))
        ck, gk = crossbar_kw or {}, comparator_kw or {}
        per_matrix = any(k in MATRICES for k in ck)
        if per_matrix and not set(ck) <= set(MATRICES):
            raise ValueError(f"crossbar_kw 按矩阵给出时只能用 {MATRICES} 作键,收到 {sorted(ck)}")
        ckw = (lambda n: ck.get(n) or {}) if per_matrix else (lambda n: ck)
        attn, ffn = block.attn, block.ffn
        self.gain_cell_kw = gain_cell_kw or {}

        def make(mod, ternary):
            T = _levels_of(mod)
            return nf(mod.thr.item(), mod.leak, ternary) if T == 1 else nf(mod.thr.item(), mod.leak, ternary, levels=T)

        with torch.no_grad():
            self.xb = {n: CrossbarModel(m.weight, **ckw(n)) for n, m in
                       [("Wq", attn.Wq), ("Wk", attn.Wk), ("Wv", attn.Wv), ("Wo", attn.Wo),
                        ("W1", ffn.W1), ("W3", ffn.W3), ("W2", ffn.W2)]}
            self.neu = {
                "q": make(attn.sn_q, False), "k": make(attn.sn_k, True), "v": make(attn.sn_v, True),
                "pre": make(attn.sn_pre, True), "out": make(attn.sn_out, not isinstance(attn.sn_out, BinaryLIF)),
                "g": make(ffn.sn_1, False), "u": make(ffn.sn_3, True),
                "y2": make(ffn.sn_2, not isinstance(ffn.sn_2, BinaryLIF)),
            }
            in1, in2 = (("m1", block.m1), ("m2", block.m2)) if self.digital_residual else (("q_in1", block.q_in1), ("q_in2", block.q_in2))
            self.levels = {n: _levels_of(m) for n, m in
                           [in1, ("q", attn.sn_q), ("k", attn.sn_k), ("v", attn.sn_v),
                            ("pre", attn.sn_pre), ("out", attn.sn_out), in2,
                            ("g", ffn.sn_1), ("u", ffn.sn_3), ("y2", ffn.sn_2)]}
            if self.digital_residual:
                if gk:
                    raise ValueError("残差流量化的块没有块入口比较器,comparator_kw 不适用")
                return
            self.cmp1 = ComparatorModel(block.q_in1.thr.item(), levels=self.levels["q_in1"], **gk)
            self.cmp2 = ComparatorModel(block.q_in2.thr.item(), levels=self.levels["q_in2"], **gk)

    def init_state(self, B, device="cpu"):
        a, f = self.block.attn, self.block.ffn
        arr = GainCellArray(B, a.Hv, a.dk, a.dv, device=device, **self.gain_cell_kw)
        st = dict(attn=dict(_arr=arr, S=arr.S,
                            nq=self.neu["q"].init_state((B, a.Hk * a.dk), device),
                            nk=self.neu["k"].init_state((B, a.Hk * a.dk), device),
                            nv=self.neu["v"].init_state((B, a.Hv * a.dv), device),
                            npre=self.neu["pre"].init_state((B, a.Hv * a.dv), device),
                            nout=self.neu["out"].init_state((B, a.d), device)),
                  ffn=dict(ng=self.neu["g"].init_state((B, f.d_ff), device),
                           nu=self.neu["u"].init_state((B, f.d_ff), device),
                           ny2=self.neu["y2"].init_state((B, f.d), device)))
        if a.fir_taps > 1:
            st["attn"]["fir_q"] = a.fir_q.init_state(B, device)
            st["attn"]["fir_k"] = a.fir_k.init_state(B, device)
            st["attn"]["fir_v"] = a.fir_v.init_state(B, device)
        return st

    def _fire(self, name, I, st, src):
        """神经元走一步;src(crossbar 或状态阵列)里晚到的电荷留在膜电容上。"""
        if src.deferred is None:
            return self.neu[name].step(I, st)
        late = src.deferred.reshape(I.shape)
        if isinstance(self.neu[name], MismatchLIFModel):
            return self.neu[name].step(I, st, late)
        S, st = self.neu[name].step(I, st)
        return S, dict(st, U=st["U"] + late)

    @torch.no_grad()
    def step(self, h, st, ext_gates=None, record=False):
        a = self.block.attn
        B = h.shape[0]
        sa, sf = st["attn"], st["ffn"]
        # φ0:比较器读累加器(残差流量化时 h 已是数字计数,直接用);门值(外部给定或门电路/门函数)
        x = h if self.digital_residual else self.cmp1(h)
        if ext_gates is not None:
            alpha, beta = ext_gates
        elif isinstance(a.gates, ExternalGates):
            raise ValueError("该层的门为 ExternalGates,需提供 ext_gates")
        else:
            alpha, beta = self.gates(x)
        # φ2:投影 crossbar → (FIR) → 神经元,锁存 q, k, v
        zq, zk, zv = self.xb["Wq"](x), self.xb["Wk"](x), self.xb["Wv"](x)
        if a.fir_taps > 1:
            zq, sa["fir_q"] = a.fir_q(zq, sa["fir_q"])
            zk, sa["fir_k"] = a.fir_k(zk, sa["fir_k"])
            zv, sa["fir_v"] = a.fir_v(zv, sa["fir_v"])
        q, sa["nq"] = self._fire("q", zq, sa["nq"], self.xb["Wq"])
        k, sa["nk"] = self._fire("k", zk, sa["nk"], self.xb["Wk"])
        v, sa["nv"] = self._fire("v", zv, sa["nv"], self.xb["Wv"])
        rep = a.Hv // a.Hk
        q = q.view(B, a.Hk, a.dk).repeat_interleave(rep, dim=1)
        k = (k.view(B, a.Hk, a.dk) * a.c_k).repeat_interleave(rep, dim=1)
        v = v.view(B, a.Hv, a.dv)
        # φ1/φ3/φ4/φ5:状态阵列的衰减、检索、写入、读出(时序由 GainCellArray 的配置决定)
        o, S = sa["_arr"].cycle(k, v, q, alpha, beta)
        sa["S"] = S
        o_spk, sa["npre"] = self._fire("pre", o.reshape(B, a.Hv * a.dv), sa["npre"], sa["_arr"])
        # φ6:W_O、输出神经元、累加器、第二个比较器
        y, sa["nout"] = self._fire("out", self.xb["Wo"](o_spk), sa["nout"], self.xb["Wo"])
        h_mid = self.block.m1(h, y) if self.digital_residual else h + y
        x2 = h_mid if self.digital_residual else self.cmp2(h_mid)
        # φ7:W_1、W_3、两路神经元、锁存 AND
        g, sf["ng"] = self._fire("g", self.xb["W1"](x2), sf["ng"], self.xb["W1"])
        u, sf["nu"] = self._fire("u", self.xb["W3"](x2), sf["nu"], self.xb["W3"])
        p = latch_and(g, u)
        # φ8:W_2、输出神经元、累加器
        y2, sf["ny2"] = self._fire("y2", self.xb["W2"](p), sf["ny2"], self.xb["W2"])
        h_out = self.block.m2(h_mid, y2) if self.digital_residual else h_mid + y2
        rec = None
        if record:
            rec = dict(h_in=h, x_attn=x, alpha=alpha, beta=beta, q=q, k=k, v=v, S=S, o=o, o_spk=o_spk,
                       y_attn=y, h_mid=h_mid, x_ffn=x2, g=g, u=u, p=p, y_ffn=y2, h_out=h_out)
        return h_out, st, rec


def run_behavioral_sequence(sim, h_seq, st=None, ext_gates_seq=None, record=False):
    """与 block.run_sequence 同语义:st=None 为新序列;传入上一段 st 则接着跑。"""
    B, L, _ = h_seq.shape
    if st is None:
        st = sim.init_state(B, h_seq.device)
    outs, recs = [], []
    for t in range(L):
        ext = None if ext_gates_seq is None else (ext_gates_seq[0][:, t], ext_gates_seq[1][:, t])
        h_out, st, rec = sim.step(h_seq[:, t], st, ext_gates=ext, record=record)
        outs.append(h_out); recs.append(rec)
    out = torch.stack(outs, dim=1)
    return (out, st, recs) if record else (out, st)
