"""电路延迟:行为级仿真器里和时间有关的误差(设计 docs/superpowers/specs/2026-12-29-delay-design.md)。

时间都以读窗 t_w 为 1。一行有 c 个脉冲就在前 c 个读窗里有输入,连着,等于一个 c 倍宽的脉冲;一级一共 top 个读窗(T;W2 是 T²)。
  tau、gap   位线到膜电容这一段的一阶时间常数;最后一个读窗结束后停多久再比较。线性电路里电荷只是晚到:比较时第 t 个读窗的电流还差
             a_t = tau·(1 − e^(−1/tau))·e^(−(top − t + gap)/tau) 个读窗的电荷没到(见 tail)。
  keep       晚到的电荷留在神经元的电容上(下一个词才起作用);False = 丢掉。输出头、门、嵌入表、检索的采样保持每次都清零,总是丢掉。
  width      每个脉冲都长(正)或短(负)这么多个读窗,和 c 无关;w_row:每行一个固定的随机量(这一行的驱动器)。脉冲按时开始,挪动的是结束的时刻;
             比最后一个读窗还长的,等它结束了再比较(所以多出来的电荷都算到了)。
  i_max      64 行小块里每条位线的电流上限(mA),超过的部分丢掉;正负两条位线各自算。丢掉多少按没有宽度误差的脉冲算
             (同时有宽度误差时差一个二阶小量:宽度误差 × 丢掉的比例)。
"""
from dataclasses import dataclass

import torch

V_READ = 0.2
ROWS = 64                                       # 电流上限按 64 行的小块算


def tail(top, tau, gap=0.0, device=None):
    """[top + 1]:有 c 个脉冲的一行在比较时还差多少个读窗的电荷(c = 0 … top)。"""
    t = torch.arange(1, top + 1, dtype=torch.double, device=device)
    a = tau * (1.0 - torch.exp(torch.tensor(-1.0 / tau, dtype=torch.double))) * torch.exp(-(top - t + gap) / tau) if tau else torch.zeros_like(t)
    return torch.cat((a.new_zeros(1), a.cumsum(0)))


def tail_of(d, top, tau, gap=0.0):
    """同 tail,但脉冲宽度 d(读窗)可以不是整数,也可以超过 top。"""
    return tau * (1.0 - torch.exp(-d / tau)) * torch.exp(-(top + gap - d).clamp(min=0.0) / tau)


@dataclass
class Timing:
    """一个 crossbar(或一行一行读的嵌入表)的时间误差。w_row:每行的宽度误差(读窗),None = 只有共同的 width。"""
    top: int
    tau: float = 0.0
    gap: float = 0.0
    keep: bool = True
    width: float = 0.0
    w_row: torch.Tensor | None = None
    i_max: float = 0.0
    unit_mA: float = 0.0                        # 一级 ΔG 在 0.2 V 下的电流(mA)
    g: tuple | None = None                      # 两只器件各自的电导(以一级 ΔG 为单位),只有 i_max 用
    step: float = 1.0

    def __post_init__(self):
        if self.i_max and (self.g is None or not self.unit_mA):
            raise ValueError("电流上限要给两只器件各自的电导")
        self._late, self._cat, self._checked = None, None, False

    def split(self, x, scale=1.0):
        """x = scale·(±c / top) → (整数脉冲数 c, 符号)。"""
        q = x.abs() * (self.top / scale)
        c = torch.round(q)
        if not self._checked:                   # 只查第一次
            if not torch.allclose(q, c, atol=2e-3):
                raise RuntimeError("输入不是整数个脉冲")
            self._checked = True
        return c.long(), x.sign()

    def widths(self, c):
        """有脉冲的行实际的总宽度(读窗)。"""
        w = self.width if self.w_row is None else self.width + self.w_row
        return torch.where(c > 0, (c + w).clamp(min=0.0), torch.zeros_like(c, dtype=torch.float))

    def shape(self, x, scale=1.0):
        """输入 → (算上宽度误差的输入, 比较时还没到的那部分对应的输入;tau = 0 时后者是 None)。"""
        c, s = self.split(x, scale)
        if self.width or self.w_row is not None:
            d = self.widths(c)
            full, late = d, tail_of(d, self.top, self.tau, self.gap) if self.tau else None
            return tuple(None if v is None else (s * v * (scale / self.top)).to(x.dtype) for v in (full, late))
        if not self.tau:
            return x, None
        if self._late is None:
            self._late = tail(self.top, self.tau, self.gap).to(x.device)
        return x, (s * self._late[c] * (scale / self.top)).to(x.dtype)

    def excess(self, x):
        """位线电流超过上限的部分,每个读窗、每个 64 行小块、每条位线各自算(一次矩阵乘法算完)。返回 (丢掉的总电荷, 其中本来就还没到的),单位同 x @ W.T。"""
        c, s = self.split(x)
        lim, (gp, gn), n = self.i_max / self.unit_mA, self.g, self.g[0].shape[0]
        if self._cat is None:
            pad = -gp.shape[1] % ROWS
            g = torch.nn.functional.pad(torch.cat((gp, gn)), (0, pad))                                 # [2·输出, 行]
            self._cat = pad, g.reshape(2 * n, -1, ROWS).permute(1, 2, 0).contiguous(), tail(self.top, self.tau, self.gap).diff().to(x)
        pad, g, a = self._cat
        c, s = (torch.nn.functional.pad(v.reshape(-1, v.shape[-1]).to(x.dtype), (0, pad)) for v in (c, s))
        t = torch.arange(self.top, device=x.device, dtype=x.dtype)
        on = ((c > t[:, None, None]) * s).reshape(self.top * c.shape[0], -1, ROWS).transpose(0, 1)      # [小块, 窗·批, 64]
        i = torch.bmm(on, g)
        over = (i - i.clamp(-lim, lim)).sum(0).view(self.top, c.shape[0], 2 * n)
        part, k, shape = over[..., :n] - over[..., n:], self.step / self.top, (*x.shape[:-1], n)
        return (part.sum(0) * k).view(shape), (torch.einsum("t,tbo->bo", a, part) * k).view(shape)

    def read(self, xb, x):
        """替代 CrossbarModel.__call__:返回比较时已经到的电荷,晚到的放在 xb.deferred(不留的是 None)。读噪声的抽法不变。"""
        full, part = self.shape(x)
        y, late = full @ xb.W_eff.T, None if part is None else part @ xb.W_eff.T
        if self.i_max:
            lost, lost_late = self.excess(x)
            y, late = y - lost, None if late is None else late - lost_late
        y = xb.noisy(y)
        xb.deferred = late if self.keep else None
        return y if late is None else y - late

    def one_row(self, xb, tok):
        """嵌入表:一次只有一行、一个读窗,晚到的丢掉。"""
        w = xb.W_eff[tok]
        if self.w_row is None and not self.width:
            y = xb.noisy(w)
            return y - w * tail(1, self.tau, self.gap)[1].item() if self.tau else y
        r = self.w_row[tok] if self.w_row is not None else w.new_zeros(tok.shape)
        d = (1.0 + self.width + r).clamp(min=0.0)[..., None]
        y = xb.noisy(w * d)
        return y - w * tail_of(d, 1, self.tau, self.gap) if self.tau else y


def shifted(leak, shift):
    """泄漏窗长了(正)或短了(负)shift 个 RC:e^(−t/RC) 乘 e^(−shift),窗最短到 0(不会大于 1)。"""
    if not shift:
        return leak
    f = torch.exp(torch.tensor(-float(shift))).item()
    return (leak * f).clamp(max=1.0) if torch.is_tensor(leak) else min(leak * f, 1.0)
