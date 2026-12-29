"""电路延迟:行为级仿真器里和时间有关的误差(设计 docs/superpowers/specs/2026-12-29-delay-design.md)。

时间都以读窗 t_w 为 1。一行有 c 个脉冲就在前 c 个读窗里有输入,连着,等于一个 c 倍宽的脉冲;一级一共 top 个读窗(T;W2 是 T²)。
  tau、gap   位线到膜电容这一段的一阶时间常数;最后一个读窗结束后停多久再比较。线性电路里电荷只是晚到:比较时第 t 个读窗的电流还差
             a_t = tau·(1 − e^(−1/tau))·e^(−(top − t + gap)/tau) 个读窗的电荷没到(见 tail)。
  keep       晚到的电荷留在神经元的电容上(下一个词才起作用);False = 丢掉。输出头、门、嵌入表、检索的采样保持每次都清零,总是丢掉。
  width      每个脉冲都长(正)或短(负)这么多个读窗,和 c 无关;width_sigma:每行一个固定的随机量(这一行的驱动器)。
  i_max      64 行小块里每条位线的电流上限(mA),超过的部分丢掉;正负两条位线各自算。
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
        if self.i_max and (self.width or self.w_row is not None):
            raise ValueError("电流上限目前不能和脉冲宽度误差一起用")
        if self.i_max and (self.g is None or not self.unit_mA):
            raise ValueError("电流上限要给两只器件各自的电导")
        self._late, self._checked = None, False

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
        full = x if not self.width and self.w_row is None else (s * self.widths(c) * (scale / self.top)).to(x.dtype)
        if not self.tau:
            return full, None
        if self._late is None:
            self._late = tail(self.top, self.tau, self.gap).to(x.device)
        return full, (s * self._late[c] * (scale / self.top)).to(x.dtype)

    def excess(self, x):
        """位线电流超过上限的部分,逐个读窗算。返回 (丢掉的总电荷, 其中本来就还没到的),单位同 x @ W.T。"""
        c, s = self.split(x)
        lim, (gp, gn) = self.i_max / self.unit_mA, self.g
        a = tail(self.top, self.tau, self.gap).diff().tolist()
        over = lambda i: i - i.clamp(-lim, lim)
        lost = x.new_zeros(*x.shape[:-1], gp.shape[0])
        late = torch.zeros_like(lost)
        for t in range(int(c.max()) if c.numel() else 0):
            on = (c > t).to(x.dtype) * s
            for r0 in range(0, x.shape[-1], ROWS):
                o = on[..., r0:r0 + ROWS]
                part = over(o @ gp[:, r0:r0 + ROWS].T) - over(o @ gn[:, r0:r0 + ROWS].T)
                lost += part
                if a[t]:
                    late += a[t] * part
        k = self.step / self.top
        return lost * k, late * k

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
        if self.w_row is not None or self.width:
            r = self.w_row[tok][..., None] if self.w_row is not None else 0.0
            w = w * (1.0 + self.width + r)
        y = xb.noisy(w)
        return y - w * tail(1, self.tau, self.gap)[1].item() if self.tau else y


def shifted(leak, shift):
    """泄漏窗长了(正)或短了(负)shift 个 RC:e^(−t/RC) 乘 e^(−shift),窗最短到 0(不会大于 1)。"""
    if not shift:
        return leak
    f = torch.exp(torch.tensor(-float(shift))).item()
    return (leak * f).clamp(max=1.0) if torch.is_tensor(leak) else min(leak * f, 1.0)
