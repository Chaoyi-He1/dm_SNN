"""编程之后电导的变化:随时间的漂移(每个器件不同)和温度变化。数的出处和取舍见
docs/superpowers/specs/2026-12-18-stress-4bit-design.md 的 2026-12-21 21:10 和 23:30 PT 两次补充。"""
import math

import torch

G_ON_US = 100.0                         # 建模时 G_on = 100 µS
KB = 8.617e-5                           # eV/K
T_CAL = 300.0                           # 校准时的温度(K)

# HfOx 电阻的温度系数 α(%/K,G = G0 / (1 + α·ΔT)),Xu 等 2021,从图上量:(µS, 值)。
RRAM_ALPHA = ((10.0, -0.51), (16.0, -0.42), (20.0, -0.39), (23.5, -0.34), (27.5, -0.30), (33.0, -0.19), (39.0, -0.09), (48.0, -0.09), (60.0, -0.02))
RRAM_ALPHA_B = ((10.2, -0.51), (23.0, -0.24), (35.8, -0.078), (48.6, -0.018), (61.6, -0.025), (74.4, -0.002), (87.2, 0.008), (100.1, -0.015))
RRAM_ALPHA_SD = ((16.0, 0.05), (20.0, 0.06), (23.5, 0.11), (27.5, 0.09), (33.0, 0.15), (39.0, 0.14), (48.0, 0.09))
# PCM 导通的激活能(eV)随编程后的 g(按图里最高一级 13.7 µS 归一),Syed 等 2025 图 8a,从图上量(33 → 70 °C)
PCM_EA = ((0.01, 0.20), (0.048, 0.112), (0.15, 0.060), (0.255, 0.042), (0.36, 0.035))
# 两块公开的 PCM 芯片(AIHWKit 的 PCMLikeNoiseModel、HermesNoiseModel):(t0, t_read),秒。hermes = 每个极性一个器件的拟合,
# hermes2 = 每个极性两个器件并联、一起编程的拟合(num_devices = 2;每个权重 4 个器件,和 2 对器件一样多)
PCM_T = {"pcm": (20.0, 250e-9), "hermes": (200.0, 512e-9), "hermes2": (300.0, 512e-9)}
KINDS = ("pcm", "pcm_mean", "pcm_full", "hermes", "hermes_mean", "hermes_full", "hermes2", "hermes2_mean", "hermes2_full", "cmo", "cmo_off", "rram_t", "rram_t_b", "rram_t_x", "pcm_t")
STATIC = ("pcm_mean", "hermes_mean", "hermes2_mean", "pcm_t")       # 没有随机数的


def interp(x, pts):
    """分段线性插值,两端取端点的值。"""
    xs, ys = (torch.tensor(v, dtype=x.dtype, device=x.device) for v in zip(*pts))
    x = x.contiguous().clamp(xs[0], xs[-1])
    i = torch.searchsorted(xs, x).clamp(1, len(xs) - 1)
    return ys[i - 1] + (x - xs[i - 1]) / (xs[i] - xs[i - 1]) * (ys[i] - ys[i - 1])


def drift_exponent(chip, g):
    """(均值, 标准差):PCM 漂移指数随 g = 目标电导 / G_on。"""
    ln = g.clamp(min=1e-7).log()
    if chip == "pcm":
        return (-0.0155 * ln + 0.0244).clamp(0.049, 0.1), (-0.0125 * ln - 0.0059).clamp(0.008, 0.045)
    mu = torch.where(g < 0.0945, (-0.0387 * ln - 0.0182).clamp(0.072, 0.13), -0.0436 * g ** 2 - 0.0126 * g + 0.0736)
    if chip == "hermes2":
        sd = torch.where(g < 0.3055, (-0.0117 * ln - 0.0057).clamp(0.0091, 0.04), -0.0118 * g ** 2 + 0.0093 * g + 0.0073)
    else:
        sd = torch.where(g < 0.3039, (-0.0120 * ln - 0.0023).clamp(0.0124, 0.04), -0.0165 * g ** 2 + 0.0116 * g + 0.0104)
    return mu, sd


def flicker(chip, g):
    """PCM 每个器件 1/f 噪声的系数 Q_s 随 g = 编程后的电导 / G_on。"""
    if chip == "pcm":
        return (0.0088 / (g ** 0.65).clamp(min=1e-3)).clamp(max=0.2)
    ln = g.clamp(min=1e-7).log()
    if chip == "hermes2":
        return torch.where(g < 0.16, (-0.0117 * ln - 0.0069).clamp(0.015, 0.04), 0.0069 * g ** 3 - 0.0280 * g ** 2 + 0.0211 * g + 0.0123)
    return torch.where(g < 0.1591, (-0.0078 * ln + 0.0038).clamp(0.0179, 0.04), 0.0664 * g ** 3 - 0.1352 * g ** 2 + 0.0768 * g + 0.0088)


def aged(g_prog, g_target, kind, x, noise, noise2=None):
    """g_prog:编程后的电导,g_target:目标电导,都以 G_on 为 1;noise、noise2:每个器件各一个标准高斯(同形状)。返回变化后的电导。
    kind(x = 编程结束后的秒数):"pcm"、"hermes"、"hermes2" 三组 PCM 芯片参数的漂移;"…_mean" 器件间没有差异;"…_full" 再加每个器件的 1/f 噪声(noise2,编程刚结束时就有);
    "cmo" CMO/HfOx 的 RRAM;"cmo_off" 同,但目标是 G_off 的器件不整体移。
    kind(x = 比校准时高多少 K):"rram_t" HfOx,"rram_t_b" 换同一论文另一张图的系数,"rram_t_x" 目标是 G_off 的器件每 K 涨 3%,"pcm_t" PCM。"""
    if kind not in KINDS:
        raise ValueError(kind)
    if x == 0 and not kind.endswith("_full"):
        return g_prog
    off = g_target < 0.011                                          # 目标是 G_off(0.01)的器件
    if kind.startswith(("pcm", "hermes")) and kind != "pcm_t":
        chip, _, how = kind.partition("_")
        t0, t_read = PCM_T[chip]
        mu, sd = drift_exponent(chip, g_target)
        g = g_prog * ((x + t0) / t0) ** -(mu if how == "mean" else mu + sd * noise).abs()
        if how == "full":
            g = (g + g * flicker(chip, g_prog) * math.sqrt(math.log((x + t0 + t_read) / (2 * t_read))) * noise2).clamp(min=0.0)
        return g
    if kind in ("cmo", "cmo_off"):
        ln = math.log(max(x, 1.0))
        shift = torch.full_like(g_prog, -0.089 * ln)
        if kind == "cmo_off":
            shift = torch.where(off, torch.zeros_like(shift), shift)
        return (g_prog + (shift + (0.042 * ln + 0.4118) * noise) / G_ON_US).clamp(min=0.0)
    if kind == "pcm_t":
        return g_prog * torch.exp(interp(g_prog, PCM_EA) / KB * (1.0 / T_CAL - 1.0 / (T_CAL + x)))
    us = g_target * G_ON_US
    alpha = interp(us, RRAM_ALPHA_B if kind == "rram_t_b" else RRAM_ALPHA) + interp(us, RRAM_ALPHA_SD) * noise
    g = g_prog / (1.0 + alpha / 100.0 * x).clamp(min=0.1)
    return torch.where(off, g_prog * (1.0 + 0.03 * x), g) if kind == "rram_t_x" else g
