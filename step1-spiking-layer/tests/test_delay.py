"""snn_spec.delay:晚到的电荷、脉冲宽度、电流上限,和逐时刻积分的结果比。"""
import math

import pytest
import torch

from snn_spec.circuit import CrossbarModel, GainCellArray, IdealLIFModel, MismatchLIFModel
from snn_spec.delay import ROWS, Timing, shifted, tail


def brute(counts, signs, G, top, tau, gap, width=0.0, limit=None, n=4000):
    """一个词:逐时刻走一阶低通。返回比较时已经进膜电容的电荷(单位:读窗 × 电导)。"""
    dt = 1.0 / n
    m = torch.zeros(G.shape[1], dtype=torch.double)
    q = torch.zeros_like(m)
    for s in range(int(round((top + gap) * n))):
        t = (s + 0.5) * dt
        on = ((counts > 0) & (t < counts + width)).double() * signs
        i = on @ G
        if limit is not None:
            i = i.clamp(-limit, limit)
        m = m + (i - m) * (1 - math.exp(-dt / tau))
        q = q + m * dt
    return q


@pytest.mark.parametrize("tau,gap", [(0.05, 0.0), (0.4, 0.0), (0.4, 1.0), (1.5, 0.5)])
def test_tail_matches_time_stepping(tau, gap):
    g = torch.Generator().manual_seed(0)
    top, c = 4, torch.randint(0, 5, (6,), generator=g)
    s = torch.where(torch.rand(6, generator=g) < 0.5, -1.0, 1.0).double()
    W = torch.randn(3, 6, generator=g)
    xb = CrossbarModel(W)
    xb.timing = Timing(top=top, tau=tau, gap=gap)
    x = (s * c / top).float()[None]
    y = xb(x)
    want = brute(c, s, W.T.double(), top, tau, gap) / top
    assert torch.allclose(y[0].double(), want, atol=2e-3)
    assert torch.allclose(y + xb.deferred, x @ W.T, atol=1e-6)              # 晚到的加回来就是全部
    xb.timing = Timing(top=top, tau=tau, gap=gap, keep=False)
    assert torch.equal(xb(x), y) and xb.deferred is None


@pytest.mark.parametrize("tau,gap,width", [(0.3, 0.0, -0.3), (0.3, 0.0, 0.2), (0.5, 1.0, -0.2), (0.5, 1.0, 0.4), (0.2, 0.0, -1.4)])
def test_width_error_with_tau_matches_time_stepping(tau, gap, width):
    """脉冲的结尾挪动;比最后一个窗还长的(gap = 0),等它结束了再比较。"""
    top, c, s = 4, torch.tensor([0, 1, 2, 3, 4]), torch.tensor([1.0, 1.0, -1.0, 1.0, 1.0]).double()
    W = torch.eye(5)
    xb = CrossbarModel(W)
    xb.timing = Timing(top=top, tau=tau, gap=gap, width=width)
    y = xb((s * c / top).float()[None])
    for i in range(5):
        one, wait = torch.nn.functional.one_hot(torch.tensor(i), 5) * c, max(gap, width if c[i] == top else 0.0)
        want = brute(one, s, W.double(), top, tau, wait, width=width)
        assert y[0, i].item() == pytest.approx(want[i].item() / top, abs=2e-3)
    assert torch.allclose(y + xb.deferred, (s * (c + width).clamp(min=0) * (c > 0) / top).float()[None], atol=1e-6)
    emb = CrossbarModel(W)
    r = torch.tensor([0.0, 0.1, -0.1, -2.0, 0.3])
    y = Timing(top=1, tau=tau, gap=gap, width=width, w_row=r).one_row(emb, torch.arange(5))
    for i in range(5):
        want = brute(torch.ones(1), torch.ones(1).double(), torch.ones(1, 1).double(), 1, tau, max(gap, width + r[i].item()), width=max(width + r[i].item(), -1.0))
        assert y[i, i].item() == pytest.approx(want.item(), abs=2e-3)


@pytest.mark.parametrize("gap", [0.0, 0.5])
def test_current_limit_with_tau_matches_time_stepping(gap):
    g = torch.Generator().manual_seed(5)
    n, step, top, tau, lim = torch.randint(-7, 8, (3, 100), generator=g).float(), 0.1, 4, 0.4, 0.05
    c, s = torch.randint(0, 5, (100,), generator=g), torch.where(torch.rand(100, generator=g) < 0.5, -1.0, 1.0).double()
    unit = 0.2 * 99e-6 / 7 * 1e3
    xb = CrossbarModel(n * step, step=step, n_full=7, keep_pair=True)
    xb.timing = Timing(top=top, tau=tau, gap=gap, i_max=lim, unit_mA=unit, g=xb.pair_g, step=step)
    y = xb((s * c / top).float()[None])[0].double()
    want = sum(sign * brute(c[r:r + ROWS], s[r:r + ROWS], pair[:, r:r + ROWS].T.double(), top, tau, gap, limit=lim / unit)
               for r in range(0, 100, ROWS) for sign, pair in zip((1, -1), xb.pair_g)) * step / top
    assert torch.allclose(y, want, atol=5e-3)


def test_zero_delay_is_bit_identical():
    W, x = torch.randn(5, 130), torch.randint(-4, 5, (7, 130)).float() / 4
    a, b = (CrossbarModel(W, read_noise=0.02, seed=3) for _ in range(2))
    b.timing = Timing(top=4)
    assert torch.equal(a(x), b(x)) and b.deferred is None


def test_pulse_width_counts_once_per_pulse_and_never_below_zero():
    W = torch.eye(4)
    xb = CrossbarModel(W)
    x = torch.tensor([[0.0, 0.25, -0.5, 1.0]])
    xb.timing = Timing(top=4, width=0.1)
    assert torch.allclose(xb(x), torch.tensor([[0.0, 1.1, -2.1, 4.1]]) / 4)
    xb.timing = Timing(top=4, width=-1.5, w_row=torch.tensor([0.0, 0.0, 1.0, 0.0]))
    assert torch.allclose(xb(x), torch.tensor([[0.0, 0.0, -1.5, 2.5]]) / 4)


def test_current_limit_is_per_bitline_per_tile_per_window():
    n = torch.randint(-7, 8, (3, 100)).float()
    step, top = 0.1, 4
    xb = CrossbarModel(n * step, step=step, n_full=7, keep_pair=True)
    x = torch.randint(-4, 5, (6, 100)).float() / top
    unit, lim = 0.2 * 99e-6 / 7 * 1e3, 0.05
    free = xb(x)
    xb.timing = Timing(top=top, i_max=1e6, unit_mA=unit, g=xb.pair_g, step=step)
    assert torch.equal(xb(x), free)
    xb.timing = Timing(top=top, i_max=lim, unit_mA=unit, g=xb.pair_g, step=step)
    want = torch.zeros(6, 3)
    gp, gn = xb.pair_g
    assert torch.allclose((gp - gn) * step, xb.W_eff, atol=1e-6)
    for t in range(top):
        on = (torch.round(x.abs() * top) > t).float() * x.sign()
        for r in range(0, 100, ROWS):
            ip, im = (on[:, r:r + ROWS] @ g[:, r:r + ROWS].T * unit for g in (gp, gn))
            want += (ip.clamp(-lim, lim) - im.clamp(-lim, lim)) / unit * step / top
    assert torch.allclose(xb(x), want, atol=1e-5) and not torch.allclose(want, free, atol=1e-2)


def test_keep_pair_does_not_change_the_programmed_weights():
    n = torch.randint(-7, 8, (5, 9)).float()
    kw = dict(step=0.2, n_full=7, sigma_g=0.03, prog="abs", seed=11)
    for pairs in (1, 2):
        a, b = CrossbarModel(n * 0.2, pairs=pairs, **kw), CrossbarModel(n * 0.2, pairs=pairs, keep_pair=True, **kw)
        assert torch.equal(a.W_eff, b.W_eff)
        assert torch.allclose((b.pair_g[0] - b.pair_g[1]) * 0.2, b.W_eff, atol=1e-6)


@pytest.mark.parametrize("ternary", [False, True])
def test_neuron_reset_short_noise_and_leak(ternary):
    g = torch.Generator().manual_seed(1)
    I = torch.randn(200, 32, generator=g) * 1.5
    ideal, plain = IdealLIFModel(0.8, 0.9, ternary, 4), MismatchLIFModel(0.8, 0.9, ternary, 4)
    short, tiny = MismatchLIFModel(0.8, 0.9, ternary, 4, short=0.2), MismatchLIFModel(0.8, 0.9, ternary, 4, noise=1e-9)
    st = [m.init_state((32,)) for m in (ideal, plain, short, tiny)]
    U = torch.zeros(32)                                                  # short:逐个子时隙手算
    for i in I:
        out = []
        for k, m in enumerate((ideal, plain, short, tiny)):
            s, st[k] = m.step(i, st[k])
            out.append(s)
        assert torch.equal(out[0], out[1])
        assert (out[0] - out[3]).abs().max() < 1e-6                      # 噪声趋于 0 时逐次比较和一次数完一样
        U, n = 0.9 * U + i, torch.zeros(32)
        for _ in range(4):
            f = (U >= 0.2).float() - (float(ternary) * (U <= -0.2).float())
            U, n = U - 0.8 * f * 0.2, n + f
        assert torch.allclose(out[2], n / 4, atol=1e-6)
        assert torch.allclose(st[2]["U"], U, atol=1e-5)
    assert MismatchLIFModel(1.0, 0.9, shift=0.1).leak == pytest.approx(0.9 * math.exp(-0.1))
    assert shifted(0.99, -0.5) == 1.0 and torch.equal(shifted(torch.tensor([0.5]), 0.0), torch.tensor([0.5]))


def test_memory_table_with_delay():
    g = torch.Generator().manual_seed(2)
    B, H, dk, dv, c_k = 2, 3, 8, 5, 8 ** -0.5
    a, b, d = (GainCellArray(B, H, dk, dv, **kw) for kw in (
        {}, dict(timing=(Timing(top=4, keep=False), Timing(top=4), c_k)), dict(timing=(Timing(top=4, tau=0.3, keep=False), Timing(top=4, tau=0.3), c_k))))
    S = torch.zeros(B, H, dk, dv)
    late = lambda c: tail(4, 0.3)[c.abs().long()].float() * c.sign() / 4
    for _ in range(5):
        ck, cq = (torch.randint(-4, 5, (B, H, dk), generator=g).float() for _ in range(2))
        v, al, be = torch.randn(B, H, dv, generator=g), torch.rand(B, H, generator=g), torch.rand(B, H, generator=g)
        args = (ck / 4 * c_k, v, cq / 4, al, be)
        o1, S1 = a.cycle(*args)
        o2, S2 = b.cycle(*args)
        assert torch.equal(o1, o2) and torch.equal(S1, S2) and b.deferred is None
        o3, S3 = d.cycle(*args)
        S = S * al[..., None, None]
        dvv = be[..., None] * (v - torch.einsum("bhij,bhi->bhj", S, (ck / 4 - late(ck)) * c_k))
        now = S + torch.einsum("bhi,bhj->bhij", (ck / 4 - late(ck)) * c_k, dvv)
        S = S + torch.einsum("bhi,bhj->bhij", ck / 4 * c_k, dvv)
        assert torch.allclose(S3, S, atol=1e-5)
        assert torch.allclose(o3, torch.einsum("bhij,bhi->bhj", now, cq / 4 - late(cq)), atol=1e-5)
        assert torch.allclose(d.deferred, torch.einsum("bhij,bhi->bhj", now, late(cq)), atol=1e-5)


@pytest.mark.parametrize("ternary", [False, True])
def test_late_charge_arrives_between_comparisons(ternary):
    g = torch.Generator().manual_seed(3)
    I, late = torch.randn(64, generator=g) * 1.2, torch.randn(64, generator=g) * 0.3
    zero = lambda m: dict(m.init_state((64,)), U=torch.zeros(64))
    at_end, slots, soon = (MismatchLIFModel(0.8, 0.9, ternary, 4, rest=r) for r in (1.0, 0.6, 1e-12))
    s0, st0 = at_end.step(I, zero(at_end), late)
    ideal = IdealLIFModel(0.8, 0.9, ternary, 4)
    ref, st = ideal.step(I, zero(ideal))
    assert torch.equal(s0, ref) and torch.allclose(st0["U"], st["U"] + late)
    s1, st1 = slots.step(I, zero(slots), late)
    U, n, left = I.clone(), torch.zeros(64), late.clone()                    # 逐个子时隙手算
    for j in range(4):
        if j:
            U, left = U + 0.4 * left, 0.6 * left
        f = (U >= 0.2).float() - float(ternary) * (U <= -0.2).float()
        U, n = U - 0.2 * f, n + f
    assert torch.allclose(s1, n / 4) and torch.allclose(st1["U"], U + left, atol=1e-6)
    s2, st2 = soon.step(I, zero(soon), late)                                 # 到得快:只有第一次比较没看到
    for s, m in ((s0, st0), (s1, st1), (s2, st2)):
        assert torch.allclose(m["U"] + 0.8 * s, I + late, atol=1e-5)          # 电荷守恒
