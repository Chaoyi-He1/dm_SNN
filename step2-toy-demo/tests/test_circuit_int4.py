"""4 bit 模型的行为级电路:理想时与软件相同、器件级编程误差的统计、两种映射、失配神经元、批量生成与重排。"""
import sys
from dataclasses import replace
sys.dont_write_bytecode = True

import toy_demo  # noqa: E402,F401
import math

import pytest
import torch

from experiments.beam_eval import beam_by_length
from snn_spec.circuit import CrossbarModel, GainCellArray, IdealLIFModel, MismatchLIFModel
from toy_demo import circuit_int4 as ci
from toy_demo import weight_quant as wq
from toy_demo.binary_residual import BinaryResidualLM, TernaryClampResidualLM
from toy_demo.data import PAD, all_sequences
from toy_demo.model import SpikingLM, greedy_generate

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _model(kind, cfg, sl, levels=4, merge="src", quantise=True, dev="cpu"):
    torch.manual_seed(0)
    if kind == "binres":
        m = BinaryResidualLM(cfg, sl.vocab_size, leak=0.9, merge=merge, levels=levels)
    elif kind == "ternres":
        m = TernaryClampResidualLM(cfg, sl.vocab_size, leak=0.9, levels=levels)
    else:
        m = SpikingLM(cfg, sl.vocab_size, leak=0.9)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("log_thr") and p.requires_grad:
                p.fill_(-1.7)
    m = m.to(dev).eval()
    return m, (wq.export_codes(wq.ptq(m)) if quantise else None)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("kind,merge,quantise", [("binres", "src", True), ("binres", "xor", True), ("ternres", None, True),
                                                 ("spiking", None, True), ("binres", "src", False), ("spiking", None, False)])
def test_ideal_circuit_equals_software(cfg, sl, dev, kind, merge, quantise):
    m, packed = _model(kind, cfg, sl, merge=merge, quantise=quantise, dev=dev)
    tok = all_sequences(sl)[:, :-1].to(dev)
    with torch.no_grad():
        a = m(tok)
    for e in (ci.IDEAL, ci.Errors(side=True)):                         # 门、嵌入走 crossbar 但误差为 0
        b = ci.Int4CircuitLM(m, packed, e)(tok)
        assert torch.allclose(a, b, atol=1e-5)
        assert torch.equal(a.argmax(-1), b.argmax(-1)) or not quantise
    assert a.abs().sum() > 0


@pytest.mark.parametrize("n_full,prog", [(7, "rel"), (15, "rel"), (7, "abs"), (15, "abs")])
def test_device_level_programming_error(n_full, prog):
    n = torch.tensor([[7.0, 3.0, 0.0, -5.0]]).repeat(40000, 1)
    s = 0.25
    w = CrossbarModel(n * s, sigma_g=0.02, seed=3, step=s, n_full=n_full, prog=prog).W_eff / s
    g0 = n_full / 99
    if prog == "rel":
        want = 0.02 * ((n[0].abs() + g0) ** 2 + g0 ** 2) ** 0.5
    else:
        want = torch.full((4,), 0.02 * n_full * 2 ** 0.5)
    got = (w - n).std(0)
    if prog == "abs":                                                  # G_off 的器件截到 0 以上,误差比没截时小一点
        assert (got <= want * 1.02).all() and (got >= want * 0.6).all() and (got[:2] >= want[:2] * 0.8).all()
    else:
        assert torch.allclose(got, want, rtol=0.03)
    assert torch.equal(CrossbarModel(n * s, seed=3, step=s, n_full=n_full).W_eff, n * s)


def test_redundant_pairs_average_the_programming_error(cfg, sl):
    """pairs = k:k 对器件各自编程成同一个码再取平均,误差约降为 1/√k;pairs = 1 与不给时逐位相同。"""
    n = torch.tensor([[7.0, 3.0, -5.0]]).repeat(40000, 1)
    one = CrossbarModel(n, sigma_g=0.02, seed=3, step=1.0, n_full=7, prog="rel").W_eff
    assert torch.equal(one, CrossbarModel(n, sigma_g=0.02, seed=3, step=1.0, n_full=7, prog="rel", pairs=1).W_eff)
    four = CrossbarModel(n, sigma_g=0.02, seed=3, step=1.0, n_full=7, prog="rel", pairs=4).W_eff
    assert torch.allclose((four - n).std(0), (one - n).std(0) / 2, rtol=0.03)
    m, packed = _model("binres", cfg, sl, levels=8)
    e = [ci.Int4CircuitLM(m, packed, replace(ci.N1, pairs=k), seed=3) for k in (1, 4)]
    s = packed["head.weight"]["scale"]
    r = [((c.head_xb.W_eff - m.head.weight) / s).std().item() for c in e]
    assert 0.4 < r[1] / r[0] < 0.6
    assert torch.equal(ci.Int4CircuitLM(m, packed, ci.N1, seed=3).head_xb.W_eff, e[0].head_xb.W_eff)


def test_stuck_compensation_and_digital_embedding(cfg, sl):
    """坏点补偿:没有坏点时与不补偿逐位相同,有坏点时平均误差明显变小;卡在 G_on 的不工作器件可由另一只完全抵消。
    数字嵌入表:嵌入表没有误差,计数与理想相同,其余 crossbar 照常有误差。"""
    from snn_spec.circuit import program_pair
    n = torch.randint(-7, 8, (4000, 64)).float()
    g = lambda: torch.Generator().manual_seed(5)
    assert torch.equal(program_pair(n, 7.0, 0.02, "abs", 0.0, g(), True), program_pair(n, 7.0, 0.02, "abs", 0.0, g()))
    plain, comp = (program_pair(n, 7.0, 0.0, "abs", 0.05, g(), c) for c in (False, True))
    assert (comp - n).abs().mean() < 0.7 * (plain - n).abs().mean()
    m, packed = _model("binres", cfg, sl, levels=8)
    e = replace(ci.N1, emb_exact=True)
    c = ci.Int4CircuitLM(m, packed, e, seed=3)
    ideal = ci.Int4CircuitLM(m, packed, ci.IDEAL, seed=3)
    assert torch.equal(c.emb_xb.W_eff, ideal.emb_xb.W_eff) and c.emb_xb.read_noise == 0
    tok = torch.arange(c.emb_xb.W_eff.shape[0])
    assert torch.equal(c._embed(tok), ideal._embed(tok))
    assert not torch.equal(c.head_xb.W_eff, ideal.head_xb.W_eff)


def test_low_mapping_scales_the_peripheral_errors():
    lo = ci.CONFIGS["N1_low"]
    assert lo.read_noise == pytest.approx(0.01 * 15 / 7) and lo.thr_sigma == pytest.approx(0.02 * 15 / 7)
    assert (lo.sigma_g, lo.offset, lo.read_err) == (ci.N1.sigma_g, ci.N1.offset, ci.N1.read_err) and lo.mapping == "low"
    assert lo.emb_read_noise == 0.01 and ci.CONFIGS["N1_short"].mapping == "full"


def test_embedding_table_keeps_the_full_window(cfg, sl):
    """嵌入表单独映射:low 映射下它的编程误差不变,突触 crossbar 的误差(以码为单位)放大 15/7。"""
    m, packed = _model("binres", cfg, sl, levels=8)
    full, low = (ci.Int4CircuitLM(m, packed, ci.CONFIGS[c], seed=3) for c in ("N1_full", "N1_low"))
    assert torch.equal(full.emb_xb.W_eff, low.emb_xb.W_eff) and full.emb_xb.read_noise == low.emb_xb.read_noise == 0.01
    s = packed["head.weight"]["scale"]
    e = [((c.head_xb.W_eff - m.head.weight) / s).std().item() for c in (full, low)]
    assert e[1] / e[0] == pytest.approx(15 / 7, rel=0.05) and low.head_xb.read_noise == pytest.approx(0.15 / 7)


def test_published_curves_stuck_devices_and_adc(cfg, sl):
    n = torch.full((200000, 1), 3.5)
    w = CrossbarModel(n, sigma_g=1.0, seed=1, step=1.0, n_full=7, prog="pcm").W_eff
    x = (3.5 + 7 / 99) / (7 + 7 / 99)
    sig = lambda x: (0.26348 + 1.9650 * x - 1.1731 * x * x) / 25 * (7 + 7 / 99)
    assert w.std().item() == pytest.approx((sig(x) ** 2 + sig(0.01) ** 2) ** 0.5, rel=0.03)
    w = CrossbarModel(n, seed=1, step=1.0, n_full=7, stuck=0.02).W_eff
    assert (w != 3.5).float().mean().item() == pytest.approx(0.03, rel=0.1)       # G⁺ 的 2% 加 G⁻ 卡在 G_on 的 1%
    m, packed = _model("binres", cfg, sl)
    tok = all_sequences(sl)[:4, :-1]
    y = ci.Int4CircuitLM(m, packed, ci.Errors(adc_bits=3))(tok)
    assert max(len(r.unique()) for r in y.flatten(0, 1)) <= 7
    g = ci.Int4CircuitLM(m, packed, ci.Errors(gain=0.9, side=True))
    assert torch.allclose(g.sims[0].xb["Wq"].W_eff, 0.9 * m.blocks[0].attn.Wq.weight)


def test_mismatch_neuron():
    torch.manual_seed(1)
    I = torch.randn(20, 3, 50) * 0.8
    for ternary in (False, True):
        a, b = IdealLIFModel(0.7, 0.9, ternary, 8), MismatchLIFModel(0.7, 0.9, ternary, 8, sigma=0.0)
        c = MismatchLIFModel(0.7, 0.9, ternary, 8, sigma=0.05, seed=5)
        sa, sb, sc = a.init_state((3, 50)), b.init_state((3, 50)), c.init_state((3, 50))
        th = c.th.clone()
        diff = 0
        for x in I:
            ya, sa = a.step(x, sa); yb, sb = b.step(x, sb); yc, sc = c.step(x, sc)
            assert torch.equal(ya, yb) and torch.allclose(sa["U"], sb["U"], atol=1e-6)
            diff += (ya != yc).sum().item()
        c.init_state((7, 50))
        assert torch.equal(c.th, th) and 0.02 < (c.th / 0.7).std() < 0.08 and diff > 0


def test_a_chip_is_fixed_and_matrices_are_independent(cfg, sl):
    m, packed = _model("binres", cfg, sl)
    a, b, c = (ci.Int4CircuitLM(m, packed, ci.N1, seed=s) for s in (1, 1, 2))
    W = lambda ckt, n: ckt.sims[0].xb[n].W_eff
    assert torch.equal(W(a, "Wq"), W(b, "Wq")) and not torch.equal(W(a, "Wq"), W(c, "Wq"))
    err = lambda n: (W(a, n) - getattr(m.blocks[0].attn, n).weight) / packed[f"blocks.0.attn.{n}.weight"]["scale"]
    assert not torch.allclose(err("Wq"), err("Wk"), atol=1e-3)


@pytest.mark.parametrize("kind", ["binres", "ternres", "spiking"])
def test_batched_generation_matches_one_by_one(cfg, sl, kind):
    """整句评估用的批量贪心(会重排状态)与逐句贪心相同;只开静态误差,免得噪声抽样不同。"""
    m, packed = _model(kind, cfg, sl)
    e = ci.Errors(sigma_g=0.05, prog="abs", thr_sigma=0.05, side=True, offset=0.02, eps_hold=0.99)
    ckt = ci.Int4CircuitLM(m, packed, e, seed=4)
    prefixes = [r[:3] for r in sl.ids if len(r) > 3][:9]
    cut = lambda row: row[:row.index(PAD)] if PAD in row else row      # 批量解码遇到 PAD 就截断;没训练的模型会输出 PAD
    one = [cut(greedy_generate(ckt, p, 8)) for p in prefixes]
    assert beam_by_length(ckt, prefixes, 1, 8, 0.0, 4) == one and len({tuple(x) for x in one}) > 1


def test_gain_cell_reindex():
    arr = GainCellArray(3, 1, 2, 2)
    arr.reset(torch.arange(12.0).view(3, 1, 2, 2))
    assert torch.equal(arr.reindex(torch.tensor([2, 0])).S[:, 0, 0, 0], torch.tensor([8.0, 0.0]))


def test_adc_full_scale_rules_and_winner_take_all_head(cfg, sl):
    """2026-12-21:原来的 ADC 逐位不变;满量程取最大的 logit;赢者通吃输出头(静态失调、one-hot、不动其余误差的随机数)。"""
    m, packed = _model("binres", cfg, sl)
    tok = all_sequences(sl)[:6, :-1]
    y0 = ci.Int4CircuitLM(m, packed, ci.IDEAL)(tok)
    for b in (3, 5, 8):                                                 # 原来的公式
        lsb = y0.abs().amax(-1, keepdim=True).clamp(min=1e-12) / (2 ** (b - 1) - 1)
        assert torch.equal(ci.Int4CircuitLM(m, packed, ci.Errors(adc_bits=b))(tok), torch.round(y0 / lsb) * lsb)
    yt = ci.Int4CircuitLM(m, packed, ci.Errors(adc_bits=4, adc_fs="top"))(tok)
    ya = ci.Int4CircuitLM(m, packed, ci.Errors(adc_bits=4))(tok)
    top = y0.amax(-1)
    pos = top > 0
    assert pos.any()
    assert torch.allclose(yt.amax(-1)[pos], top[pos]) and (yt[pos] >= -top[pos][:, None] - 1e-6).all()
    assert max(len(r.unique()) for r in yt[pos]) <= 15 and torch.equal(yt[~pos], ya[~pos])
    with pytest.raises(ValueError):
        ci.Int4CircuitLM(m, packed, ci.Errors(wta=0.01, adc_bits=5), wta_ref=1.0)
    with pytest.raises(ValueError):
        ci.Int4CircuitLM(m, packed, ci.Errors(wta=0.01))
    w0 = ci.Int4CircuitLM(m, packed, ci.Errors(wta=0.0), wta_ref=5.0)(tok)          # 失调为 0:就是理想电路的 argmax
    assert torch.equal(w0.sum(-1), torch.ones_like(w0.sum(-1))) and torch.equal(w0.argmax(-1), y0.argmax(-1))
    e = replace(ci.N1, wta=0.02)
    a, b, c, d = (ci.Int4CircuitLM(m, packed, x, seed=s, wta_ref=5.0) for x, s in ((e, 3), (e, 3), (e, 4), (ci.N1, 3)))
    assert torch.equal(a.wta_offset, b.wta_offset) and not torch.equal(a.wta_offset, c.wta_offset)
    assert a.wta_offset.shape == (m.vocab,) and 0.05 < a.wta_offset.std().item() < 0.2           # 0.02 × 5 = 0.1
    for n in ("Wq", "W2"):                                                 # 其余误差和同一块芯片不用赢者通吃时完全一样
        assert torch.equal(a.sims[0].xb[n].W_eff, d.sims[0].xb[n].W_eff)
    assert torch.equal(a.head_xb.W_eff, d.head_xb.W_eff) and torch.equal(a.emb_xb.W_eff, d.emb_xb.W_eff)
    s = replace(e, read_noise=0.0, write_err=0.0, read_err=0.0)            # 只留静态误差,批量和逐句一样
    ckt = ci.Int4CircuitLM(m, packed, s, seed=4, wta_ref=5.0)
    prefixes = [r[:3] for r in sl.ids if len(r) > 3][:9]
    cut = lambda row: row[:row.index(PAD)] if PAD in row else row
    assert beam_by_length(ckt, prefixes, 1, 8, 0.0, 4) == [cut(greedy_generate(ckt, p, 8)) for p in prefixes]


def _nodal(Gp, Gn, r):
    """独立写的稠密节点方程(numpy):Gp、Gn [行, 权重] 是电导(S)。每行一条行线,单元依次是 +、−、+、−…;
    行线左端驱动、位线在最后一行之后钳在 0 V。返回 [行, 权重]:该行加 1 V 时正位线减负位线的钳位电流(A)。"""
    import numpy as np
    M, K = Gp.shape
    N = 2 * K
    G = np.zeros((M, N))
    G[:, 0::2], G[:, 1::2] = Gp, Gn
    g, row, bit = 1.0 / r, lambda i, j: i * N + j, lambda i, j: M * N + i * N + j
    A, rhs = np.zeros((2 * M * N, 2 * M * N)), np.zeros((2 * M * N, M))
    for i in range(M):
        for j in range(N):
            a, b = row(i, j), bit(i, j)
            A[a, a] += G[i, j]; A[a, b] -= G[i, j]; A[b, b] += G[i, j]; A[b, a] -= G[i, j]
            A[a, a] += g                                       # 左边一段
            if j == 0:
                rhs[a, i] += g
            else:
                A[a, row(i, j - 1)] -= g; A[row(i, j - 1), a] -= g; A[row(i, j - 1), row(i, j - 1)] += g
            A[b, b] += g                                       # 下边一段
            if i < M - 1:
                A[b, bit(i + 1, j)] -= g; A[bit(i + 1, j), b] -= g; A[bit(i + 1, j), bit(i + 1, j)] += g
    v = np.linalg.solve(A, rhs)
    I = np.stack([v[bit(M - 1, j)] * g for j in range(N)], 1)  # 钳位电流 = 最后一行的位线节点 / r
    return I[:, 0::2] - I[:, 1::2]


def test_wire_resistance_matches_nodal_equations():
    import numpy as np
    from snn_spec.circuit import G_WINDOW, wired_codes
    rng = np.random.default_rng(0)
    g_p, g_n = torch.tensor(rng.uniform(0, 7.07, (5, 6))), torch.tensor(rng.uniform(0, 7.07, (5, 6)))   # [输出, 输入]
    dg = G_WINDOW / 7
    for r in (1.0, 300.0):                                     # 300 Ω 时导线压降很大,检查的不是一阶近似
        w = wired_codes(g_p, g_n, r, 7, 0)
        # 行 0 离钳位最近:独立方程里把行倒过来
        ref = _nodal((g_p.T.numpy() * dg)[::-1], (g_n.T.numpy() * dg)[::-1], r)[::-1].T / dg
        assert np.abs(w.numpy() - ref).max() < 1e-9 * np.abs(ref).max()
        assert np.abs(ref - (g_p - g_n).numpy()).max() > 1e-4  # 线电阻确实起作用
    # 切块:4 × 4 个单元 = 4 行 × 2 个权重,每块各自解,末尾不满的块也对
    w = wired_codes(g_p, g_n, 50.0, 7, 4)
    for i0 in (0, 4):
        for o0 in (0, 2, 4):
            a, b = g_p[o0:o0 + 2, i0:i0 + 4], g_n[o0:o0 + 2, i0:i0 + 4]
            ref = _nodal((a.T.numpy() * dg)[::-1], (b.T.numpy() * dg)[::-1], 50.0)[::-1].T / dg
            assert np.abs(w[o0:o0 + 2, i0:i0 + 4].numpy() - ref).max() < 1e-9 * np.abs(ref).max()
    assert torch.allclose(wired_codes(g_p, g_n, 0.0, 7, 4), g_p - g_n, atol=1e-14)
    # 一次只有一行有输入、其余行断开:独立方程里把其余行的器件去掉,逐行解
    for r, tile, blocks in ((1.0, 0, [(slice(0, 6), slice(0, 5))]), (300.0, 0, [(slice(0, 6), slice(0, 5))]),
                            (50.0, 4, [(slice(i, i + 4), slice(o, o + 2)) for i in (0, 4) for o in (0, 2, 4)])):
        w = wired_codes(g_p, g_n, r, 7, tile, one_row=True)
        for si, so in blocks:
            a, b = g_p[so, si].T.numpy() * dg, g_n[so, si].T.numpy() * dg
            for i in range(len(a)):
                keep = np.zeros((len(a), 1)); keep[i] = 1.0
                ref = _nodal((a * keep)[::-1], (b * keep)[::-1], r)[::-1][i] / dg
                assert np.abs(w[so, si][:, i].numpy() - ref).max() < 1e-9 * np.abs(ref).max()
    assert torch.allclose(wired_codes(g_p, g_n, 0.0, 7, 4, one_row=True), g_p - g_n, atol=1e-14)


def _dense(G, r_row, r_bit, drive, clamp):
    """逐段列出的稠密节点方程:G [行, 列](行 0 离钳位最远),返回 [行, 列]:行 i 加 1 V、其余行 0 V 时列 j 的钳位电流。"""
    import numpy as np
    M, N = G.shape
    a, b = (lambda i, j: i * N + j), (lambda i, j: M * N + i * N + j)
    A, rhs = np.zeros((2 * M * N, 2 * M * N)), np.zeros((2 * M * N, M))

    def link(p, q, y):
        A[p, p] += y
        if q is not None:
            A[q, q] += y; A[p, q] -= y; A[q, p] -= y

    for i in range(M):
        for j in range(N):
            link(a(i, j), b(i, j), G[i, j])
            link(a(i, j), a(i, j - 1) if j else None, 1 / (r_row + (0 if j else drive)))
            link(b(i, j), b(i + 1, j) if i < M - 1 else None, 1 / (r_bit + (0 if i < M - 1 else clamp)))
        rhs[a(i, 0), i] = 1 / (r_row + drive)
    x = np.linalg.solve(A, rhs)
    return np.stack([x[b(M - 1, j)] / (r_bit + clamp) for j in range(N)], 1)


def test_unequal_wires_driver_and_clamp_match_nodal_equations():
    import numpy as np
    from snn_spec.circuit import solve_wires, solve_wires_one_row
    rng = np.random.default_rng(1)
    for M, N in ((7, 6), (1, 4), (5, 1), (1, 1)):
        G = rng.uniform(1e-6, 100e-6, (M, N))
        for r_row, r_bit, drive, clamp in ((0.116, 0.542, 0.0, 0.0), (20.0, 300.0, 0.0, 0.0), (300.0, 20.0, 700.0, 0.0), (20.0, 300.0, 0.0, 900.0), (50.0, 200.0, 400.0, 600.0)):
            ends = (r_row / r_bit, drive / r_bit, clamp / r_bit)
            out = solve_wires(torch.tensor(G * r_bit)[None], *ends)[0].numpy() / r_bit
            ref = _dense(G, r_row, r_bit, drive, clamp)
            assert np.abs(out - ref).max() < 1e-9 * np.abs(ref).max()
            one = solve_wires_one_row(torch.tensor(G * r_bit), *ends).numpy() / r_bit
            for i in range(M):                                 # 其余行断开:独立方程里把其余行的器件去掉
                keep = np.zeros((M, 1)); keep[i] = 1.0
                ref = _dense(G * keep + 1e-30, r_row, r_bit, drive, clamp)[i]
                assert np.abs(one[i] - ref).max() < 1e-9 * np.abs(ref).max()


def test_layout_wire_axes(cfg, sl):
    from experiments.stress4 import AXES, LAY_BIT, LAY_ROW
    e = AXES["l64co"][1](0.55)
    assert (e.r_wire, e.wire_row, e.tile, e.tile_cal, e.emb_open, e.wire_drive, e.wire_clamp) == (0.55, LAY_ROW, 64, True, True, 0.0, 0.0)
    e = AXES["end64o"][1](20.0)
    assert (e.r_wire, e.tile_cal, e.wire_drive, e.wire_clamp) == (LAY_BIT, False, 20.0, 20.0)
    for a, cal in (("end32o", False), ("end32co", True)):
        assert AXES[a][1](20.0) == ci.replace(AXES["end64o"][1](20.0), tile=32, tile_cal=cal)
    m, packed = _model("binres", cfg, sl)
    big = lambda **kw: ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, side=True, r_wire=50.0, tile=16, emb_open=True, **kw), seed=3)
    ideal, same = ci.Int4CircuitLM(m, packed, ci.Errors(side=True), seed=3), big()
    err = lambda c, n: (n(c).W_eff - n(ideal).W_eff).pow(2).mean().item()
    for n in (lambda c: c.head_xb, lambda c: c.emb_xb, lambda c: c.sims[0].xb["W1"]):
        assert err(big(wire_row=0.2), n) < err(same, n) < min(err(big(wire_drive=500.0), n), err(big(wire_clamp=500.0), n))


def test_wire_options_reach_the_solver(cfg, sl, monkeypatch):
    """换掉 wired_codes 的诊断脚本要和它的参数一致;线电阻是 0 时不能悄悄忽略驱动器和钳位的电阻。"""
    import snn_spec.circuit as sc
    from experiments.diag.wire_shape import short_bitlines
    m, packed = _model("binres", cfg, sl)
    e = ci.replace(ci.IDEAL, side=True, r_wire=5.0, tile=16, tile_cal=True, emb_open=True, wire_row=0.3)
    want = ci.Int4CircuitLM(m, packed, e, seed=3).head_xb.W_eff
    monkeypatch.setattr(sc, "wired_codes", short_bitlines)
    assert torch.equal(ci.Int4CircuitLM(m, packed, e, seed=3).head_xb.W_eff, want)       # 输入不到 128 行,切法没有变
    monkeypatch.undo()
    for kw in (dict(wire_drive=5.0), dict(wire_clamp=5.0)):
        with pytest.raises(ValueError):
            ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, side=True, tile=16, **kw), seed=3)


def test_wire_axes_leave_the_rest_of_the_chip_alone(cfg, sl):
    m, packed = _model("binres", cfg, sl)
    base = ci.Int4CircuitLM(m, packed, ci.N1, seed=3)
    get = lambda c: {"head": c.head_xb, "emb": c.emb_xb, "gate": c.sims[0].gates.xb["Wa"][0], **c.sims[0].xb}
    tiny = ci.Int4CircuitLM(m, packed, ci.replace(ci.N1, r_wire=1e-9, tile=16), seed=3)
    for n, a in get(base).items():                             # 线电阻趋于 0:同一块芯片(编程误差的随机数没有变)
        assert torch.allclose(a.W_eff, get(tiny)[n].W_eff, atol=1e-5 * a.W_eff.abs().max().item()), n
        assert torch.equal(a.noisy(torch.ones(3, 5)), get(tiny)[n].noisy(torch.ones(3, 5))), n      # 读噪声的随机数也没变
    big = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, side=True, r_wire=100.0, tile=16), seed=3)
    ideal = ci.Int4CircuitLM(m, packed, ci.Errors(side=True), seed=3)
    assert all(not torch.equal(a.W_eff, get(big)[n].W_eff) for n, a in get(ideal).items() if n != "gate")
    # 嵌入表:行线是 token。只有一行加电压时电流只会变小,而且沿行线越远掉得越多
    e0, e1 = ideal.emb_xb.W_eff, big.emb_xb.W_eff
    on = e0 != 0
    assert e1.shape == e0.shape and (e1[on] / e0[on]).max() < 1.0
    # 嵌入表没有输入的行断开:只有嵌入表变,而且压降更小
    opened = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, side=True, r_wire=100.0, tile=16, emb_open=True), seed=3)
    assert all(torch.equal(a.W_eff, get(opened)[n].W_eff) == (n != "emb") for n, a in get(big).items())
    on = e0 != 0
    assert (e0 - opened.emb_xb.W_eff)[on].pow(2).mean() < (e0 - e1)[on].pow(2).mean()
    # 校准后的回归斜率是 1
    cal = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, side=True, r_wire=100.0, tile=0, tile_cal=True), seed=3)
    a, b = ideal.head_xb.W_eff.double(), cal.head_xb.W_eff.double()
    on = (a ** 2).sum(1) > 0
    assert torch.allclose(((a * b).sum(1) / (a ** 2).sum(1))[on], torch.ones(int(on.sum()), dtype=torch.float64), atol=1e-5)
    with pytest.raises(ValueError):
        ci.Int4CircuitLM(m, packed, ci.replace(ci.N1, r_wire=1.0, tile=16, pairs=2), seed=3)


def test_head_readout_options(cfg, sl):
    m, packed = _model("binres", cfg, sl)
    tok = torch.randint(0, sl.vocab_size, (3, 6))
    ideal = ci.Int4CircuitLM(m, packed, ci.IDEAL, seed=3)
    y = ideal(tok)
    # 没有误差的比较器树 = argmax,并列时也取下标小的
    tree = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, tree=0.0), seed=3, wta_ref=1.0)
    assert len(tree.tree) == math.ceil(math.log2(sl.vocab_size)) and sum(len(x) for x in tree.tree) == sl.vocab_size - 1
    assert torch.equal(tree(tok).argmax(-1), y.argmax(-1)) and torch.equal(tree(tok).sum(-1), torch.ones(3, 6))
    tied = torch.zeros(2, sl.vocab_size); tied[0, [5, 9]] = 1.0; tied[1, [2, 7, sl.vocab_size - 1]] = 3.0
    assert tree._tree(tied).argmax(-1).tolist() == [5, 2]
    # 静态失调:每块芯片固定;动态噪声:每次不同
    st = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, tree=50.0), seed=3, wta_ref=1.0)
    dy = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, tree_noise=50.0), seed=3, wta_ref=1.0)
    z = torch.zeros(64, sl.vocab_size)
    assert torch.equal(st._tree(z), st._tree(z)) and len(st._tree(z).argmax(-1).unique()) == 1
    assert not torch.equal(dy._tree(z), dy._tree(z))
    # 只有一个比较器有失调时:它前面那一路要大过失调才输(第 0 级第 0 个,失调 −2:第 0 路要比第 1 路大 2 以上才赢)
    st.tree = [torch.zeros_like(t) for t in st.tree]; st.tree[0][0] = -2.0
    x = torch.full((2, sl.vocab_size), -9.0); x[0, 0], x[0, 1], x[1, 0], x[1, 1] = 1.5, 0.0, 2.5, 0.0
    assert st._tree(x).argmax(-1).tolist() == [1, 0]
    # 固定参考的 ADC:量程外截断,量程内误差不超过半级
    f = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, adc_bits=4, adc_fs="fixed"), seed=3, adc_range=(-1.0, 2.0))
    v = torch.tensor([[-5.0, -1.0, 0.3, 1.99, 7.0]])
    q = f._adc(v)
    assert q[0, 0] == -1.0 and q[0, 4] == 2.0 and (q - v)[0, 1:4].abs().max() <= 0.1 + 1e-6 and len(f._adc(torch.linspace(-3, 3, 999)).unique()) == 16
    # 上端取每次最大的 logit:最大的不截断;下端是 0 时和有符号、多 1 位的 "top" 只差码的个数(2^b − 1 级对 2^b − 1 级,逐位相同)
    u = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, adc_bits=4, adc_fs="topu"), seed=3, adc_range=(0.0, 2.0))
    t5 = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, adc_bits=5, adc_fs="top"), seed=3)
    r = torch.randn(50, sl.vocab_size) * 3
    assert torch.allclose(u._adc(r), t5._adc(r).clamp(min=0), atol=1e-5) and torch.allclose(u._adc(r).amax(-1), r.amax(-1), atol=1e-5)
    assert (u._adc(-r.abs() - 0.1) == 0).all()                  # 整排都不高于下端时全部截到下端
    # 每一列的增益:其余误差逐位不变
    a, b = (ci.Int4CircuitLM(m, packed, ci.replace(ci.N1, read_noise=0.0, head_gain=g), seed=3) for g in (0.0, 0.1))
    ya, yb = a.step(tok[:, 0], a.init_state(3))[0], b.step(tok[:, 0], b.init_state(3))[0]
    assert torch.allclose(yb, ya * b.col_gain, atol=1e-6) and 0.05 < (b.col_gain - 1).std() < 0.15
    # 传电压的误差:加在赢的电压上,到下一级才起作用;比较器的失调不因为多了这一项而变
    p0 = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, tree_pass=0.0), seed=3, wta_ref=1.0)
    assert torch.equal(p0._tree(z + y[0, :1]), tree._tree(z + y[0, :1])) and p0.tree_sigma == 0 and all((t == 0).all() for t in p0.tree)
    both = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, tree=50.0, tree_pass=50.0), seed=3, wta_ref=1.0)
    only = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, tree=50.0), seed=3, wta_ref=1.0)
    assert all(torch.equal(s, t) for s, t in zip(both.tree, only.tree)) and [len(t) for t in both.tree_pass] == [len(t) for t in both.tree]
    p0.tree_pass = [torch.zeros_like(t) for t in p0.tree_pass]; p0.tree_pass[0][0] = -2.0     # 第 0 级第 0 个比较器的赢家传下去时少 2
    x = torch.full((3, sl.vocab_size), -9.0)
    x[0, 0], x[0, 1] = 1.5, 0.0                                 # 同一个比较器里比:不受影响
    x[1, 1], x[1, 2] = 1.5, 0.0                                 # 下一级比:1.5 − 2 < 0,第 2 路赢
    x[2, 1], x[2, 2] = 2.5, 0.0
    assert p0._tree(x).argmax(-1).tolist() == [0, 2, 1]
    # 量程留余量:下端低于 0 时两端都留,下端是 0 时只留上端;只能用在固定参考上
    g = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, adc_bits=4, adc_fs="fixed", adc_margin=0.2), seed=3, adc_range=(-1.0, 2.0))
    h = ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, adc_bits=4, adc_fs="fixed", adc_margin=0.2), seed=3, adc_range=(0.0, 2.0))
    assert g.adc_range == pytest.approx((-1.6, 2.6)) and h.adc_range == pytest.approx((0.0, 2.4)) and f.adc_range == (-1.0, 2.0)
    for bad in (dict(tree=0.1), dict(tree_pass=0.1), dict(adc_bits=4, adc_fs="top", adc_margin=0.2), dict(tree=0.1, wta=0.1), dict(adc_bits=4, adc_fs="fixed")):
        with pytest.raises(ValueError):
            ci.Int4CircuitLM(m, packed, ci.replace(ci.IDEAL, **bad), seed=3)


def test_aging_model():
    from snn_spec.aging import KINDS, aged, drift_exponent, flicker, interp
    T = lambda *v: torch.tensor(v, dtype=torch.float64)
    g = T(0.01, 0.15, 0.5, 1.0)
    z = torch.zeros_like(g)
    # 漂移指数和 1/f 噪声系数:和 AIHWKit 的公式逐点对(手算)
    for chip, mu, sd, q in (("pcm", (0.0957801, 0.0538054, 0.049, 0.049), (0.045, 0.0178140, 0.008, 0.008), (0.0088 / 0.01 ** 0.65, 0.0088 / 0.15 ** 0.65, 0.0088 / 0.5 ** 0.65, 0.0088)),
                            ("hermes", (0.13, 0.070729, 0.0564, 0.0174), (0.04, 0.0204654, 0.012075, 0.0055), (0.0397203, 0.0185976, 0.0217, 0.0168))):
        assert all(torch.allclose(a, T(*b), atol=1e-6) for a, b in zip((*drift_exponent(chip, g), flicker(chip, g)), (mu, sd, q)))
    # G(t) = G0·((t + t0)/t0)^(-ν);x = 0 不变(带 1/f 噪声的除外);ν 翻负时取绝对值
    assert torch.allclose(aged(g, g, "pcm", 1980.0, z)[-1], T(100.0 ** -0.049)[0])
    for k in KINDS:
        assert torch.equal(aged(g, g, k, 0.0, z + 1, z), g)
    assert (aged(g, g, "pcm", 1e6, z - 50) <= g).all()
    assert torch.equal(aged(g, g, "pcm_mean", 1e4, z + 1), aged(g, g, "pcm", 1e4, z))
    full = aged(g, g, "pcm_full", 86400.0, z, z + 1) / aged(g, g, "pcm", 86400.0, z) - 1
    assert torch.allclose(full[1:], T(0.0088 / 0.15 ** 0.65, 0.0088 / 0.5 ** 0.65, 0.0088) * math.sqrt(math.log(86420.00000025 / 5e-7)), rtol=1e-6)
    # CMO:1 天平均移 −1.012 µS,标准差 0.889 µS;截在 0 以上;cmo_off 的 G_off 器件不移
    d = (aged(g, g, "cmo", 86400.0, z) - g) * 100
    assert torch.allclose(d[1:], z[1:] - 1.01164, atol=1e-4) and aged(g, g, "cmo", 86400.0, z)[0] == 0 and aged(g, g, "cmo_off", 86400.0, z)[0] == g[0]
    assert torch.allclose((aged(g, g, "cmo", 86400.0, z + 1) - aged(g, g, "cmo", 86400.0, z))[1:] * 100, z[1:] + 0.88920, atol=1e-4)
    # 温度:RRAM 16 µS 的电阻每 K 降 0.42%;PCM 的 E = 0.035 eV,升 40 K 乘 exp(E/k·(1/300 − 1/340)),按编程后的电导查
    h = T(0.16, 1.0)
    assert torch.allclose(aged(h, h, "rram_t", 40.0, h * 0), T(0.16 / (1 - 0.0042 * 40), 1.0 / (1 - 0.0002 * 40)))
    assert torch.allclose(aged(g, g, "rram_t_x", 40.0, z)[0], T(0.01 * 2.2)[0]) and torch.equal(aged(g, g, "rram_t_x", 40.0, z)[1:], aged(g, g, "rram_t", 40.0, z)[1:])
    assert torch.allclose(aged(g, z + 0.01, "pcm_t", 40.0, z)[-1], T(1.1726708)[0], atol=1e-6)
    assert torch.allclose(interp(T(0.0, 1.5, 9.0), ((1.0, 10.0), (2.0, 20.0), (3.0, 0.0))), T(10.0, 15.0, 0.0))
    with pytest.raises(ValueError):
        aged(g, g, "nope", 1.0, z)


def test_followup_aging_axes():
    """2026-12-22 05:30 PT 补充的 8 条轴:和原来的轴只差写明的那一项。"""
    from dataclasses import asdict
    from experiments.stress4 import stress_jobs
    j = stress_jobs()
    diff = lambda a, b: {k for k, v in asdict(j[a][2]).items() if v != asdict(j[b][2])[k]}
    assert diff("pcmn=3600.0", "pcmf=3600.0") == diff("hermn=0.0", "hermf=0.0") == {"age"}
    assert (j["pcmn=3600.0"][2].age, j["hermn=0.0"][2].age) == ("pcm", "hermes")
    assert diff("pcmfs=3600.0", "pcmf=3600.0") == {"read_noise", "thr_sigma"}
    assert j["pcmfs=3600.0"][2].read_noise == j["pcms=3600.0"][2].read_noise and j["pcmfs=3600.0"][2].thr_sigma == j["pcms=3600.0"][2].thr_sigma
    assert abs(j["pcmfs=31536000.0"][2].read_noise / 0.01 - 2.04) < 0.01
    assert diff("pcmfi=3600.0", "pcmf=3600.0") == {"age_x", "age_cal"} and (j["pcmfi=3600.0"][2].age_x, j["pcmfi=3600.0"][2].age_cal) == (7200.0, 3600.0)
    assert diff("rtmpgb=40.0", "rtmpg=40.0") == diff("rtmpgx=40.0", "rtmpg=40.0") == {"age"}
    assert diff("rtmpr=40.0", "rtmpg=40.0") == diff("ptmpr=40.0", "ptmpg=40.0") == {"age_comp"}


def test_loudest_aging_axes():
    """2026-12-22 10:10 PT 补充的 6 条轴:重测增益时三项电路误差放大同样的倍数;增益在 t 测、用到 m·t。"""
    from dataclasses import asdict
    from experiments.stress4 import stress_jobs
    j = stress_jobs()
    diff = lambda a, b: {k for k, v in asdict(j[a][2]).items() if v != asdict(j[b][2])[k]}
    assert diff("pcmfa=3600.0", "pcmfs=3600.0") == {"offset"}
    e, n1 = j["pcmfa=2592000.0"][2], ci.N1
    assert e.offset / n1.offset == pytest.approx(e.read_noise / n1.read_noise) == pytest.approx(e.thr_sigma / n1.thr_sigma) == pytest.approx((2592020.0 / 20.0) ** 0.05)
    for name, m in (("pcmi20", 2.0), ("pcmi15", 1.5), ("pcmi12", 1.2)):
        assert diff(f"{name}=3600.0", "pcmfa=3600.0") == {"age_x", "age_cal"}                                     # 放大的倍数按测增益的时候算
        assert (j[f"{name}=3600.0"][2].age_x, j[f"{name}=3600.0"][2].age_cal) == (m * 3600.0, 3600.0)
    assert diff("rtmprb=40.0", "rtmpr=40.0") == diff("rtmprx=40.0", "rtmpr=40.0") == {"age"}
    assert (j["rtmprb=40.0"][2].age, j["rtmprx=40.0"][2].age) == ("rram_t_b", "rram_t_x")


def test_wire_scale_all(cfg, sl):
    """--scale all:读噪声、阈值失配、嵌入表比较器的失调都乘每个输出的 1 / 斜率;别的不变;没有线电阻时什么都不变。"""
    from experiments.diag.wire_noise import DRIVES, scaled_chip
    m, packed = _model("ternres", cfg, sl)
    ideal = ci.Int4CircuitLM(m, packed, ci.Errors(side=True), 0)
    e = ci.replace(ci.N1, r_wire=20.0, tile=64, tile_cal=True, emb_open=True)
    a, b = scaled_chip(m, packed, e, 3, ideal), scaled_chip(m, packed, e, 3, ideal, "all")
    n = 0
    for sa, sb in zip(a.sims, b.sims):
        for w, name in DRIVES.items():
            k, x, y = sb.xb[w].noise_scale, sa.neu[name], sb.neu[name]
            x.init_state((1, k.numel()), k.device)
            assert torch.equal(k, sa.xb[w].noise_scale) and torch.equal(sa.xb[w].W_eff, sb.xb[w].W_eff) and (k >= 1).all()
            assert torch.allclose(y.th / y.thr - 1, (x.th / x.thr - 1) * k, atol=1e-6)
            n += int((k > 1.001).any())
        assert sb.neu["pre"].th is None                                                                        # 不经过校准,失配照原样抽
    assert n and torch.allclose(b.errors.offset, e.offset * b.emb_xb.noise_scale) and a.errors.offset == e.offset
    tok = torch.randint(0, sl.vocab_size, (2, 5))
    assert b(tok).shape == a(tok).shape
    e0 = ci.replace(e, r_wire=0.0, sigma_g=0.0)
    c, d = scaled_chip(m, packed, e0, 3, ideal, "all"), ci.Int4CircuitLM(m, packed, e0, 3)
    assert torch.allclose(c(tok), d(tok), atol=1e-4)
    with pytest.raises(ValueError):
        scaled_chip(m, packed, ci.replace(e, tile_cal=False), 3, ideal, "all")


def test_aging_in_the_circuit(cfg, sl):
    m, packed = _model("ternres", cfg, sl)
    tok = torch.randint(0, sl.vocab_size, (3, 6))
    n1 = ci.N1
    W = lambda c: [x.W_eff for s in c.sims for x in list(s.xb.values()) + [y for p in s.gates.xb.values() for y in p]] + [c.head_xb.W_eff, c.emb_xb.W_eff]
    chip = lambda **kw: ci.Int4CircuitLM(m, packed, ci.replace(n1, **kw), seed=3)
    a, zero = chip(), chip(age="pcm", age_x=0.0)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(W(a), W(zero))) and torch.allclose(a(tok), zero(tok), atol=1e-4)      # 值 0 = 不漂
    a, b = chip(), chip(age="pcm", age_x=86400.0)
    assert torch.equal(a.sims[0].xb["Wq"].gen.get_state(), b.sims[0].xb["Wq"].gen.get_state())       # 别的随机数不受影响
    assert all(0.4 < (y.abs().sum() / x.abs().sum()).item() < 0.9 for x, y in zip(W(a), W(b)))
    g = chip(age="pcm", age_x=86400.0, age_comp="mean")                                              # 每个矩阵一个增益:绝对值的平均补回来
    assert all(abs((y.abs().sum() / x.abs().sum()).item() - 1) < 1e-4 for x, y in zip(W(a), W(g)))
    old = chip(age="pcm", age_x=86400.0, age_comp="mean", age_cal=3600.0)                            # 1 小时时测的增益用到 1 天:补不够,而且和漂移的比例一致
    fresh = chip(age="pcm", age_x=3600.0)
    for x, y, u, v in zip(W(a), W(b), W(old), W(fresh)):
        assert torch.allclose(u, y * (x.abs().sum() / v.abs().sum()), rtol=1e-4, atol=1e-6)
    n = ci.Int4CircuitLM(m, packed, ci.IDEAL, seed=3).sims[0].xb["Wq"].W_eff
    fit = chip(age="hermes", age_x=86400.0, age_comp="fit").sims[0].xb["Wq"].W_eff
    assert abs(((fit * n).sum() / (n * n).sum()).item() - 1) < 1e-4
    y = chip(age="pcm", age_x=86400.0, tile=64, tile_cal=True).sims[0].xb["Wq"].W_eff
    assert n.shape[1] <= 64 and torch.allclose((y * n).sum(1), (n * n).sum(1), rtol=1e-4)            # 每个输出的回归斜率 = 1
    # CPU 上漂移的随机数和编程误差不能是同一串
    codes, step = torch.randint(-7, 8, (200, 200)).float(), 1.0
    kw = dict(step=step, n_full=7, prog="abs", sigma_g=0.02, seed=5_000_015)
    prog = CrossbarModel(codes, **kw).W_eff - codes
    drift = CrossbarModel(codes, **kw, age=("cmo", 3600.0)).W_eff - codes - prog
    assert abs(torch.corrcoef(torch.stack((prog.flatten(), drift.flatten())))[0, 1]) < 0.25 and drift.std() > 0.05                 # 截在 0 以上带来一点相关
    with pytest.raises(ValueError):
        chip(age="pcm", age_x=1.0, pairs=2, tile=64, tile_cal=True)
    with pytest.raises(ValueError):
        chip(age="pcm", age_x=1.0, stuck=0.001)


def test_pairs_age_independently(cfg, sl):
    """每个器件各自编程、各自漂移,k 对取平均,增益按平均之后的定;pairs = 1 不变,不漂时等于原来的 pairs。"""
    from snn_spec.aging import aged
    from snn_spec.circuit import AGE_SEED, G_OFF_RATIO, program_pair
    n = torch.randint(-7, 8, (40, 50)).float()
    kw = dict(step=1.0, n_full=7, prog="hermes", sigma_g=1.0, seed=11)
    xb = lambda **k: CrossbarModel(n, **kw, **k).W_eff
    assert torch.equal(xb(age=("hermes_full", 3600.0), age_comp="fit"), xb(age=("hermes_full", 3600.0), age_comp="fit", pairs=1))
    assert torch.allclose(xb(pairs=3), xb(pairs=3, age=("pcm", 0.0)), atol=1e-5)
    # 另写一遍:两对器件,编程误差从同一个发生器依次抽,漂移的随机数从另一个依次抽
    gen, drift = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11 + AGE_SEED)
    g_off = 7 * G_OFF_RATIO
    g_on, total = 7 + g_off, 0
    made = [program_pair(n, 7.0, 1.0, "hermes", gen=gen, split=True) for _ in range(2)]
    for g in made:
        for sign, x in ((1, g[0]), (-1, g[1])):
            a, b = torch.randn(n.shape, generator=drift), torch.randn(n.shape, generator=drift)
            total = total + sign * aged(x / g_on, ((sign * n).clamp(min=0) + g_off) / g_on, "hermes_full", 86400.0, a, b) * g_on / 2
    want = total * (n * n).sum() / (total * n).sum()
    assert torch.allclose(xb(pairs=2, age=("hermes_full", 86400.0), age_comp="fit"), want, atol=1e-4)
    # 器件之间独立的部分按 1/√k 变小;所有器件一样的部分(不同电导漂得不一样)不变
    big = torch.randint(-7, 8, (300, 300)).float()
    res = lambda k, kind: (CrossbarModel(big, **{**kw, "sigma_g": 0.0}, pairs=k, age=(kind, 86400.0), age_comp="fit").W_eff - big)
    common = res(1, "hermes_mean")
    assert torch.allclose(common, res(4, "hermes_mean"), atol=1e-4)
    assert (res(4, "hermes") - common).std() / (res(1, "hermes") - common).std() == pytest.approx(0.5, abs=0.03)
    m, packed = _model("ternres", cfg, sl)
    one, two = (ci.Int4CircuitLM(m, packed, ci.replace(ci.N1, pairs=k, age="hermes_full", age_x=3600.0, age_comp="fit", prog="hermes", sigma_g=1.0), seed=3) for k in (1, 2))
    ideal = ci.Int4CircuitLM(m, packed, ci.IDEAL, seed=3)
    err = lambda c: (c.head_xb.W_eff - ideal.head_xb.W_eff).std() + (c.emb_xb.W_eff - ideal.emb_xb.W_eff).std()
    assert err(two) < 0.85 * err(one)


def test_two_device_hermes_fit():
    """每个极性两个器件的 HERMES 参数:和 AIHWKit HermesNoiseModel(num_devices = 2) 的式子逐点比(系数照抄源码);轴只差写明的那几项。"""
    import math
    from dataclasses import asdict
    from experiments.stress4 import stress_jobs
    from snn_spec.aging import PCM_T, drift_exponent, flicker
    from snn_spec.circuit import PROG_CURVES
    assert PCM_T["hermes2"] == (300.0, 512e-9)
    for g in (0.01, 0.05, 0.12, 0.2, 0.35, 0.7, 1.0):
        mu, sd = (v.item() for v in drift_exponent("hermes2", torch.tensor([g])))
        assert mu == pytest.approx(min(max(-0.0387 * math.log(g) - 0.0182, 0.072), 0.13) if g < 0.0945 else -0.0436 * g * g - 0.0126 * g + 0.0736, rel=1e-4)
        assert sd == pytest.approx(min(max(-0.0117 * math.log(g) - 0.0057, 0.0091), 0.04) if g < 0.3055 else -0.0118 * g * g + 0.0093 * g + 0.0073, rel=1e-4)
        want = min(max(-0.0117 * math.log(g) - 0.0069, 0.015), 0.04) if g < 0.16 else 0.0069 * g ** 3 - 0.0280 * g ** 2 + 0.0211 * g + 0.0123
        assert flicker("hermes2", torch.tensor([g])).item() == pytest.approx(want, rel=1e-4)
    c, ref = PROG_CURVES["hermes2"]
    assert (c, ref) == ((0.16603222, 4.71806468, -8.48101252, 4.68961419), 20.7)
    j = stress_jobs()
    diff = lambda a, b: {k for k, v in asdict(j[a][2]).items() if v != asdict(j[b][2])[k]}
    assert diff("hermfa=0.0", "hermf=0.0") == set() and diff("hermfa=3600.0", "hermf=3600.0") == {"read_noise", "thr_sigma", "offset"}
    assert diff("herm2fa=3600.0", "hermfa=3600.0") == {"age", "prog", "read_noise", "thr_sigma", "offset"}                 # t0 不同,放大的倍数也不同
    e, n1 = j["herm2fa=86400.0"][2], ci.N1
    assert e.offset / n1.offset == pytest.approx(e.read_noise / n1.read_noise) == pytest.approx(e.thr_sigma / n1.thr_sigma) == pytest.approx((86700.0 / 300.0) ** 0.04)
    assert (e.age, e.prog, e.sigma_g, e.age_comp, e.age_cal) == ("hermes2_full", "hermes2", 1.0, "fit", None)
    for a in ("herm", "herm2"):
        assert diff(f"{a}i20=3600.0", f"{a}fa=3600.0") == {"age_x", "age_cal"} and (j[f"{a}i20=3600.0"][2].age_x, j[f"{a}i20=3600.0"][2].age_cal) == (7200.0, 3600.0)
