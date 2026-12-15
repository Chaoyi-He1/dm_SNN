"""4 bit 模型的行为级电路:理想时与软件相同、器件级编程误差的统计、两种映射、失配神经元、批量生成与重排。"""
import sys
sys.dont_write_bytecode = True

import toy_demo  # noqa: E402,F401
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


def test_low_mapping_scales_the_peripheral_errors():
    lo = ci.CONFIGS["N1_low"]
    assert lo.read_noise == pytest.approx(0.01 * 15 / 7) and lo.thr_sigma == pytest.approx(0.02 * 15 / 7)
    assert (lo.sigma_g, lo.offset, lo.read_err) == (ci.N1.sigma_g, ci.N1.offset, ci.N1.read_err) and lo.mapping == "low"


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
