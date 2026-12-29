"""延迟的误差接进 4 bit 芯片:不改别的随机数、每一级都接上、嵌入表的长读窗、各条轴。"""
from dataclasses import replace

import pytest
import torch
from test_circuit_int4 import _model

from experiments import stress4
from experiments.stress4 import AXES, DELAY, N1, no_randomness
from toy_demo import circuit_int4 as ci
from toy_demo.data import all_sequences

IDEAL = ci.Errors(side=True)


@pytest.mark.parametrize("kind", ["binres", "ternres"])
def test_delay_terms_leave_the_rest_of_the_chip_alone(cfg, sl, kind):
    m, packed = _model(kind, cfg, sl)
    base = ci.Int4CircuitLM(m, packed, N1, 5)
    slow = ci.Int4CircuitLM(m, packed, replace(N1, late_tau=0.3, pulse=0.1, pulse_row=0.1, cmp_noise=0.05, reset_short=0.02, leak_shift=0.03, cmp_slot=0.2), 5)
    tok = all_sequences(sl)[:8, :-1]
    base(tok); slow(tok)
    for a, b in zip(base.sims, slow.sims):
        for n in a.xb:
            assert torch.equal(a.xb[n].W_eff, b.xb[n].W_eff)
            assert (b.xb[n].timing.top, b.xb[n].timing.keep) == (cfg_top(a, n), True) and a.xb[n].timing is None
        for n in a.neu:
            assert torch.equal(a.neu[n].th, b.neu[n].th) if hasattr(a.neu[n], "th") else True
        for g in b.gates.xb.values():
            assert all(x.timing is not None and not x.timing.keep for x in g)
    assert torch.equal(base.head_xb.W_eff, slow.head_xb.W_eff) and not slow.head_xb.timing.keep
    assert torch.equal(base.emb_xb.W_eff, slow.emb_xb.W_eff) and base.emb_timing is None


def cfg_top(sim, name):
    L = sim.levels
    a, b = (L["m1"], L["m2"]) if sim.digital_residual else (L["q_in1"], L["q_in2"])
    return dict(Wq=a, Wk=a, Wv=a, Wo=L["pre"], W1=b, W3=b, W2=L["g"] * L["u"])[name]


def test_long_embedding_window_divides_the_timing_errors(cfg, sl):
    m, packed = _model("ternres", cfg, sl)
    a, b = (ci.Int4CircuitLM(m, packed, replace(IDEAL, late_tau=0.4, pulse=-0.1, pulse_row=0.2, emb_long=n), 1) for n in (1.0, 4.0))
    assert (b.emb_timing.tau, b.emb_timing.width) == (a.emb_timing.tau / 4, a.emb_timing.width / 4)
    assert torch.equal(b.emb_timing.w_row, a.emb_timing.w_row / 4)
    tok = torch.arange(sl.vocab_size)
    y, z = (c.emb_timing.one_row(c.emb_xb, tok) for c in (a, b))
    w, r = a.emb_xb.W_eff, a.emb_timing.w_row[:, None]
    d = lambda k: (1 + (-0.1 + r) / k).clamp(min=0)
    late = lambda t, x: t * (1 - torch.exp(-x / t)) * torch.exp(-(1 - x).clamp(min=0) / t)
    assert torch.allclose(y, w * (d(1) - late(0.4, d(1))), atol=1e-5)
    assert torch.allclose(z, w * (d(4) - late(0.1, d(4))), atol=1e-5)


def test_scaled_embedding_reference_undoes_the_common_loss(cfg, sl):
    m, packed = _model("ternres", cfg, sl)
    ideal, off, on = (ci.Int4CircuitLM(m, packed, replace(IDEAL, **kw), 1) for kw in ({}, dict(late_tau=0.8), dict(late_tau=0.8, emb_ref=True)))
    tok = torch.arange(sl.vocab_size)
    assert torch.equal(ideal._embed(tok), on._embed(tok)) and not torch.equal(ideal._embed(tok), off._embed(tok))
    for c in (ideal, on):                                                         # 比较器自己的失调不跟着阈值变小
        c.errors = replace(c.errors, offset=0.1)
    k = 1 - 0.8 * (1 - torch.exp(torch.tensor(-1 / 0.8)).item())
    ideal.errors = replace(ideal.errors, offset=0.1 / k)
    assert torch.equal(ideal._embed(tok), on._embed(tok))


def test_digital_embedding_has_no_timing(cfg, sl):
    m, packed = _model("ternres", cfg, sl)
    c = ci.Int4CircuitLM(m, packed, replace(IDEAL, emb_exact=True, late_tau=0.5, cmp_noise=0.1), 1)
    assert c.emb_timing is None and torch.equal(c._embed(torch.arange(sl.vocab_size)), ci.Int4CircuitLM(m, packed, IDEAL, 1)._embed(torch.arange(sl.vocab_size)))


def test_unknown_axis_is_an_error():
    with pytest.raises(SystemExit):
        stress4.main(["--run", "x", "--ref", "y", "--axes", "late,nope"])


def test_every_axis_runs_and_knows_whether_it_is_random(cfg, sl):
    m, packed = _model("ternres", cfg, sl)
    tok = all_sequences(sl)[:4, :-1]
    for axis, (vals, _) in DELAY.items():
        assert list(vals) == sorted(vals, reverse=axis in ("imax",) or axis.startswith("tw")), axis
        e = AXES[axis][2](vals[len(vals) // 2])
        a, b = (ci.Int4CircuitLM(m, packed, e, seed)(tok) for seed in (1, 2))
        assert no_randomness(e) == torch.equal(a, b) or not no_randomness(e), axis
        assert not no_randomness(AXES[axis][1](vals[0])), axis


def test_shorter_window_axes_use_the_fixed_speeds():
    tw, twf = AXES["tw_slow"][1], AXES["twf_slow"][1]
    a, b = tw(100), twf(100)
    assert a == replace(b, emb_read_noise=a.emb_read_noise, emb_cmp_noise=None) and (b.emb_read_noise, b.emb_cmp_noise) == (N1.read_noise, a.cmp_noise)      # 100 ns 时两种一样
    assert a.late_tau == pytest.approx(0.5547) and a.emb_ref and a.pulse < 0 and a.leak_shift < 0
    a, b, n = tw(10), twf(10), N1
    assert (a.read_noise, a.thr_sigma, a.offset, a.cmp_noise) == (n.read_noise, n.thr_sigma, n.offset, twf(100).cmp_noise)
    assert (b.read_noise, b.thr_sigma, b.offset, b.emb_read_noise) == pytest.approx((10 * n.read_noise, 10 * n.thr_sigma, 5 * n.offset, 5 * n.read_noise))
    assert (b.write_err, b.read_err, b.emb_cmp_noise) == pytest.approx((10 * n.write_err, 10 * n.read_err, 5 * a.cmp_noise)) and (a.write_err, a.emb_cmp_noise) == (n.write_err, None)
    assert b.cmp_noise == pytest.approx(10 * a.cmp_noise) and b.late_tau == a.late_tau == pytest.approx(5.547) and a.i_max == 0
    assert twf(1000).read_noise == n.read_noise
