"""延迟的误差接进 4 bit 芯片:不改别的随机数、每一级都接上、嵌入表的长读窗、各条轴。"""
from dataclasses import replace

import pytest
import torch
from test_circuit_int4 import _model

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
    one = lambda t: t * (1 - torch.exp(torch.tensor(-1 / t)))
    assert torch.allclose(y, w * (1 - 0.1 + r) * (1 - one(0.4)), atol=1e-5)
    assert torch.allclose(z, w * (1 + (-0.1 + r) / 4) * (1 - one(0.1)), atol=1e-5)


def test_every_axis_runs_and_knows_whether_it_is_random(cfg, sl):
    m, packed = _model("ternres", cfg, sl)
    tok = all_sequences(sl)[:4, :-1]
    for axis, (vals, _) in DELAY.items():
        assert list(vals) == sorted(vals, reverse=axis in ("imax",) or axis.startswith("tw")), axis
        e = AXES[axis][2](vals[len(vals) // 2])
        a, b = (ci.Int4CircuitLM(m, packed, e, seed)(tok) for seed in (1, 2))
        assert no_randomness(e) == torch.equal(a, b) or not no_randomness(e), axis
        assert not no_randomness(AXES[axis][1](vals[0])), axis
