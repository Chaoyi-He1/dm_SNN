"""参数 4 bit 量化:取整与步长、假量化的梯度、嵌入表无损、挂上 / 取下等价、打包往返、整数域 LIF 等价、训练能跑。"""
import math
import sys
sys.dont_write_bytecode = True

import toy_demo  # noqa: E402,F401
import pytest
import torch
import torch.nn.functional as F

from snn_spec.neurons import TernaryLIF
from toy_demo import weight_quant as wq
from toy_demo.binary_residual import BinaryResidualLM, TernaryClampResidualLM
from toy_demo.data import all_sequences, split_inputs_targets
from toy_demo.model import SpikingLM


def _model(kind, cfg, sl, levels=4, seed=0):
    torch.manual_seed(seed)
    if kind == "binres":
        m = BinaryResidualLM(cfg, sl.vocab_size, leak=0.9, merge="src", levels=levels)
    elif kind == "ternres":
        m = TernaryClampResidualLM(cfg, sl.vocab_size, leak=0.9, levels=levels)
    else:
        m = SpikingLM(cfg, sl.vocab_size, leak=0.9)
    with torch.no_grad():                                   # 默认阈值 1.0 时小模型几乎不发放
        for n, p in m.named_parameters():
            if n.endswith("log_thr") and p.requires_grad:
                p.fill_(-1.7)
    return m


KINDS = ("binres", "ternres", "spiking")


def test_steps_and_codes():
    w = torch.randn(64, 32)
    w[0, 0] = 40.0                                          # 离群值:按最大值定步长会把其余的压到 0 附近
    s_mse, s_max = wq.mse_step(w, 7), wq.max_step(w, 7)
    err = lambda s: (w - wq.fake_quant(w, torch.tensor(s), 7)).pow(2).sum().item()
    assert s_max == pytest.approx(40 / 7) and err(s_mse) <= err(s_max)
    c = wq.codes_of(w, s_mse, 7)
    assert c.min() >= -7 and c.max() <= 7 and c.dtype == torch.int8
    assert torch.allclose(c * s_mse, wq.fake_quant(w, torch.tensor(s_mse), 7))
    assert wq.mse_step(torch.zeros(3), 7) == 1.0


def test_fake_quant_gradients_are_lsq():
    w = torch.tensor([0.26, -0.9, 5.0, -5.0], requires_grad=True)
    s = torch.tensor(0.2, requires_grad=True)
    wq.fake_quant(w, s, 7).sum().backward()
    assert torch.equal(w.grad, torch.tensor([1.0, 1.0, 0.0, 0.0]))
    inside = sum(round(x / 0.2) - x / 0.2 for x in (0.26, -0.9))
    assert s.grad.item() == pytest.approx(inside + 7 - 7, abs=1e-5)


def test_mantissa_round():
    x = torch.tensor([1.0, 15.4, 15.6, 0.013, 100.0, 7.9])
    v, m, e = wq.mantissa_round(x)
    assert ((m >= 8) & (m <= 15)).all() and torch.allclose(v, m * 2.0 ** e)
    assert ((v - x).abs() / x <= 1 / 16 + 1e-6).all()
    assert v[0] == 1.0 and v[1] == 15.0 and v[2] == 16.0


@pytest.mark.parametrize("kind", ["binres", "ternres"])
@pytest.mark.parametrize("levels", [1, 2, 4, 8])
def test_embedding_codes_are_lossless(cfg, sl, kind, levels):
    m = _model(kind, cfg, sl, levels)
    tok = all_sequences(sl)[:6, :-1]
    before, r0 = m(tok), m.q_emb(m.emb.weight)
    c = wq.snap_embedding(m)
    assert torch.equal(m.q_emb(m.emb.weight), r0) and torch.equal(m(tok), before)
    assert c.abs().max() == levels and (kind == "ternres" or c.min() == 0)
    assert torch.equal(c.float() / levels, r0)


@pytest.mark.parametrize("kind", KINDS)
def test_attach_bake_export_load_agree(cfg, sl, kind):
    """假量化的前向 = 取下后的前向 = 只用打包的 4 bit 码重建的模型的前向。"""
    m = _model(kind, cfg, sl)
    tok = all_sequences(sl)[:6, :-1]
    keys = set(m.state_dict())
    wq.attach(m)
    fake = m(tok)
    codes = wq.bake(m)
    assert set(m.state_dict()) == keys and "forward" not in m.__dict__
    baked, recs = m(tok, record=True)
    assert torch.equal(baked, fake)
    assert sum(r[0]["o_spk"].abs().sum().item() for r in recs) > 0           # 不是全 0 的空测试
    for name, c in codes.items():
        if "codes" in c and name != "emb.weight":
            mod, attr = name.rsplit(".", 1)
            p = getattr(m.get_submodule(mod), attr)
            assert torch.allclose(c["codes"] * c["scale"], p, atol=1e-6) and p.unique().numel() <= 15
    fresh = wq.load_codes(_model(kind, cfg, sl, seed=1), wq.export_codes(codes))
    assert torch.equal(fresh(tok), baked)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")
@pytest.mark.parametrize("seed", range(4))
def test_rebuild_on_cpu_matches_model_quantised_on_gpu(cfg, sl, seed):
    """训练 / 取下在 GPU 上、重建从 CPU 上的整数码出发:全部参数逐位相同。"""
    m = _model("binres", cfg, sl, levels=8, seed=seed).cuda()
    with torch.no_grad():
        for lif in m.lif_modules():
            lif._thr.log_thr.add_(torch.randn((), device="cuda") * 0.3)
    packed = wq.export_codes(wq.ptq(m))
    fresh = wq.load_codes(_model("binres", cfg, sl, levels=8, seed=99).cuda(), packed)
    a, b = m.state_dict(), fresh.state_dict()
    diff = [k for k in a if not torch.equal(a[k], b[k])]
    assert [k for k in diff if k not in ("emb.weight", "q_emb.log_thr")] == []
    tok = all_sequences(sl)[:, :-1].cuda()
    assert torch.equal(m.q_emb(m.emb.weight), fresh.q_emb(fresh.emb.weight)) and torch.equal(m(tok), fresh(tok))


def test_arithmetic_is_exact_on_the_integer_lattice(cfg, sl):
    """缩放系数只有 8 bit 尾数:float32 的 W·x 与整数域 s·(n·c)/T 逐位相同,平局不受舍入影响。"""
    m = _model("binres", cfg, sl, levels=8)
    codes = wq.ptq(m)
    c = torch.randint(0, 9, (50, cfg.d))
    for name in ("blocks.0.attn.Wq", "blocks.1.ffn.W3", "head"):
        n, s = codes[f"{name}.weight"]["codes"].long(), codes[f"{name}.weight"]["scale"]
        exact = (c @ n.T).double() * s / 8
        assert torch.equal(m.get_submodule(name)(c.float() / 8).double(), exact)
    thr = codes["blocks.0.sn_q.thr"]
    lif, theta = m.blocks[0].attn.sn_q, thr["mantissa"] * 2.0 ** thr["exponent"] * thr["unit"]
    spk, _ = lif(torch.tensor([theta, theta * (1 - 1e-3)]) / 8, torch.zeros(2))
    assert torch.equal(spk, torch.tensor([1 / 8, 0.0]))                       # 恰好等于 θ/T:发放;略低:不发放


def test_every_trainable_parameter_is_covered(cfg, sl):
    for kind in KINDS:
        m = _model(kind, cfg, sl)
        packed = wq.export_codes(wq.ptq(m))
        n = wq.storage_bits(packed)
        total = sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert n["n_weights"] + n["n_thresholds"] + (0 if kind == "spiking" else 1) == total     # 差的 1 个是 q_emb 的阈值
        packed.pop("head.weight")
        with pytest.raises(ValueError, match="head.weight"):
            wq.load_codes(_model(kind, cfg, sl), packed)


def test_pack_roundtrip():
    for signed, lo, hi in ((True, -8, 8), (False, 0, 16)):
        c = torch.randint(lo, hi, (7, 5), dtype=torch.int8)
        p = wq.pack4(c)
        assert p.numel() == 18 and torch.equal(wq.unpack4(p, c.shape, signed), c)
    with pytest.raises(ValueError, match="4 bit"):
        wq.export_codes({"x": dict(codes=torch.tensor([9], dtype=torch.int8), scale=1.0)})


def test_scale_folds_into_threshold():
    """电路上的等价:用整数码当权重、阈值取 θ/s,LIF 的脉冲逐个相同(s 不需要单独的电路)。"""
    torch.manual_seed(0)
    n = torch.randint(-7, 8, (32, 16)).double()
    s, theta, T = 0.0371, 0.0371 * 11 * 2.0, 8
    a, b = TernaryLIF(theta, 0.9, levels=T).double(), TernaryLIF(theta / s, 0.9, levels=T).double()
    Ua = Ub = torch.zeros(4, 32, dtype=torch.double)
    fired = 0
    for _ in range(30):
        x = torch.randint(0, T + 1, (4, 16)).double() / T
        sa, Ua = a(F.linear(x, n * s), Ua)
        sb, Ub = b(F.linear(x, n), Ub)
        assert torch.equal(sa, sb)
        fired += sa.abs().sum().item()
    assert fired > 0


def test_threshold_quant_uses_weight_step(cfg, sl):
    m = _model("binres", cfg, sl)
    codes = wq.ptq(m)
    lin, lif = m.blocks[0].attn.Wq, m.blocks[0].attn.sn_q
    c, s = codes["blocks.0.sn_q.thr"], codes["blocks.0.attn.Wq.weight"]["scale"]
    assert c["unit"] == pytest.approx(s) and 8 <= c["mantissa"] <= 15
    assert lif.thr.item() == pytest.approx(c["mantissa"] * 2.0 ** c["exponent"] * s * (1 - wq.TIE_EPS), rel=1e-6)
    assert lin.weight.abs().max().item() <= 7 * s * (1 + 1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_training_updates_latents_steps_and_stays_quantised(cfg, sl, kind):
    m = wq.attach(_model(kind, cfg, sl))
    names = dict(m.named_parameters())
    before = {n: p.detach().clone() for n, p in names.items()}
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    inputs, targets, mask = split_inputs_targets(all_sequences(sl)[:16])
    losses = []
    for _ in range(15):
        loss = F.cross_entropy(m(inputs)[mask], targets[mask])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] and all(math.isfinite(x) for x in losses)
    moved = {n for n, p in names.items() if not torch.equal(p, before[n])}
    assert any("log_s" in n for n in moved) and any(n.endswith("head.parametrizations.weight.original") for n in moved)
    assert "emb.weight" in moved or "emb.parametrizations.weight.original" in moved
    assert m.head.weight.unique().numel() <= 15


# ----------------------------------------------------------------------------- 带误差的微调

@pytest.mark.parametrize("kind", KINDS)
def test_training_noise_only_acts_in_training_mode_and_is_never_baked(cfg, sl, kind):
    tok = all_sequences(sl)[:6, :-1]
    plain, noisy = wq.attach(_model(kind, cfg, sl)), wq.attach(_model(kind, cfg, sl), noise=wq.TrainNoise(sigma=0.05))
    plain.eval(), noisy.eval()
    assert torch.equal(plain(tok), noisy(tok))                               # 评估时不注入
    noisy.train()
    a, b = noisy(tok), noisy(tok)
    assert not torch.equal(a, b) and not torch.equal(a, plain(tok))          # 每次前向换一块芯片
    codes = wq.bake(noisy)                                                   # 在训练模式下取下,也不能把噪声写进权重
    ref = wq.bake(plain)
    assert all(torch.equal(codes[k]["codes"], ref[k]["codes"]) for k in codes if "codes" in codes[k])
    noisy.train()
    assert torch.equal(noisy(tok), plain(tok)) and torch.equal(noisy(tok), noisy(tok))


def test_training_noise_matches_the_circuit_model(cfg, sl):
    """注入的编程误差与电路评估同分布,一次前向内固定;梯度直通到潜变量。"""
    m = wq.attach(_model("binres", cfg, sl), noise=wq.TrainNoise(sigma=0.02, read=0.0)).train()
    q = m.head.parametrizations.weight[0]
    with wq.parametrize.cached():
        assert m.head.weight is m.head.weight
    s = q.step.detach()
    draws = torch.stack([m.head.weight.detach() / s for _ in range(400)])
    n = torch.round(draws.mean(0))
    from snn_spec.circuit import CrossbarModel
    ref = torch.stack([CrossbarModel(n * s, sigma_g=0.02, seed=i, step=s, n_full=7, prog="abs").W_eff / s for i in range(400)])
    assert (draws - n).std().item() == pytest.approx((ref - n).std().item(), rel=0.03)
    m.head.weight.sum().backward()
    g = m.head.parametrizations.weight.original.grad
    assert set(g.unique().tolist()) <= {0.0, 1.0} and g.sum() > 0


@pytest.mark.parametrize("kind", KINDS)
def test_training_with_noise_learns(cfg, sl, kind):
    torch.manual_seed(0)
    m = wq.attach(_model(kind, cfg, sl), noise=wq.TrainNoise()).train()
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    inputs, targets, mask = split_inputs_targets(all_sequences(sl)[:16])
    losses = []
    for _ in range(25):
        loss = F.cross_entropy(m(inputs)[mask], targets[mask])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert sum(losses[-5:]) < sum(losses[:5]) and all(math.isfinite(x) for x in losses)
    moved = [n for n, p in m.named_parameters() if not torch.equal(p, before[n])]
    assert any(n.startswith("emb") for n in moved)
