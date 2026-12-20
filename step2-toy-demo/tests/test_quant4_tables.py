"""4 bit 结果表的判据与读取,以及整数码 → 能量的映射。"""
import json
import sys
sys.dont_write_bytecode = True

import toy_demo  # noqa: E402,F401
import numpy as np
import pytest
import torch

from experiments import energy_model as em
from experiments import quant4_energy as qe
from experiments import quant4_tables as qt
from experiments.energy_events import count_events, model_matrices
from toy_demo import weight_quant as wq
from toy_demo.binary_residual import BinaryResidualLM
from toy_demo.data import all_sequences


def _run(path, acc, start=0.83, n_exact=5, hist=10, ptq=None):
    path.mkdir(parents=True)
    d = dict(args=dict(init="init/model.pt", residual="binary", levels=8, seed=1, lr=3e-3, steps=4000),
             start=dict(token_acc=start), final=dict(token_acc=acc, ppl=1.8, n_exact=n_exact),
             history=[dict(n_exact=5 if i < hist else 4) for i in range(10)])
    if ptq:
        d["ptq"] = dict(token_acc=ptq)
    (path / "result.json").write_text(json.dumps(d), encoding="utf-8")


def _beam(path, recs):
    models = {k: dict(path=p, runs=[dict(K=1, alpha=0.0, unique_exact=g)]) for k, (p, g) in recs.items()}
    path.write_text(json.dumps(dict(models=models)), encoding="utf-8")


@pytest.mark.parametrize("int4,recall,last10,expect", [
    (0.8390, 0.985, 10, True), (0.8340, 0.985, 10, False),      # 准确率低 0.9 个百分点:即使高于起点也不通过
    (0.8390, 0.970, 10, False), (0.8390, 0.985, 4, False)])
def test_verdict_is_against_the_float_control(tmp_path, int4, recall, last10, expect):
    _run(tmp_path / "X_int4", int4, hist=last10, ptq=0.75)
    _run(tmp_path / "X_float", 0.8430)
    _beam(tmp_path / "b.json", dict(a=(str(tmp_path / "X_int4/model.pt"), recall), b=(str(tmp_path / "X_float/model.pt"), 0.995)))
    row = qt.read_row(tmp_path / "X", qt.beam_index([tmp_path / "b.json"]))
    assert row["meets"] is expect and row["vs_float_pt"] == round(100 * (int4 - 0.8430), 2)
    assert "X" == row["name"] and qt.render([row]).count("\n") == 2


def test_no_float_control_means_no_verdict(tmp_path):
    _run(tmp_path / "X_int4", 0.84, ptq=0.75)
    assert qt.read_row(tmp_path / "X", {})["meets"] is None


def test_code_matrices_give_exact_conductances(cfg, sl):
    torch.manual_seed(0)
    m = BinaryResidualLM(cfg, sl.vocab_size, leak=0.9, merge="src", levels=8)
    packed = wq.export_codes(wq.ptq(m))
    codes = qe.code_matrices(packed, cfg.n_blocks)
    ref = model_matrices(m)
    assert set(codes) == set(ref) and all(codes[k].shape == ref[k].shape for k in ref)
    s = packed["head.weight"]["scale"]
    assert np.allclose(codes["head"] * s, ref["head"])
    W = codes["blocks.0.o"]
    g = em.row_conductance(W, 8, 100e-6, 1e-6)
    assert np.allclose(g, (2e-6 + np.abs(W) / 7 * 99e-6).sum(0))
    ev = count_events(m, all_sequences(sl)[:8], torch.device("cpu"))
    full, low = (qe.int4_energy(ev, codes, cfg, sl.vocab_size, k) for k in ("full", "low"))
    assert low["by_component"]["crossbar_blocks"] <= full["by_component"]["crossbar_blocks"]
    codes["head"] = np.clip(codes["head"], -5, 5)
    with pytest.raises(ValueError, match="head"):
        qe.int4_energy(ev, codes, cfg, sl.vocab_size, "full")
