"""压力测试的表:没跑过的"只开"轴写 "—",没跑完的写 "…",上限取三个种子都过的最后一档。"""
from experiments.stress4_tables import axis_values, limit, limit_cell, ran


def _seed(passes, axes=("w64co",)):
    """passes: {轴: [每一档过不过]},按网格从头排。"""
    rows = {}
    for a, ps in passes.items():
        for v, ok in zip(axis_values(a), ps):
            rows[f"{a}={v}"] = {"chips": [{"token_acc": float(ok), "recall": v}], "summary": {"ref_meets": ok, "meets": ok}}
    return {"axes": list(axes), "rows": rows}


def test_alone_axis_not_run_is_dash_not_pending():
    seeds = {s: _seed({"w64co": [True, True, False]}) for s in range(3)}
    assert ran(seeds, "w64co") and not ran(seeds, "w64co_alone")
    assert limit_cell(seeds, "w64co_alone") == "—"
    assert limit_cell({0: _seed({})}, "w64co_alone") == "…"              # 一行都还没有:还没开始,不是没跑


def test_limit_needs_all_seeds_and_marks_unfinished():
    v = axis_values("w64co")
    seeds = {0: _seed({"w64co": [True, True, True, False]}), 1: _seed({"w64co": [True, True, False]}), 2: _seed({"w64co": [True, True, True, False]})}
    assert limit(seeds, "w64co")[:2] == (v[1], True)
    seeds[1] = _seed({"w64co": [True]})
    assert limit(seeds, "w64co")[:2] == (v[0], False)
    assert limit_cell(seeds, "w64co").endswith("…")


def _line(D, name, passes):
    D[name] = {s: _seed(passes, axes=tuple(passes)) for s in range(3)}


def test_pairs_verdicts_follow_the_rules():
    """2026-12-23 13:35 PT 补充:两批都高才算有用;两边都在网格一头时比不出;没复核的加 °;没跑 1 对的 hermfa 按 hermf 算。"""
    from experiments.stress4_pairs_aging_tables import cell, interval, shared, verdict
    n, P, Q = len(axis_values("pcmfa")), {}, {}
    up = lambda k, a="pcmfa": {a: [i < k for i in range(len(axis_values(a)))]}
    for D, one, two in ((P, 3, 5), (Q, 3, 4)):
        _line(D, "m", up(one)); _line(D, "m.pairs2", up(two))
    assert verdict(P, Q, "m", "pcmfa") == "**有用**"
    _line(Q, "m.pairs2", up(3))
    assert verdict(P, Q, "m", "pcmfa") == "高 / 不变"
    assert verdict(P, {}, "m", "pcmfa") == "**有用**°"
    for k, want in ((0, "都从第一档就不过"), (n, "都到网格最高"), (4, "没有用")):
        for D in (P, Q):
            _line(D, "m", up(k)); _line(D, "m.pairs2", up(k))
        assert verdict(P, Q, "m", "pcmfa") == want
    # 1 对只跑了 hermf,刚编程完就不过
    for D in (P, Q):
        _line(D, "h", up(0, "hermf")); _line(D, "h.pairs2", up(6, "hermfa"))
    assert verdict(P, Q, "h", "hermfa") == "**有用**" and cell(P, Q, "h", "hermfa").startswith("刚编程完就不过")
    # hermfa 过到 6 小时,只看 hermf 有的时刻是 1 小时
    v = axis_values("hermfa")
    for D in (P, Q):
        _line(D, "k", up(v.index(21600.0) + 1, "hermfa"))
    assert shared(P, Q, "k").startswith("1 小时") and cell(P, Q, "k", "hermfa").startswith("6 小时")
    # 增益用到 2t
    g = axis_values("pcmi20")
    for t, L, want in ((43200.0, 86400.0, "每过一倍重测一次就够"), (3600.0, 86400.0, "不够"), (86400.0, 604800.0, "不够"), (172800.0, 604800.0, "网格上判不出")):
        for D in (P, Q):
            _line(D, "i", {**up(axis_values("pcmfa").index(L) + 1), **up(g.index(t) + 1, "pcmi20")})
        assert interval(P, Q, "i", "pcmi20", "pcmfa") == want
    # 两批芯片不一样:先取低的上限再判,不是各判一次再取差的
    for D, L in ((P, 7776000.0), (Q, 2592000.0)):
        _line(D, "j", {**up(axis_values("pcmfa").index(L) + 1), **up(g.index(2592000.0) + 1, "pcmi20")})
    assert interval(P, Q, "j", "pcmi20", "pcmfa") == "每过一倍重测一次就够"


def test_merge_joins_axes_and_refuses_disagreement():
    """按轴拆开跑的几份合成一个;同名的点只许用时不同。"""
    import copy
    import pytest
    from experiments.stress4_merge import merge
    meta = dict(run="r", ref_run="q", variant=None, kind="ternary", levels=4, chips=10, chip_seed=100, ideal={"token_acc": 0.84}, ref_ideal={"token_acc": 0.84})
    a = dict(meta, axes=["wta"], wta_ref={"fs_mean": 1.0}, rows={"wta=0.001": {"chips": [1], "seconds": 3.0}})
    b = dict(meta, axes=["hold"], rows={"hold=0.01": {"chips": [2], "seconds": 5.0}, "wta=0.001": {"chips": [1], "seconds": 9.0}})
    m = merge([a, b])
    assert m["axes"] == ["hold", "wta"] and set(m["rows"]) == {"wta=0.001", "hold=0.01"} and m["wta_ref"] == {"fs_mean": 1.0}
    assert merge([b, a])["wta_ref"] == {"fs_mean": 1.0}                    # 只有后一份才有的参考也要带上
    for k, v in (("chip_seed", 200), ("ideal", {"token_acc": 0.83}), ("variant", "pairs2")):
        with pytest.raises(ValueError):
            merge([a, dict(b, **{k: v})])
    c = copy.deepcopy(b)
    c["rows"]["wta=0.001"]["chips"] = [7]
    with pytest.raises(ValueError):
        merge([a, c])


def test_inject4_versus_marks_any_batch_that_is_lower():
    """2026-12-27 补充的读法 3:两批都高才写高,任何一批低就写低,没复核的加 °。"""
    from experiments.stress4_inject4_tables import NEW, REC, versus
    up = lambda k: {"pcmfa": [i < k for i in range(len(axis_values("pcmfa")))]}
    n = len(axis_values("pcmfa"))
    for (p1, q1), (p0, q0), want in (((5, 5), (4, 3), "高"), ((5, 3), (4, 4), "**低**(高 / 低)"), ((3, 3), (4, 4), "**低**"), ((4, 4), (4, 4), "一样"), ((n, n), (n, n), "都到网格最高"), ((5, 4), (4, 4), "高、一样")):
        P, Q = {}, {}
        _line(P, NEW, up(p1)); _line(Q, NEW, up(q1)); _line(P, REC, up(p0)); _line(Q, REC, up(q0))
        assert versus([P, Q], "pcmfa") == want
    assert versus([P, {}], "pcmfa") == "高°"
    _line(P, f"{NEW}.pairs2", up(2)); _line(P, f"{REC}.pairs2", up(3))
    assert versus([P, {}], "pcmfa.pairs2") == "**低**°"


def test_inject4_calibrated_wires_use_the_lower_limit():
    """放大重算后低一档的要算低;重算的最低一档也不过时算它下面那一档。"""
    from experiments.stress4_inject4_tables import NEW, REC, versus, wire_ok
    v = axis_values("w128co")
    row = lambda ok: {"as_run": {"ref_meets": True}, "noise_scaled": {"ref_meets": ok}}
    amp = lambda name, oks: {f"TC4W_s{s}_{name} w128co={float(x)}": row(ok) for s in range(3) for x, ok in oks.items()}
    D = []
    for _ in range(2):
        X = {}
        for k in (NEW, REC):
            _line(X, k, {"w128co": [x <= 3.0 for x in v]})
        D.append(X)
    both = lambda new, rec: {t: {**amp("abs6r5x4", new), **amp("abs4r5x4", rec)} for t in ("report", "recheck")}
    same, worse, lost = {2.0: True, 3.0: True, 5.0: False}, {2.0: True, 3.0: False, 5.0: False}, {2.0: False, 3.0: False, 5.0: False}
    assert versus(D, "w128co", both(same, same)) == "一样"
    assert versus(D, "w128co", both(worse, same)) == versus(D, "w128co", both(lost, same)) == "**低**"
    assert wire_ok(both(worse, same), D, "w128co") == "满足" and wire_ok(both(lost, same), D, "w128co") == "要补算 1 Ω"


def test_inject4_month_wording_uses_all_chips():
    """2026-12-27 更正的读法 1:三批都到才写 1 个月;有一批不到但合起来过,写离线很近。"""
    from experiments.stress4_inject4_tables import MONTH, NEW, month_status
    v = axis_values("herm2fa")

    def batch(n, drop):
        rows = {}
        for x in v:
            d = drop if x == MONTH else 0.0 if x < MONTH else 9.0
            chips = [{"token_acc": 0.84 - d / 100, "recall": 1.0}] * n
            rows[f"herm2fa={x}"] = {"chips": chips, "summary": {"ref_meets": d <= 0.5, "meets": d <= 0.5}}
        return {NEW: {s: {"axes": ["herm2fa"], "rows": rows, "ref_ideal": {"token_acc": 0.84, "recall": 1.0}} for s in range(3)}}
    st = lambda *d: month_status([batch(n, x) for n, x in zip((10, 20, 20), d)], NEW, "herm2fa")[0]
    assert st(0.2, 0.3, 0.3) == "1 个月"
    assert st(0.48, 0.48, 0.48) == "1 个月,离线很近"
    assert st(0.3, 0.4, 0.55).startswith("离线很近:有一批不到")
    assert st(0.3, 0.6, 0.6) == "不到 1 个月"


def test_joint_axis_at_n1_read_noise_is_the_drift_axis():
    """放 30 天 + 读噪声 1% 就是 hermfa、herm2fa 在 30 天的设置;读噪声再大,只有读噪声一项跟着变。"""
    from dataclasses import asdict
    from experiments.stress4 import AXES
    for joint, base, t in (("hermr30", "hermfa", 2592000.0), ("herm2r30", "herm2fa", 2592000.0), ("hermr7", "hermfa", 604800.0), ("herm2r7", "herm2fa", 604800.0)):
        a, b, c = asdict(AXES[joint][1](0.01)), asdict(AXES[base][1](t)), asdict(AXES[joint][1](0.05))
        assert a == b and {k for k in a if a[k] != c[k]} == {"read_noise"} and abs(c["read_noise"] / a["read_noise"] - 5) < 1e-9

