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
