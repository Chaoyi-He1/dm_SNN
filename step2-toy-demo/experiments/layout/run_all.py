"""单元版图的全流程:画图 → 设计规则检查 → 版图对网表 → 量线电阻和电容 → 16 × 16 阵列的 ngspice → 汇总和判定。

    bash run_layout.sh      (设计 docs/superpowers/specs/2026-12-22-cell-layout-design.md;只用 CPU)

写 results/layout/:summary.json(全部数)、spice.json、gds/、lvs/(单元和 4 × 4 的网表和 Netgen 报告)、图。中间文件在 --work。
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
STEP2 = HERE.parents[1]

import cell_layout as C                                              # noqa: E402
import check_layout as K                                             # noqa: E402
import wire_rc as W                                                  # noqa: E402
from eda import PDK, call, klayout_py, need_tools                    # noqa: E402

G_ON, V_READ = 100e-6, 0.2                                           # 和 SPICE 测试台一样
MODEL_LIB = STEP2.parent / "step1-spiking-layer/pdk/gf180mcu/sm141064.ngspice"


def versions(ruby):
    first = lambda cmd: subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip().splitlines()
    pdk = re.search(r"^[ \t]*version[ \t]+(\S+)", W.MAGIC_TECH.read_text(), re.M).group(1)
    ng = next((x for x in first(["ngspice", "--version"]) if "ngspice" in x), "").strip("* ")
    return dict(magic=first(["magic", "--version"])[0], klayout=first(["klayout", "-b", "-v"])[0], klayout_for_drc=first([ruby, "-b", "-v"])[0] if ruby else None,
                netgen=next((x for x in first(["netgen-lvs", "-batch", "quit"]) if "Netgen" in x), None), ngspice=ng, magic_tech=pdk)


def temperature():
    """金属电阻的温度系数(1/°C,以 25 °C 为准),取自 PDK 的 SPICE 模型 rm2(M2)和 tm9k(顶层 M5)。"""
    text = MODEL_LIB.read_text(errors="ignore")
    out = {}
    for name, layer in (("rm2", "bit"), ("tm9k", "row")):
        body = text[text.index(f".subckt {name} "):]
        out[layer] = float(re.search(r"r_tc1=([-+0-9.eE]+)", body).group(1))
    return out


def openrcx():
    """PDK 里另一张表(OpenLane 的 OpenRCX 规则,nom)给的最小线宽单位长度电阻(Ω/µm)。和 Magic 的方块电阻不是同一个文件,拿来交叉核对。"""
    p = PDK / "libs.tech/openlane/rules.openrcx.gf180mcuC.nom"
    L, out = p.read_text().splitlines(), {}
    for layer, metal in (("bit", 2), ("row", 5)):
        i = L.index(f"Metal {metal} RESOVER 0")
        width, r = float(L[i + 1].split()[-1]), float(L[i + 2].split()[-1]) * 1000
        out[layer] = dict(width_um=width, ohm_per_um=r, line=i + 3)
    return out


def alternatives(tech):
    """双指单元换几种走线层时的线电阻,只是手算,没有画、没有查规则。单位 Ω / 单元。"""
    k, m1, m4 = C.KIND["2f"], tech["m1"][0] / 1000, tech["m4"][0] / 1000
    y = W.pitch_with_taps("2f") / 1000
    return {"row_on_M4_memristor_between_M3_M4": dict(min=k.px / 280 * m4, wide=k.px / (k.py - 280) * m4),      # M4 线宽 0.28、间距 0.28
            "bit_on_M1": dict(min=y / 0.23 * m1, wide=y / (k.px / 1000 - 0.26 - 2 * 0.23) * m1)}                 # M1 线宽 0.23、间距 0.23,旁边留一个 0.26 的 via1


def em(kind, wire, limits, currents):
    """电流和工艺文件写的直流上限。满载 = 64 个单元全是 100 µS、全部 0.2 V;real = 6 条主要的线真实读窗里的最大瞬时值和最大平均值(currents.py)。"""
    w, lim = C.WIDTHS[kind, wire], limits["values"]
    full = C.TILE * G_ON * V_READ * 1e3
    out = dict(full_load_mA=full)
    for line, metal in (("row", "Metal5"), ("bit", "Metal2")):
        cap = lim[metal][0] * w[line] / 1000
        real = {rows: {k: {m: dict(mA=v[rows][f"{line}_{m}"], over_limit=v[rows][f"{line}_{m}"] / cap) for m in ("peak", "mean")} for k, v in currents["lines"].items()}
                for rows in ("rows64", "rows32")}
        out[line] = dict(width_um=w[line] / 1000, limit_mA_per_um=lim[metal][0], limit_mA=cap, full_load_over_limit=full / cap,
                         cells_at_100uS_allowed=int(cap / (G_ON * V_READ * 1e3)), real=real,
                         width_needed_for_full_load_um=full / lim[metal][0])
    return out


def judge(rc, main="2f"):
    """设计文档"怎么看"的三条,照字面。面积小的那种单元(双指)的 (a) 最小线宽和 (b) 最宽线。"""
    r = {w: rc[f"{main}_{w}"]["nominal"]["r_ohm"] for w in ("min", "wide")}
    big = {w: max(v["row"], v["bit"]) for w, v in r.items()}
    ratio = {w: max(v["row"], v["bit"]) / min(v["row"], v["bit"]) for w, v in r.items()}
    off = max(abs(x["hand_over_extracted"][k] - 1) for v in rc.values() for x in v.values() for k in ("row", "bit", "gate"))
    if big["min"] <= 1 and big["wide"] <= 1:
        first = "GF180 上这种单元的线电阻不超过 1 Ω,表 6 的 1 Ω 一档够保守"
    elif big["wide"] <= 1:
        first = "要用加宽的线"
    else:
        first = "按表 6 找每条线在这个 r 下还能用的切法,改推荐"
    second = "行、位线差 2 倍以上:评估里两者取一样大就不准,要另加一条行、位线电阻不同的轴再测" if max(ratio.values()) > 2 else "行、位线差不到 2 倍"
    third = "手算和提取相差在 10% 以内" if off <= 0.10 else "手算和提取差 10% 以上:不报版图的 r,只写试过"
    return dict(layout_r_ohm=big, row_bit_ratio=ratio, largest_hand_vs_extracted_difference=off, rule1=first, rule2=second, rule3=third)


def spice_digest(rows):
    """每种画法、每个大小一行:误差的范围。"""
    out = {}
    for q in rows:
        if q["line"] != "满载" and q["layout"] != "r≈0":
            out.setdefault(f"{q['layout']} {q['S']}x{q['S']}", []).append(q)
    rng = lambda v: [min(v), max(v)]
    dig = {k: {m: rng([q[m] for q in v]) for m in ("spice", "model", "diff", "diff_over_spice", "wire_diff", "model_max", "max_over_model")} for k, v in out.items()}
    zero = {str(S): rng([q["spice"] for q in rows if q["S"] == S and q["layout"] == "r≈0" and q["line"] != "满载"]) for S in sorted({q["S"] for q in rows})}
    full = {f"{q['layout']} {q['S']}x{q['S']}": {m: q[m] for m in ("spice", "model", "model_max")} for q in rows if q["line"] == "满载"}
    return dict(sampled=dig, transistor_only_r0=zero, full_load_single_ended=full)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default="results/layout")
    ap.add_argument("--klayout-ruby", default="", help="带 Ruby 的 klayout,跑 PDK 的 KLayout 规则文件;不给就跳过这一项")
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    need_tools()
    work, out = Path(args.work).resolve(), Path(args.out).resolve()
    ruby = args.klayout_ruby or None
    say = lambda s: print(s, flush=True)
    for d in ("mag", "lvs", "kdrc", "rc"):
        shutil.rmtree(work / d, ignore_errors=True)
    for d in ("gds", "lvs"):
        shutil.rmtree(out / d, ignore_errors=True)
        (out / d).mkdir(parents=True)

    say("1 画图")
    lib = C.write_all(work / "mag")
    names = {v: K.names(*v) for v in C.VARIANTS}
    bad = {f"arr_{k}_{w}_bad_{l}_4x4": (k, w, l) for k, w in C.VARIANTS for l in ("row", "bit")}
    gds_cells = {n[t]: v for v, n in names.items() for t in ("one", "arr4", "arr16", "tile")}
    say("2 Magic 设计规则检查(full)")
    drc = K.magic_drc(work / "mag", [c for n in names.values() for c in n.values()] + list(bad))
    say("3 GDS、占位和衬底接触的几何核对、图")
    marks = K.write_gds(work / "mag", gds_cells, out / "gds")
    klayout_py(HERE / "pictures.py", work, "pictures", gds=out / "gds", dst=out)
    say("4 KLayout 规则文件" + ("" if ruby else ":没有带 Ruby 的 KLayout,跳过"))
    kdrc = K.klayout_rules(out / "gds", list(gds_cells), work / "kdrc", ruby)
    say("5 Netgen 比对")
    K.extract_lvs(work / "mag", [n[t] for n in names.values() for t in ("one", "arr4", "arr16", "probe")] + [f"tileL_{k}_{w}" for k, w in C.VARIANTS], work / "lvs")
    with ThreadPoolExecutor(4) as ex:
        lvs = dict(zip(C.VARIANTS, ex.map(lambda v: K.lvs(*v, work / "lvs"), C.VARIANTS)))
    for n in names.values():
        for t in ("one", "arr4"):
            for f in (work / "lvs").glob(f"{n[t]}*"):
                if f.suffix != ".ext" and "probe" not in f.name:
                    shutil.copy(f, out / "lvs" / f.name)
    say("6 线电阻和电容")
    rc = W.run(work / "rc")
    limits, tc, rcx = W.em_limits(), temperature(), openrcx()

    s = dict(design="docs/superpowers/specs/2026-12-22-cell-layout-design.md", versions=versions(ruby), judge=judge(rc["cells"]), cells={})
    (work / "rc.json").write_text(json.dumps(rc, ensure_ascii=False), encoding="utf-8")
    say("7 ngspice 阵列")
    (out / "spice.json").unlink(missing_ok=True)
    call([sys.executable, HERE / "array_spice.py", "--rc", work / "rc.json", "--out", out / "spice.json", "--jobs", args.jobs], STEP2, work / "spice.log", timeout=7200)
    sp = json.loads((out / "spice.json").read_text(encoding="utf-8"))
    say(f"  {len(sp['rows'])} 组")
    say("8 真实读窗里的电流(全部 crossbar、全部小块)")
    call([sys.executable, HERE / "currents.py", "--out", out / "currents.json"], STEP2, work / "currents.log")
    cur = json.loads((out / "currents.json").read_text(encoding="utf-8"))
    for v in C.VARIANTS:
        kind, wire = v
        k, n, key = C.KIND[kind], names[v], f"{kind}_{wire}"
        area, avg = C.average_area(kind)
        r = rc["cells"][key]
        tile = lib[n["tile"]]
        hot = {f"{t}C": {x: r["rh_ch"]["r_ohm"][x] * (1 + tc[x] * (t - 25)) for x in ("row", "bit")} for t in (85, 125)}
        rg, cg = r["nominal"]["r_ohm"]["gate"], (r["nominal"]["c_fF"]["gate"] + sp["device_caps"]["gate_fF"]) * 1e-15
        s["cells"][key] = dict(
            pitch_um=[k.px / 1000, k.py / 1000], area_um2=area, tap_every_rows=C.TAP_EVERY[kind], tap_row_height_um=k.tap / 1000, area_with_taps_um2=avg,
            tile_um=[tile.size[0] / 1000, tile.size[1] / 1000], tile_gate_end_um=0.49, widths_um={a: b / 1000 for a, b in C.WIDTHS[v].items()} | dict(gate=0.28),
            magic_drc={t: drc[c] for t, c in n.items()}, magic_drc_must_fail={l: drc[c] for c, (a, b, l) in bad.items() if (a, b) == v},
            klayout_drc=None if kdrc is None else {t: kdrc[n[t]] for t in ("one", "arr4", "arr16", "tile")},
            geometry_check={t: marks[n[t]] for t in ("one", "arr4", "arr16", "tile")}, lvs=lvs[v], rc=r, r_high_corner_hot=hot,
            gate_line_64_cells=dict(r_ohm=64 * rg, c_fF=64 * cg * 1e15, elmore_ns=0.5 * 64 * 64 * rg * cg * 1e9), em=em(kind, wire, limits, cur))
    s |= dict(alternatives_by_hand_ohm=alternatives(W.tech_values()["nominal"]), tech_lines=rc["tech"], tlef_limits=limits, temperature_coefficient=tc,
              openrcx_check={a: dict(b, magic_ohm_per_um=rc["tech"]["nominal"][m]["milliohm"] / 1000 / b["width_um"]) for (a, b), m in zip(rcx.items(), ("m2", "m5"))},
              device_caps=sp["device_caps"], spice=dict(spice_digest(sp["rows"]), self_check=sp["self_check"], r_on=sp["r_on"]))

    must0 = [(c, drc[c]["errors"]) for n in names.values() for c in n.values() if drc[c]["errors"]]
    must1 = [c for c in bad if not drc[c]["errors"]]
    wrong = [(v, t) for v, x in lvs.items() for t, y in x.items() if y["match"] == t.startswith("must_fail")]
    geo = [c for c, m in marks.items() if m["placeholder_outside_m4"] or m["placeholder_outside_m5"] or m["via4"] or m["m4_pads_without_placeholder"] or m["placeholders"] != m["m4_pads"]
           or (m["farthest_n_active_to_tap_um"] or 0) > 20]
    main_bad = [] if kdrc is None else [(c, t["main"]["violations"]) for c, t in kdrc.items() if t["main"]["violations"] and not c.startswith("one_")]
    s["klayout_deck_run"] = kdrc is not None
    s["all_checks"] = dict(magic_drc_errors=must0, counter_examples_not_caught=must1, lvs_wrong=[str(x) for x in wrong], geometry_wrong=geo, klayout_main_deck_on_arrays_and_tiles=main_bad)
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    say(json.dumps(s["judge"], ensure_ascii=False, indent=1))
    say(json.dumps(s["all_checks"], ensure_ascii=False))
    if any(s["all_checks"].values()):
        raise SystemExit("有检查没过,见 summary.json 的 all_checks")
    say("全部检查通过" + ("" if ruby else "(PDK 的 KLayout 规则文件没有跑)"))


if __name__ == "__main__":
    main()
