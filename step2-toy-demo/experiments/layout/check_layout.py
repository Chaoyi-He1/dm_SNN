"""版图的检查:Magic 设计规则(full)、GDS、KLayout 规则文件、Netgen 比对。由 run_all.py 调用。"""
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cell_layout as C
import klayout_drc
from eda import NETGEN_SETUP, call, klayout_py, magic

HERE = Path(__file__).resolve().parent


def names(kind, wire):
    v = f"{kind}_{wire}"
    return dict(one=f"one_{v}", arr4=f"arr_{v}_4x4", arr16=f"arr_{v}_16x16", tile=f"tile_{v}", probe=f"arr_{v}_4x4_probe")


def magic_drc(mag, cells, name="drc"):
    """{单元: (错误数, [触发的规则])},规则集 drc(full)。"""
    tcl = "\n".join(f"""load {c}
select top cell
expand
drc style drc(full)
drc euclidean on
drc check
drc catchup
puts "RES {c} [drc list count total] [drc list style]"
foreach {{why boxes}} [drc listall why] {{ puts "WHY {c} $why" }}""" for c in cells)
    text = magic(tcl, mag, name)
    out = {}
    for c, n, style in re.findall(r"^RES (\S+) (\d+) (\S+)$", text, re.M):
        if style != "drc(full)":
            raise RuntimeError(style)
        out[c] = dict(errors=int(n), rules=sorted(set(re.findall(rf"^WHY {re.escape(c)} (.+)$", text, re.M))))
    if set(out) != set(cells):
        raise RuntimeError(f"Magic 规则检查缺结果:{set(cells) - set(out)}")
    return out


def write_gds(mag, cells, gds):
    """Magic 写 GDS,再用 KLayout 把忆阻器占位画到 250/0(PDK 没用到的层号;Magic 的 comment 层不写进 GDS),同时核对占位的位置。"""
    raw = Path(mag).resolve() / "gds_raw"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir()
    Path(gds).mkdir(parents=True, exist_ok=True)
    magic("\n".join(f"load {c}\nselect top cell\nexpand\ngds write gds_raw/{c}" for c in cells), mag, "gds")
    spec = ",".join(f"{c}:{k}:{w}" for c, (k, w) in cells.items())
    klayout_py(HERE / "mark_gds.py", mag, "mark", src=raw, dst=Path(gds).resolve(), cells=spec, out=Path(mag).resolve() / "mark.json")
    return json.loads((Path(mag) / "mark.json").read_text())


def klayout_rules(gds, cells, work, exe, jobs=4):
    """{单元: {main/antenna/density: 违规}}。exe 为 None(没有带 Ruby 的 KLayout)时返回 None。"""
    if not exe:
        return None
    decks = klayout_drc.assemble(work)
    todo = [(c, t) for c in cells for t in decks]
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(lambda a: klayout_drc.run((Path(gds) / f"{a[0]}.gds").resolve(), a[0], decks[a[1]], a[1], Path(work).resolve(), exe), todo))
    out = {c: {} for c in cells}
    for (c, t), r in zip(todo, res):
        out[c][t] = r
    return out


def extract_lvs(mag, cells, out):
    """展平、按 LVS 的方式提取(不带寄生),写 <out>/<单元>.spice。"""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    magic("\n".join(f"""load {c}
flatten {c}_x
load {c}_x
extract style ngspice()
extract path {out}
extract no all
extract all
ext2spice lvs
ext2spice -p {out} -o {out}/{c}.spice {c}_x""" for c in cells), mag, "lvs")


def netgen(out, name, ref_text, tag):
    """比对 <out>/<name>.spice 和 ref_text。返回 (是否完全一致, 末尾几行说明)。"""
    out = Path(out).resolve()
    ref, rep = out / f"{name}_{tag}_ref.spice", out / f"{name}_{tag}.out"
    ref.write_text(ref_text, encoding="utf-8")
    rep.unlink(missing_ok=True)
    text = call(["netgen-lvs", "-batch", "lvs", f"{out}/{name}.spice {name}_x", f"{ref} {name}_x", NETGEN_SETUP, rep], out)
    body = text + rep.read_text(encoding="utf-8", errors="replace")
    final = re.findall(r"Final result:\s*(.+)", body)
    bad = [w for w in ("Property errors", "do not match", "failed pin matching", "Mismatch", "not equivalent") if re.search(w, body, re.I)]
    dev = re.search(r"Number of devices: (\d+)\s*\|Number of devices: (\d+)", body)
    return dict(match=bool(final) and "match uniquely" in final[-1] and not bad, final=final[-1].strip() if final else None, flags=bad,
                devices=[int(x) for x in dev.groups()] if dev else None)


def lvs(kind, wire, mag_out):
    """单元、4×4、16×16、4×4(占位换成 via4)、整个小块,加两个必须报错的反例。"""
    n, res = names(kind, wire), {}
    x = lambda c: f"{c}_x"
    res["one"] = netgen(mag_out, n["one"], C.reference(kind, 1, 1, x(n["one"]), tap=False, gate_ends=False), "lvs")
    res["arr4"] = netgen(mag_out, n["arr4"], C.reference(kind, 4, 4, x(n["arr4"])), "lvs")
    res["arr16"] = netgen(mag_out, n["arr16"], C.reference(kind, 16, 16, x(n["arr16"])), "lvs")
    res["arr4_via4_in_place_of_memristor"] = netgen(mag_out, n["probe"], C.reference(kind, 4, 4, x(n["probe"]), probe=True), "lvs")
    t = f"tileL_{kind}_{wire}"
    res["tile"] = netgen(mag_out, t, C.reference(kind, C.TILE, C.TILE, x(t)), "lvs")
    good = C.reference(kind, 4, 4, x(n["arr4"]))
    res["must_fail_width_1.9um"] = netgen(mag_out, n["arr4"], C.reference(kind, 4, 4, x(n["arr4"]), w_total=1.9), "badw")
    swapped = good.replace("X1_2_0 be_1_2 g_1 bl_2 ", "X1_2_0 be_1_2 g_1 bl_3 ").replace("X1_3_0 be_1_3 g_1 bl_3 ", "X1_3_0 be_1_3 g_1 bl_2 ")
    if swapped == good:
        raise RuntimeError("反例没改成")
    res["must_fail_two_cells_on_swapped_bit_lines"] = netgen(mag_out, n["arr4"], swapped, "badnet")
    return res
