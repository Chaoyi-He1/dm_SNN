"""每个单元的行线、位线、栅线的电阻和电容:Magic 提取(extresist,不化简)和手算。

提取:N 和 2N 个单元的长条各提取一遍,用提取出来的电阻网络解两端之间的电阻,差 ÷ N = 每个单元的电阻(两头的接触、过孔都抵消)。
电容:中间那条线对衬底和对所有别的线的电容之和(别的线都当作不动),同样取 N 和 2N 的差。不含管子自己的栅电容和结电容,也不含忆阻器。
手算:方块电阻 × 长 / 宽,方块电阻从 Magic 的工艺文件里现读(带行号)。注意手算和提取用的是同一张方块电阻表,两者一致只说明图形和接法对。
"""
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import cell_layout as C
from eda import MAGIC_TECH, PDK, magic

STYLES = {"nominal": "ngspice()", "rh_ch": "ngspice(hrhc)", "rl_ch": "ngspice(lrhc)", "rh_cl": "ngspice(hrlc)", "rl_cl": "ngspice(lrlc)"}
N = 32


def tech_values():
    """工艺文件里用到的方块电阻(mΩ/□)和一个孔的电阻(mΩ),{角: {名: (值, 行号)}}。"""
    want = {"resist (allm1)/metal1": "m1", "resist (allm2)/metal2": "m2", "resist (allm4)/metal4": "m4", "resist (allm5)/metal5": "m5", "resist (allpolynonres)/active": "poly",
            "contact ndc,nsc,ndic,nndic": "ndc", "contact m2c": "via1", "contact m3c": "via2", "contact via3": "via3", "contact pc": "pc"}
    corner = {"()": ["nominal"], "(hrhc),(hrlc)": ["rh_ch", "rh_cl"], "(lrhc),(lrlc)": ["rl_ch", "rl_cl"]}
    out, now, on = {k: {} for k in STYLES}, [], False
    for i, line in enumerate(MAGIC_TECH.read_text().splitlines(), 1):
        t = " ".join(line.split())
        on = on or t == "extract"
        if on and t.startswith("variants "):
            now = corner.get(t.split(" ", 1)[1], [])
        for k, v in want.items():
            if on and t.startswith(k + " "):
                for c in now:
                    out[c].setdefault(v, (float(t[len(k):].split()[0]), i))
    if any(len(v) != len(want) for v in out.values()):
        raise RuntimeError(f"工艺文件的格式和预想的不一样:{out}")
    return out


def em_limits():
    """工艺文件(tlef,标准单元库 mcu7t5v0,nom)里写的直流电流上限,{层: (值, 行号)}。金属按 LEF 的单位是 mA/µm 线宽。"""
    p = PDK / "libs.ref/gf180mcu_fd_sc_mcu7t5v0/techlef/gf180mcu_fd_sc_mcu7t5v0__nom.tlef"
    out, layer = {}, None
    for i, line in enumerate(p.read_text().splitlines(), 1):
        w = line.split()
        if w[:1] == ["LAYER"]:
            layer = w[1]
        if w[:2] == ["DCCURRENTDENSITY", "AVERAGE"]:
            out[layer] = (float(w[2]), i)
        if w[:2] == ["RESISTANCE", "RPERSQ"]:
            out[layer + "_rpersq"] = (float(w[2]), i)
    return dict(file=str(p.relative_to(PDK)), values=out)


def pitch_with_taps(kind):
    """位线方向每个单元平均多长(nm):单元行距 + 摊上的衬底接触行。"""
    k = C.KIND[kind]
    return k.py + k.tap / C.TAP_EVERY[kind]


def by_hand(kind, wire, tech):
    """手算(Ω):行线、位线(带 / 不带衬底接触行)、栅线(几指并联),和单元里串在忆阻器两头的接触、过孔。"""
    k, g = C.KIND[kind], C.geometry(kind, wire)
    sq = {n: v[0] / 1000 for n, v in tech.items()}
    n_ct = 2 if kind == "2f" else 4
    return dict(row=k.px / g["row"] * sq["m5"], bit=pitch_with_taps(kind) / g["bit"] * sq["m2"], bit_no_tap=k.py / g["bit"] * sq["m2"],
                gate=k.px / 280 * sq["poly"] / k.n_finger,
                drain_stack=sq["ndc"] / n_ct + sq["via1"] + sq["via2"] + sq["via3"], source_via=sq["ndc"] / n_ct + sq["via1"],
                squares=dict(row=k.px / g["row"], bit=pitch_with_taps(kind) / g["bit"], gate_per_finger=k.px / 280))


def extract(mag, tops, style, work):
    """一个工艺角:把 tops 都展平、带线电阻提取。.ext 和 .res.ext 写在 work 里。"""
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(mag, work, ignore=shutil.ignore_patterns("*.log", "*.tcl", "gds_raw", "*.ext"))
    opts = "\n".join(f"extresist {o}" for o in ("simplify off", "threshold 0", "minres 0", "mindelay 0"))
    magic(f"extract style {style}\n{opts}\nextract do resistance\nextract warn all\n"
          'puts "STYLE [extract list style]"\n' +
          "\n".join(f"load {c}\nflatten {c}_x\nload {c}_x\nextract all" for c in tops), work, "rc")
    if f"STYLE {style}" not in (work / "rc.log").read_text():
        raise RuntimeError(f"提取样式没有切换到 {style}")


def network(path, net):
    """<cell>.res.ext 里一条网的 ({节点: (x, y)}, [(a, b, Ω)]);x、y 单位 nm。"""
    nodes, res = {}, []
    own = lambda n: n == net or n.startswith(net + ".")
    for line in Path(path).read_text().splitlines():
        w = line.replace('"', "").split()
        if w[:1] == ["rnode"] and own(w[1]):
            nodes[w[1]] = (int(w[4]) * 5, int(w[5]) * 5)
        elif w[:1] == ["resist"] and own(w[1]):
            res.append((w[1], w[2], float(w[3])))
    if not res:
        raise RuntimeError(f"{path} 里没有 {net} 的电阻网络")
    return nodes, res


def two_point(nodes, res, a, b):
    """电阻网络里 a、b 两点之间的电阻(Ω)。"""
    idx = {n: i for i, n in enumerate(nodes)}
    G = np.zeros((len(idx), len(idx)))
    for p, q, r in res:
        i, j, g = idx[p], idx[q], 1.0 / max(r, 1e-9)
        G[i, i] += g; G[j, j] += g; G[i, j] -= g; G[j, i] -= g
    keep = [i for n, i in idx.items() if n != b]
    rhs = np.zeros(len(idx)); rhs[idx[a]] = 1.0
    x = np.linalg.solve(G[np.ix_(keep, keep)], rhs[keep])
    return float(x[keep.index(idx[a])])


def caps(path, net):
    """<cell>.ext 里一条网对衬底和对其余各网的电容(aF),{对方: C}。"""
    out, scale = {}, None
    for line in Path(path).read_text().splitlines():
        w = line.replace('"', "").split()
        if w[:1] == ["scale"]:
            scale = float(w[2])
        elif w[:1] == ["node"] and w[1] == net:
            out["substrate"] = out.get("substrate", 0.0) + float(w[3])
        elif w[:1] == ["cap"] and net in w[1:3]:
            other = w[2] if w[1] == net else w[1]
            out[other] = out.get(other, 0.0) + float(w[3])
    if scale != 1.0 or "substrate" not in out:
        raise RuntimeError(f"{path}:{net} 没有电容,或单位不是 aF")
    return out


def group(c):
    """按对方是哪类线归类。"""
    g = {}
    for k, v in c.items():
        t = "substrate" if k in ("substrate", "VSUBS", "VSS") else {"rl": "row", "bl": "bit", "be": "bottom_electrode"}.get(k.split("_")[0], "gate" if k.startswith("g_") else "other")
        g[t] = g.get(t, 0.0) + v
    return g


def measure(work, names, kind, wire):
    """一种画法、一个角:每个单元的 r(Ω)和 C(fF)。"""
    t = lambda what, n: Path(work) / f"{names[kind, wire, what, n]}_x"
    ends = {}
    for n in (N, 2 * N):
        nodes, res = network(f"{t('rowR', n)}.res.ext", "rl_1")
        term = sorted((v, k) for k, v in nodes.items() if ".t" in k)          # 管子的漏端;按 x 排
        row = two_point(nodes, res, term[0][1], term[-1][1])
        nodes, res = network(f"{t('bit', n)}.res.ext", "bl_1")
        term = sorted((v[1], v[0], k) for k, v in nodes.items() if ".t" in k)
        bit = two_point(nodes, res, term[0][2], term[-1][2])
        nodes, res = network(f"{t('row', n)}.res.ext", "g_1")
        far = {}
        for k, v in nodes.items():                                             # 每根栅离引出最远的那个栅端
            if ".t" in k and v[0] >= far.get(v[1], (-1, ""))[0]:
                far[v[1]] = (v[0], k)
        gate = [two_point(nodes, res, "g_1", k) for _, k in sorted(far.values())]
        ends[n] = dict(row=row, bit=bit, gate=gate, row_c=caps(f"{t('row', n)}.ext", "rl_1"), bit_c=caps(f"{t('bit', n)}.ext", "bl_1"), gate_c=caps(f"{t('row', n)}.ext", "g_1"))
    a, b = ends[N], ends[2 * N]
    if len(a["gate"]) != C.KIND[kind].n_finger:
        raise RuntimeError(f"栅的根数不对:{a['gate']}")
    fingers = [(q - p) / N for p, q in zip(sorted(a["gate"]), sorted(b["gate"]))]
    r = dict(row=(b["row"] - a["row"]) / N, bit=(b["bit"] - a["bit"]) / N, gate=1.0 / sum(1.0 / x for x in fingers))
    c, split = {}, {}
    for w in ("row", "bit", "gate"):
        ga, gb = group(a[w + "_c"]), group(b[w + "_c"])
        split[w] = {k: (gb[k] - ga.get(k, 0.0)) / N / 1000 for k in gb}
        c[w] = sum(split[w].values())
    return dict(r_ohm=r, c_fF=c, c_split_fF=split, line_r_ohm={str(n): dict(row=e["row"], bit=e["bit"], gate_fingers=e["gate"]) for n, e in ends.items()})


def run(work):
    """返回 {画法: {角: …, hand: …}}。"""
    work = Path(work)
    names = C.write_lines(work / "lines", (N, 2 * N))
    tech = tech_values()
    with ThreadPoolExecutor(len(STYLES)) as ex:
        list(ex.map(lambda kv: extract(work / "lines", list(names.values()), kv[1], work / f"rc_{kv[0]}"), STYLES.items()))
    out = {}
    for kind, wire in C.VARIANTS:
        rec = {c: measure(work / f"rc_{c}", names, kind, wire) for c in STYLES}
        for c in STYLES:
            rec[c]["hand_r_ohm"] = h = by_hand(kind, wire, tech[c])
            rec[c]["hand_over_extracted"] = {w: h[w] / rec[c]["r_ohm"][w] for w in ("row", "bit", "gate")}
        out[f"{kind}_{wire}"] = rec
    return dict(cells=out, tech={c: {k: dict(milliohm=v[0], line=v[1]) for k, v in t.items()} for c, t in tech.items()}, n=[N, 2 * N])
