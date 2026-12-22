"""1T1R 单元、阵列和小块的版图发生器(GF180MCU,gf180mcuC,5 层金属)。写 Magic 的 .mag 文件和比对用的网表。

    .venv/bin/python experiments/layout/cell_layout.py --out <目录>      # 只生成;检查和量测见 run_layout.sh

单元(规格同 SPICE 测试台:nmos_3p3,W/L = 2/0.28 µm)。行沿 x,位线沿 y。尺寸单位 nm,5 nm 格点。
    2f  双指(2 × 1 µm)。扩散区沿 y 连成一条:源 – 栅 – 漏 – 栅 – 源,源接触和上、下两行共用。
    1f  单指(1 × 2 µm)。相邻两行上下镜像,共用源接触;漏和漏之间隔一段场区。
    min / wide  最小线宽 / 不加大单元时能画的最宽的直线。只有行线(M5)和位线(M2)的宽度变;栅线是多晶硅,宽度 = 栅长,不能变。
层:多晶硅 = 栅线(沿行);M1 = 源、漏的局部连线和衬底接触的地线;M2 = 位线;M2–M4 = 漏到忆阻器下电极的过孔垫;M5 = 行线。
忆阻器 = M4 垫(下电极)和 M5 行线(上电极)之间的一个 0.26 µm 见方的占位,画在 comment 层上;两层金属之间没有过孔,不相连。
    probe=True 时把占位换成一个 via4,只用来查上下对得准、接得对,不是要流片的版图。
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

GRID = 5                                  # .mag 的单位(magscale 1 10):5 nm
CUT = dict(ndiffc=230, psubdiffcont=230, polycontact=230, via1=260, via2=280, via3=280, via4=280)      # Magic 里画的孔(含要求的最小包边)
MEM = 260                                 # 忆阻器占位边长,和一个 via4 孔一样大
TYPES = ("ndiff", "nmos", "polysilicon", "psubdiff", "ndiffc", "psubdiffcont", "polycontact", "metal1", "via1", "metal2", "via2",
         "metal3", "via3", "metal4", "via4", "metal5", "comment")
# 由规则定下来的、单元里允许的最宽的线(见 README 的推导):同层间距 M2 0.28、M5 0.46 µm
WIDTHS = {("2f", "min"): dict(row=440, bit=280), ("2f", "wide"): dict(row=1140, bit=440),
          ("1f", "min"): dict(row=440, bit=280), ("1f", "wide"): dict(row=660, bit=1440)}
VARIANTS = [(k, w) for k in ("2f", "1f") for w in ("min", "wide")]
# 反例:最小线宽再窄 10 nm、最宽线宽再宽 10 nm(行线、位线各动一条),设计规则检查都必须报错
for _k, _w in VARIANTS:
    for _line in ("row", "bit"):
        WIDTHS[_k, f"{_w}_bad_{_line}"] = dict(WIDTHS[_k, _w], **{_line: WIDTHS[_k, _w][_line] + (10 if _w == "wide" else -10)})
TILE = 64
TAP_EVERY = {"2f": 16, "1f": 32}          # 每组这么多行,组的正中放一行衬底接触


@dataclass(frozen=True)
class Kind:
    px: int                               # 列距(沿行线)
    py: int                               # 行距(沿位线)
    tap: int                              # 一行衬底接触占的高度
    w_finger: int
    n_finger: int


KIND = {"2f": Kind(1280, 1600, 1380, 1000, 2), "1f": Kind(2280, 1120, 740, 2000, 1)}


class Cell:
    def __init__(self, name):
        self.name, self.rects, self.uses, self.labels = name, {t: [] for t in TYPES}, [], []

    def rect(self, layer, x1, y1, x2, y2):
        self.rects[layer].append((x1, y1, x2, y2))

    def sq(self, layer, x, y, size=None):
        h = (size or CUT[layer]) // 2
        self.rect(layer, x - h, y - h, x + h, y + h)

    def use(self, child, x, y, flip=False, nx=1, ny=1, px=0, py=0):
        self.uses.append((child, x, y, flip, nx, ny, px, py))

    def label(self, layer, x, y, text):
        self.labels.append((layer, x, y, text))

    def bbox(self):
        b = [r for t in self.rects.values() for r in t]
        for c, x, y, flip, nx, ny, px, py in self.uses:
            x1, y1, x2, y2 = c.bbox()
            if flip:
                y1, y2 = -y2, -y1
            b.append((x + x1, y + y1, x + x2 + (nx - 1) * px, y + y2 + (ny - 1) * py))
        return min(r[0] for r in b), min(r[1] for r in b), max(r[2] for r in b), max(r[3] for r in b)

    def write(self, out):
        u = lambda v: _grid(v)
        L = ["magic", "tech gf180mcuC", "magscale 1 10", "timestamp 1"]
        for t in TYPES:
            if self.rects[t]:
                L.append(f"<< {t} >>")
                L += ["rect " + " ".join(str(u(v)) for v in r) for r in self.rects[t]]
        for n, (c, x, y, flip, nx, ny, px, py) in enumerate(self.uses):
            x1, y1, x2, y2 = c.bbox()
            L.append(f"use {c.name} {c.name}_{n}")
            if nx * ny > 1:
                L.append(f"array 0 {nx - 1} {u(px or 5)} 0 {ny - 1} {u(py or 5)}")
            L += ["timestamp 1", f"transform 1 0 {u(x)} 0 {-1 if flip else 1} {u(y)}", f"box {u(x1)} {u(y1)} {u(x2)} {u(y2)}"]
        if self.labels:
            L.append("<< labels >>")
            for n, (layer, x, y, text) in enumerate(self.labels):
                L += [f"rlabel {layer} s {u(x - 20)} {u(y - 20)} {u(x + 20)} {u(y + 20)} 0 {text}", f"port {n + 1} nsew"]
        (Path(out) / f"{self.name}.mag").write_text("\n".join(L + ["<< end >>"]) + "\n", encoding="ascii")


def _grid(v):
    if v % GRID:
        raise ValueError(f"不在格点上:{v}")
    return v // GRID


def geometry(kind, wire):
    """画图和手算共用的几个位置(nm):bl 位线中心 x,pad 漏极过孔中心 (x, y),mem 占位中心,row 行线中心 y。"""
    w = WIDTHS[kind, wire]
    if kind == "2f":
        return dict(w, bl=320, pad=(960, 800), mem=(960, 800), row_y=800)
    return dict(w, bl=820, pad=(1960, 790), mem=(1520, 560), row_y=560)


def leaf(kind, wire, probe=False):
    k, g = KIND[kind], geometry(kind, wire)
    c = Cell(f"cell_{kind}_{wire}" + ("_probe" if probe else ""))
    px, bl, (dx, dy), (mx, my) = k.px, g["bl"], g["pad"], g["mem"]
    x0, x1 = 140, px - 140                                         # 扩散区左右边
    if kind == "2f":
        src, gates, active = (0, 1600), ((260, 540), (1060, 1340)), (-180, 1780)
        contacts = (320, 960)
        pads = {"metal2": (820, 540, 1100, 1060), "metal3": (770, 610, 1150, 990), "metal4": (770, 610, 1150, 990)}
        bit = (-190, 1790)
        s_strap, d_strap = (130, 1130), (150, 1150)
    else:
        src, gates, active = (0,), ((260, 540),), (-180, 980)
        contacts = (330, 820, 1310, 1960)
        pads = {"metal2": (1820, 460, 2100, 980), "metal3": (1770, 600, 2150, 980), "metal4": (1330, 370, 2150, 980)}       # M2 垫取最窄的 0.28,位线才能最宽
        bit = (-190, 1120)
        s_strap, d_strap = (160, 2150), (160, 2150)
    y = active[0]
    for a, b in gates:                                             # 扩散 – 栅 – 扩散;多晶硅一直画到邻列,露出扩散区 0.22 µm
        c.rect("ndiff", x0, y, x1, a)
        c.rect("nmos", x0, a, x1, b)
        c.rect("polysilicon", x0 - 220, a, x0, b)
        c.rect("polysilicon", x1, a, x1 + 220, b)
        y = b
    c.rect("ndiff", x0, y, x1, active[1])
    for sy in src:                                                 # 源:接触 – M1 – via1 – M2 位线
        for x in contacts:
            c.sq("ndiffc", x, sy)
        c.rect("metal1", s_strap[0], sy - 130, s_strap[1], sy + 130)
        c.sq("via1", bl, sy)
    c.rect("metal2", bl - g["bit"] // 2, bit[0], bl + g["bit"] // 2, bit[1])
    for x in contacts:                                             # 漏:接触 – M1 – via1 – M2 – via2 – M3 – via3 – M4(下电极)
        c.sq("ndiffc", x, 800)
    c.rect("metal1", d_strap[0], dy - 130, d_strap[1], dy + 130)
    for via in ("via1", "via2", "via3"):
        c.sq(via, dx, dy)
    for m, r in pads.items():
        c.rect(m, *r)
    c.rect("metal5", 0, g["row_y"] - g["row"] // 2, px, g["row_y"] + g["row"] // 2)
    if probe:
        c.sq("via4", mx, my)
    else:
        c.sq("comment", mx, my, MEM)
    return c


def tap_leaf(kind, wire):
    """一列宽的一段衬底接触行:P+ 扩散 + 接触 + M1 地线沿 x 连通,位线 M2 直穿过去。y 从 0(下面一组的边界)到 KIND.tap。"""
    k, g = KIND[kind], geometry(kind, wire)
    c = Cell(f"tap_{kind}_{wire}")
    y = k.tap // 2
    c.rect("psubdiff", 0, y - 180, k.px, y + 180)
    for x in (670, 1610) if kind == "1f" else (640,):
        c.sq("psubdiffcont", x, y)
    c.rect("metal1", 0, y - 130, k.px, y + 130)
    c.rect("metal2", g["bl"] - g["bit"] // 2, 0, g["bl"] + g["bit"] // 2, k.tap)
    return c


def gate_leaf(kind):
    """每行左端的栅线引出:多晶硅接触 + M1(双指时把两根栅连在一起)。"""
    c = Cell(f"gate_{kind}")
    if kind == "2f":
        for a, b in ((260, 540), (1060, 1340)):
            c.rect("polysilicon", -120, a, 0, b)
        c.rect("polysilicon", -480, 260, -120, 1340)
        y = 800
    else:
        c.rect("polysilicon", -120, 260, 0, 540)
        c.rect("polysilicon", -480, 220, -120, 580)
        y = 400
    c.sq("polycontact", -300, y)
    c.rect("metal1", -490, y - 190, -110, y + 190)
    return c


def row_origins(kind, rows, tap_every=0):
    """每行的 (原点 y, 是否上下翻转) 和衬底接触行的原点 y、总高。tap_every = 0 不放;否则每组 tap_every 行,接触放在组的正中。"""
    k, out, taps, y = KIND[kind], [], [], 0
    for i in range(rows):
        if tap_every and i % tap_every == tap_every // 2:
            taps.append(y)
            y += k.tap
        flip = kind == "1f" and i % 2 == 0
        out.append((y + k.py if flip else y, flip))
        y += k.py
    return out, taps, y


def array(kind, wire, rows, cols, name=None, tap_every=0, gate_ends=True, labels=True, probe=False, lib=None):
    """rows × cols 的阵列,单元直接拼接。端口:rl_i(M5)、bl_j(M2)、g_i(M1)、be_i_j(M4 下电极)、VSS(衬底接触的 M1)。
    gate_ends=False 时没有栅线引出,每根栅各是一个端口 g_i_指。lib:{名: Cell},收集用到的子单元。"""
    k, g = KIND[kind], geometry(kind, wire)
    top = Cell(name or f"arr_{kind}_{wire}_{rows}x{cols}" + ("_probe" if probe else ""))
    lib = {} if lib is None else lib
    get = lambda c: lib.setdefault(c.name, c)
    cell, (org, taps, height) = get(leaf(kind, wire, probe)), row_origins(kind, rows, tap_every)
    for y, flip in org:
        top.use(cell, 0, y, flip, cols, 1, k.px, k.py)
        if gate_ends:
            top.use(get(gate_leaf(kind)), 0, y, flip)
    for y in taps:
        top.use(get(tap_leaf(kind, wire)), 0, y, False, cols, 1, k.px, k.tap)
    if labels:
        at = lambda i, dy: org[i][0] + (-dy if org[i][1] else dy)
        for i in range(rows):
            top.label("metal5", 100, at(i, g["row_y"]), f"rl_{i}")
        for j in range(cols):
            top.label("metal2", j * k.px + g["bl"], 200, f"bl_{j}")
        for i in range(rows):
            if gate_ends:
                top.label("metal1", -300, at(i, 800 if kind == "2f" else 400), f"g_{i}")
            else:
                for f, y in enumerate((400, 1200)[:k.n_finger]):
                    top.label("polysilicon", 0, at(i, y), f"g_{i}_{f}")
        for i in range(0 if probe else rows):                      # probe 里下电极就是行线,不另起名字
            for j in range(cols):
                top.label("metal4", j * k.px + g["pad"][0], at(i, 800), f"be_{i}_{j}")
        if taps:
            top.label("metal1", 100, taps[0] + k.tap // 2, "VSS")
    lib[top.name] = top
    top.size = (cols * k.px, height)
    return top


def reference(kind, rows, cols, name, tap=True, gate_ends=True, probe=False, w_total=2.0):
    """和版图比对用的网表:每个单元一只 W/L = 2/0.28 µm 的 nfet_03v3,漏 = 下电极 be_i_j(probe 时直接是行线),源 = 位线,体 = 衬底。
    忆阻器不在网表里:行线和下电极各是端口,互不相连。单个单元(没有栅线引出)时两指各写一只 1 µm 的管子,因为两根栅还没连上。"""
    sub = "VSS" if tap else "VSUBS"
    k = KIND[kind]
    split = not gate_ends and k.n_finger > 1
    ports = [f"rl_{i}" for i in range(rows)] + [f"bl_{j}" for j in range(cols)]
    ports += [f"g_{i}_{f}" for i in range(rows) for f in range(k.n_finger)] if not gate_ends else [f"g_{i}" for i in range(rows)]
    ports += [] if probe else [f"be_{i}_{j}" for i in range(rows) for j in range(cols)]
    L = [f".subckt {name} " + " ".join(ports + ([sub] if tap else []))]
    for i in range(rows):
        for j in range(cols):
            d = f"rl_{i}" if probe else f"be_{i}_{j}"
            for f in range(k.n_finger if split else 1):
                g = f"g_{i}" if gate_ends else f"g_{i}_{f}"
                w = w_total / k.n_finger if split else w_total
                L.append(f"X{i}_{j}_{f} {d} {g} bl_{j} {sub} nfet_03v3 w={w:g}u l=0.28u")
    return "\n".join(L + [".ends", ".end"]) + "\n"


def average_area(kind):
    """(单元面积, 摊上衬底接触行之后的平均面积),µm²。"""
    k, n = KIND[kind], TAP_EVERY[kind]
    a = k.px * k.py / 1e6
    return a, a * (1 + k.tap / (n * k.py))


def write_all(out):
    """生成全部版图,返回 {名: Cell}。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lib = {}
    for kind, wire in VARIANTS:
        n = TAP_EVERY[kind]
        array(kind, wire, 1, 1, f"one_{kind}_{wire}", gate_ends=False, lib=lib)
        array(kind, wire, 4, 4, tap_every=4, lib=lib)
        array(kind, wire, 4, 4, tap_every=4, probe=True, lib=lib)
        array(kind, wire, 16, 16, tap_every=16, lib=lib)
        array(kind, wire, TILE, TILE, f"tile_{kind}_{wire}", tap_every=n, labels=False, lib=lib)
        array(kind, wire, TILE, TILE, f"tileL_{kind}_{wire}", tap_every=n, lib=lib)            # 同一个小块,带端口名,只用来和网表比对
        for line in ("row", "bit"):
            array(kind, f"{wire}_bad_{line}", 4, 4, tap_every=4, lib=lib)
    for c in lib.values():
        c.write(out)
    return lib


def write_lines(out, sizes=(32, 64)):
    """量线电阻、电容用的长条阵列,N 和 2N 个单元。返回 {(kind, wire, 用途, N): 顶层名}。
    row:3 行 × N 列,量中间那一行的行线、栅线电容和栅线电阻;rowR:同样的,但占位换成 via4,行线接到了管子上,Magic 才会给它提取电阻;
    bit:N 行 × 3 列(带衬底接触行),量中间那一列的位线。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lib, names = {}, {}
    for kind, wire in VARIANTS:
        for n in sizes:
            for what, rows, cols in (("row", 3, n), ("rowR", 3, n), ("bit", n, 3)):
                name = names[kind, wire, what, n] = f"line_{kind}_{wire}_{what}_{n}"
                array(kind, wire, rows, cols, name, tap_every=TAP_EVERY[kind] if what == "bit" else 0, probe=what == "rowR", lib=lib)
    for c in lib.values():
        c.write(out)
    return names


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    for c in write_all(ap.parse_args().out).values():
        print(c.name)
