"""在 KLayout 里运行(klayout -b -r pictures.py -rd gds=<目录> -rd dst=<目录>):单元和小块一角的图。

cell_<画法>.png  同一块地方(2 × 2 个单元)按层分四格:晶体管和 M1;M2 位线和漏极的 M2 垫;M3、M4 垫和忆阻器占位;M5 行线。黑框 = 一个单元。
tile_<画法>_corner.png  64 × 64 小块的左下角,扩散区、多晶硅、M1、M2、M5 和占位叠在一起(双指的看得到第一行衬底接触)。
"""
import os
import sys

import pya

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_layout as C  # noqa: E402

NDIFF, PDIFF = (900, 0), (901, 0)                                  # 由 COMP 和注入层算出来的,只用于画图
# 层: (颜色, KLayout 填充图案编号(0 实心,1 空心,2–9 点和斜线), 名字)
STYLE = {NDIFF: (0x4CAF50, 0, "n+ diffusion"), PDIFF: (0xD98CC0, 0, "p+ tap"), (30, 0): (0xC0392B, 0, "poly"), (34, 0): (0x2F6FE0, 5, "metal1"),
         (33, 0): (0x000000, 0, "contact"), (35, 0): (0x0B1F66, 0, "via1"), (36, 0): (0xE08A1E, 9, "metal2"), (38, 0): (0x7A3E00, 0, "via2"),
         (42, 0): (0x7D4FBF, 5, "metal3"), (40, 0): (0x2B0F66, 0, "via3"), (46, 0): (0x149C9C, 9, "metal4"), (81, 0): (0x808080, 5, "metal5"),
         (250, 0): (0xE8112D, 0, "memristor placeholder")}
PANELS = [("diffusion, poly (gate line), metal1", (NDIFF, PDIFF, (30, 0), (34, 0), (33, 0))),
          ("metal2: bit line and drain pad", (NDIFF, (30, 0), (36, 0), (35, 0), (38, 0))),
          ("metal3 and metal4 pads, memristor", ((42, 0), (46, 0), (40, 0), (250, 0))),
          ("metal5: row line over memristor", ((46, 0), (81, 0), (250, 0)))]
FRAME, TEXT = (998, 0), (999, 0)


def region(ly, top, layer, box):
    q = lambda a: pya.Region(top.begin_shapes_rec_touching(ly.layer(*a), box)).merged()
    if layer in (NDIFF, PDIFF):
        r = q((22, 0)) & q((32, 0) if layer == NDIFF else (31, 0))
    else:
        r = q(layer)
    return r & pya.Region(box.to_itype(ly.dbu))


def render(fig, layers, box, w, path):
    """fig 里的图层按给定顺序叠(后面的在上面)。"""
    lv = pya.LayoutView()
    for k, v in {"background-color": "#ffffff", "grid-visible": "false", "cell-box-visible": "false", "text-visible": "true", "text-color": "#000000",
                 "default-text-size": "0.13"}.items():
        lv.set_config(k, v)
    cv = lv.cellview(lv.create_layout(True))
    cv.layout().assign(fig)
    cv.cell = cv.layout().top_cell()
    lv.max_hier()
    lv.clear_layers()
    for layer in layers:
        p = pya.LayerPropertiesNode()
        p.source = f"{layer[0]}/{layer[1]}@1"
        color, dither, _ = STYLE.get(layer, (0x000000, 1, ""))
        p.fill_color = p.frame_color = color
        p.dither_pattern, p.width = dither, 2 if layer == FRAME else 1
        lv.insert_layer(lv.end_layers(), p)
    lv.zoom_box(box)
    lv.get_pixels_with_options(w, int(w * box.height() / box.width()), 0, 2).write_png(path)


def cell_picture(kind, wire, src, path):
    k, ly = C.KIND[kind], pya.Layout()
    ly.read(src)
    px, py, m = k.px / 1e3, k.py / 1e3, 0.12
    box = pya.DBox(-m, -m, 2 * px + m, 2 * py + m)
    fig = pya.Layout()
    fig.dbu = ly.dbu
    c, W, H = fig.create_cell("fig"), box.width() + 0.25, box.height() + 0.45
    for n, (title, layers) in enumerate(PANELS):
        d = pya.DVector((n % 2) * W, (1 - n // 2) * H)
        for layer in layers:
            c.shapes(fig.layer(*layer)).insert(region(ly, ly.top_cell(), layer, box).moved(d.to_itype(ly.dbu)))
        one = pya.DBox(0, 0, px, py) if kind == "2f" else pya.DBox(0, py, px, 2 * py)
        for b in (one, one.enlarged(0.008, 0.008)):
            c.shapes(fig.layer(*FRAME)).insert(b.moved(d))
        t = pya.DText(title, pya.DTrans(d + pya.DVector(-m, box.top + 0.06)))
        t.size = 0.13
        c.shapes(fig.layer(*TEXT)).insert(t)
    seen = [x for _, ls in PANELS for x in ls]
    order = [x for x in STYLE if x in seen] + [FRAME, TEXT]
    render(fig, order, pya.DBox(-0.25, -0.25, 2 * W - 0.1, 2 * H - 0.15), 1300, path)


def corner_picture(kind, src, path):
    ly = pya.Layout()
    ly.read(src)
    box = pya.DBox(-0.7, -0.5, 11.5, 16.4)
    fig = pya.Layout()
    fig.dbu = ly.dbu
    c = fig.create_cell("fig")
    order = [NDIFF, PDIFF, (30, 0), (34, 0), (36, 0), (81, 0), (250, 0)]
    for layer in order:
        c.shapes(fig.layer(*layer)).insert(region(ly, ly.top_cell(), layer, box))
    render(fig, order, box, 1000, path)


for kind, wire in C.VARIANTS:
    cell_picture(kind, wire, f"{gds}/arr_{kind}_{wire}_4x4.gds", f"{dst}/cell_{kind}_{wire}.png")        # noqa: F821  gds、dst 由 -rd 给出
    corner_picture(kind, f"{gds}/tile_{kind}_{wire}.gds", f"{dst}/tile_{kind}_{wire}_corner.png")       # noqa: F821
print("DONE")
