"""在 KLayout 里运行(klayout -b -r mark_gds.py -rd src=… -rd dst=… -rd cells=名:kind:wire,… -rd out=…)。
给每个 GDS 的单元加上忆阻器占位(250/0),核对:每个占位都在 M4 垫里、在行线 M5 下面,每个 M4 垫正好一个占位,没有 via4;
再量每个 N+ 有源区的最远点离最近的衬底接触多远(规则 DF.14:20 µm)。"""
import json
import os
import sys

import pya

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_layout as C  # noqa: E402

MARK = pya.LayerInfo(250, 0, "memristor_placeholder")
report = {}
for item in cells.split(","):                                      # noqa: F821  src、dst、cells、out 由 -rd 给出
    name, kind, wire = item.split(":")
    ly = pya.Layout()
    ly.read(os.path.join(src, name + ".gds"))                       # noqa: F821
    lm, (mx, my), h = ly.layer(MARK), C.geometry(kind, wire)["mem"], C.MEM // 2
    for c in ly.each_cell():
        if c.name == f"cell_{kind}_{wire}":
            c.shapes(lm).insert(pya.DBox((mx - h) / 1e3, (my - h) / 1e3, (mx + h) / 1e3, (my + h) / 1e3))
    top = ly.cell(name)
    reg = lambda a, b=0: pya.Region(top.begin_shapes_rec(ly.layer(a, b))).merged()
    mark, m4, m5, via4 = reg(250), reg(46), reg(81), reg(41)
    comp, nplus, pplus = reg(22), reg(32), reg(31)
    nact, ptap = comp & nplus, comp & pplus
    far = None
    if not ptap.is_empty():
        lo, hi = 0.0, 40.0                                          # 二分:P+ 接触向外扩多少才盖住全部 N+ 有源区(接触行横贯整个阵列,只有竖直方向的距离)
        while hi - lo > 0.01:
            mid = (lo + hi) / 2
            covered = (nact - ptap.sized(int(mid / ly.dbu), 2)).is_empty()
            lo, hi = (lo, mid) if covered else (mid, hi)
        far = round(hi, 2)
    b = top.dbbox()
    report[name] = dict(bbox_um=[round(v, 3) for v in (b.left, b.bottom, b.right, b.top)], placeholders=mark.count(),
                        placeholder_outside_m4=(mark - m4).count(), placeholder_outside_m5=(mark - m5).count(),
                        m4_pads=m4.count(), m4_pads_without_placeholder=m4.not_interacting(mark).count(), via4=via4.count(),
                        rows_m5=m5.count(), farthest_n_active_to_tap_um=far)
    opt = pya.SaveLayoutOptions()
    opt.format = "GDS2"
    opt.gds2_write_timestamps = False
    ly.write(os.path.join(dst, name + ".gds"), opt)                 # noqa: F821
with open(out, "w") as f:                                           # noqa: F821
    json.dump(report, f, indent=1)
print("DONE")
