"""用 PDK 自带的 KLayout 规则文件查 GDS(不经过 run_drc.py:它要 docopt 和 klayout 的 Python 包,这里没有)。

拼法和 run_drc.py 的单进程模式一样:main.drc + 全部规则表 + tail.drc 拼成一个文件,变体 C(顶层 9K、5 层金属、MIM B),flat 模式;
天线和密度是单独的两个文件,各跑一次、单独报。只在 PDK 外面写文件。
"""
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

DECK = Path(os.environ.get("PDK_ROOT", "")) / "gf180mcuC/libs.tech/klayout/drc/rule_decks"
SWITCHES = dict(metal_top="9K", mim_option="B", metal_level="5LM", feol="true", beol="true", offgrid="true", conn_drc="true",
                density="false", split_deep="false", slow_via="false", verbose="false", run_mode="flat", thr="4")
SKIP = ("antenna", "density", "main", "layers_def", "tail")


def assemble(work):
    """拼出主规则文件,和天线、密度一起放进 work。返回 {名: 路径}。"""
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    tables = sorted(p for p in DECK.glob("*.drc") if not any(s in p.name for s in SKIP))
    parts = [DECK / "main.drc", *tables, DECK / "tail.drc"]
    (work / "main.drc").write_bytes(b"\n".join(p.read_bytes() for p in parts))
    for n in ("layers_def", "antenna", "density"):
        (work / f"{n}.drc").write_bytes((DECK / f"{n}.drc").read_bytes())
    return {n: work / f"{n}.drc" for n in ("main", "antenna", "density")}


def counts(report):
    """报告文件 → ({规则: 违规个数}, 一共定义了多少条规则)。"""
    root = ET.parse(report).getroot()
    out = {}
    for item in root.iter("item"):
        name = item.findtext("category").strip("'")
        out[name] = out.get(name, 0) + 1
    return out, len(root.find("categories").findall("category"))


def run(gds, top, deck, table, work, exe="klayout"):
    rep = Path(work) / f"{Path(gds).stem}_{table}.lyrdb"
    rep.unlink(missing_ok=True)
    args = [x for k, v in dict(SWITCHES, input=gds, topcell=top, report=rep, table_name=table).items() for x in ("-rd", f"{k}={v}")]
    r = subprocess.run([exe, "-b", "-r", str(deck), *args], capture_output=True, text=True, cwd=work)
    if r.returncode or not rep.exists():
        raise RuntimeError(f"KLayout 规则检查没跑成({gds} {table}):\n{(r.stdout + r.stderr)[-3000:]}")
    fired, n = counts(rep)
    return dict(rules=n, violations=fired)
