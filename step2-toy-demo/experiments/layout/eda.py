"""调用 Magic、Netgen、KLayout 的小函数。工具由 `source /data/chaoyihe/dm_snn/eda/activate` 提供(PATH 和 PDK_ROOT)。"""
import os
import subprocess
from pathlib import Path

PDK = Path(os.environ.get("PDK_ROOT", "/nonexistent")) / "gf180mcuC"
MAGIC_TECH = PDK / "libs.tech/magic/gf180mcuC.tech"
NETGEN_SETUP = PDK / "libs.tech/netgen/gf180mcuC_setup.tcl"


def need_tools():
    if not MAGIC_TECH.exists():
        raise SystemExit("先运行:source /data/chaoyihe/dm_snn/eda/activate(需要 magic、klayout、netgen-lvs、ngspice 和 PDK_ROOT)")


def call(cmd, cwd, log=None, timeout=3600):
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    text = r.stdout + r.stderr
    if log:
        Path(log).write_text(text, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} 返回 {r.returncode}:\n{text[-3000:]}")
    return text


def magic(tcl, cwd, name):
    """在 cwd(放 .mag 的目录)里不开窗口运行一段 Tcl。脚本里要用 puts 打出 DONE,没打出来就当作失败。"""
    script = Path(cwd) / f"{name}.tcl"
    script.write_text("drc off\n" + tcl + "\nputs DONE\nquit -noprompt\n", encoding="utf-8")
    text = call(["magic", "-dnull", "-noconsole", "-rcfile", MAGIC_TECH.with_name("gf180mcuC.magicrc"), script.name], cwd, Path(cwd) / f"{name}.log")
    if "\nDONE" not in text:
        raise RuntimeError(f"Magic 脚本 {name} 没跑完:\n{text[-3000:]}")
    return text


def klayout_py(script, cwd, name, **defs):
    args = [x for k, v in defs.items() for x in ("-rd", f"{k}={v}")]
    return call(["klayout", "-b", "-r", script, *args], cwd, Path(cwd) / f"{name}.log")
