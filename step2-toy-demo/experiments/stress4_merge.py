"""把按轴拆开跑的结果合进一个文件夹(设计 docs/superpowers/specs/2026-12-18-stress-4bit-design.md 2026-12-27 的补充)。

    .venv/bin/python experiments/stress4_merge.py --parts <目录>/aging3 --out results/stress/aging3

--parts 下每个子目录是 stress4.py 的一次 --out(例如 <目录>/aging3/pcmfa/TC4W_s0_abs6r5x4.json)。同名文件合成一个,--out 里已有的也算一份:
芯片、模型、基准、改法、理想电路、ADC 量程、赢者通吃的参考都必须一样,同名的点必须逐位相同(除了用时),否则报错,什么都不写。
"""
import argparse
import json
from pathlib import Path

SAME = ("run", "ref_run", "variant", "kind", "levels", "chips", "chip_seed", "ideal", "ref_ideal")
MAYBE = ("adc_range", "wta_ref")                                  # 只有用到的轴才有


def same_row(a, b):
    return {k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"}


def merge(docs):
    out = json.loads(json.dumps(docs[0]))
    for d in docs[1:]:
        for k in SAME:
            if out.get(k) != d.get(k):
                raise ValueError(f"{k} 不一样:{out.get(k)} / {d.get(k)}")
        for k in MAYBE:
            if k in d and out.setdefault(k, d[k]) != d[k]:
                raise ValueError(f"{k} 不一样")
        if out["axes"] is None or d["axes"] is None:
            raise ValueError("没有记轴的文件不能合")
        for name, row in d["rows"].items():
            if name in out["rows"] and not same_row(out["rows"][name], row):
                raise ValueError(f"{name} 两份结果不一样")
            out["rows"].setdefault(name, row)
        out["axes"] = sorted({*out["axes"], *d["axes"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    groups = {}
    for f in sorted(Path(args.parts).glob("*/*.json")):
        groups.setdefault(f.name, []).append(f)
    if not groups:
        raise SystemExit(f"{args.parts} 下没有结果")
    done = {}
    for name, files in groups.items():
        old = Path(args.out) / name
        done[old] = merge([json.loads(f.read_text(encoding="utf-8")) for f in ([old] if old.exists() else []) + files])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for f, d in done.items():                                     # 全部合好了才写
        f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{f}: {len(d['rows'])} 个点,轴 {','.join(d['axes'])}")


if __name__ == "__main__":
    main()
