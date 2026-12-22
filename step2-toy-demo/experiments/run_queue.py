"""简单的 GPU 任务队列:--jobs 文件每行一条命令(在 step2-toy-demo 下执行),--workers 个工人,第 i 个用 GPU i % --gpus;--gpu-list 给了就只在这几块里轮流。
每条命令的输出写 --logs/<行号>.log;失败的行号记进 --logs/FAILED;全部做完写 --logs/DONE。已有 .ok 标记的行跳过(可重启)。
--logs/SKIP 的每一行是一个子串:还没开始的命令含有它就不跑(记进 --logs/SKIPPED),用来在一条线已经不过之后撤掉更高的档。

    .venv/bin/python experiments/run_queue.py --jobs results/readback/eval/jobs.txt --logs results/readback/eval/logs --workers 24
"""
import argparse
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

STEP2 = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--gpu-list", default=None, help="只用这几块 GPU,逗号分隔,例如 4,5,6,7")
    args = ap.parse_args()
    gpus = args.gpu_list.split(",") if args.gpu_list else [str(g) for g in range(args.gpus)]
    logs = Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    q = queue.Queue()
    for i, line in enumerate(Path(args.jobs).read_text(encoding="utf-8").splitlines()):
        if line.strip() and not line.startswith("#") and not (logs / f"{i:04d}.ok").exists():
            q.put((i, line))
    lock = threading.Lock()

    def worker(w):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[w % len(gpus)], PYTHONUNBUFFERED="1", PYTHONUTF8="1")
        while True:
            try:
                i, cmd = q.get_nowait()
            except queue.Empty:
                return
            skip = logs / "SKIP"
            pats = [x.strip() for x in skip.read_text(encoding="utf-8").splitlines() if x.strip()] if skip.exists() else []
            if any(x in cmd for x in pats):
                with lock, open(logs / "SKIPPED", "a", encoding="utf-8") as f:
                    f.write(f"{i:04d}: {cmd}\n")
                continue
            with open(logs / f"{i:04d}.log", "w", encoding="utf-8") as f:
                f.write(f"# {cmd}\n# gpu {gpus[w % len(gpus)]} start {time.strftime('%F %T')}\n")
                f.flush()
                rc = subprocess.call(cmd, shell=True, cwd=STEP2, env=env, stdout=f, stderr=subprocess.STDOUT)
                f.write(f"# rc {rc} end {time.strftime('%F %T')}\n")
            with lock:
                if rc == 0:
                    (logs / f"{i:04d}.ok").touch()
                else:
                    with open(logs / "FAILED", "a", encoding="utf-8") as f:
                        f.write(f"{i:04d} rc {rc}: {cmd}\n")

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(args.workers)]
    for t in threads:
        t.start()
        time.sleep(2)
    for t in threads:
        t.join()
    (logs / "DONE").write_text(time.strftime("%F %T") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
