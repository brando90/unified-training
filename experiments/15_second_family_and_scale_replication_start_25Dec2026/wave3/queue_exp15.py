"""One-shot Sherlock dispatcher. Dry run unless --submit, never polls or retries."""
import argparse
import fcntl
import hashlib
import os
import subprocess
from pathlib import Path

B = "cells15_partB_and_3b_lr.sbatch"
C = "cells15_partC_stage_sorted_lr1e6.sbatch"
PINS = {
    B: "b24ec446a2cad691f3aa880cb5b1dd2392ad597e89e39da83cc5f253290247f7",
    C: "dafe46a2ff345b1cd0e9c8cc4894d8265cac6b4f01e0bfbc7f57f4e4400333be",
    "configs/exp15_granite33_2b_lr1e-6.json": "d471c38986e4371bd943e192e4e53ba818300bdf5717d2b3354b77a823fa4e6f",
    "configs/exp15_qwen25_3b_lr1e-6.json": "74e1c783f3aa66850ecd7760c2b6a2313e5c754f15ca0a1a5df66ea9bb2dd60d",
    "../runs/04/schedule_jr1_9001.jsonl": "db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192",
}
# No already submitted array elements are in this scope.
BLOCKS = (
    (B, [12], 4, "interleaved_3b", 1103),
    (C, [3, 4, 5], 4, "stage_sorted_3b", 1101),
    (B, [7, 8, 9], 6, "interleaved_granite", 1101),
    (C, [0, 1, 2], 6, "stage_sorted_granite", 1101),
)


def plan(root, queue):
    slots = max(0, 100 - len(queue))
    active = set()
    for line in queue:
        name, index, jobid, state = line.split("|")
        if name in ("jr1-e15b", "jr1-e15c"):
            active.add((name, int(index)))
    for script, indices, hours, arm, seed in BLOCKS:
        job = "jr1-e15b" if script == B else "jr1-e15c"
        available = []
        for j, index in enumerate(indices):
            cell = root / "runs" / f"{arm}_lr1e-6_s{seed+j}"
            if ((job, index) in active or cell.exists()
                    or any((root / "logs").glob(f"{job}_*_{index}.log"))):
                continue
            if slots:
                available.append(str(index))
                slots -= 1
        if available:
            yield ["sbatch", "--parsable", "--array=" + ",".join(available),
                   "-t", f"{hours:02d}:00:00", str(root / script)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    root = Path(os.environ["SCRATCH"]) / "ut_jr1/exp15"
    if os.environ.get("USER") != "brando9" or not root.is_dir():
        raise SystemExit("Expected Sherlock account and deployed experiment")
    for path, digest in PINS.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise SystemExit("Deployed input differs: " + path)
    # Lock an existing file for simultaneous invocations of this helper.
    with (root / B).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = subprocess.check_output(
            ["squeue", "-u", os.environ["USER"], "-p", "gpu", "-h", "-r", "-o", "%j|%K|%i|%T"],
            text=True).splitlines()
        print(f"gpu {len(queue)}/100")
        for line in queue:
            if line.startswith("jr1-e15"):
                print(line)
        for cmd in plan(root, queue):
            print(" ".join(cmd), flush=True)
            if args.submit:
                print("accepted", subprocess.check_output(cmd, text=True).strip(), flush=True)


if __name__ == "__main__":
    main()
