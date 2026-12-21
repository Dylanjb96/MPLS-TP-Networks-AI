"""Run the Phase 5H development checks from an existing Phase 5G project."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*arguments):
    print("\n> python " + " ".join(arguments), flush=True)
    job = subprocess.run([sys.executable, *arguments], cwd=ROOT, check=False)
    if job.returncode:
        print("PHASE5H_STAGE1_INCOMPLETE  Keep existing outputs and review the message above.", flush=True)
        raise SystemExit(job.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2,
                        help="Parallel pilot streams. Use 1 for lower memory use.")
    parser.add_argument("--small-only", action="store_true", help="Stop after the 60-node pilot")
    parser.add_argument("--replay-500", action="store_true",
                        help="Also regenerate all candidates in the slower 500-node verification")
    args = parser.parse_args()
    if args.replay_500 and args.small_only:
        parser.error("--replay-500 requires the 500-node pilot")
    script = "run_phase5h_stage1.py"
    print("Phase 5H Stage 1  |  Development data only  |  CPU", flush=True)
    run("-m", "pytest", "-q", "tests/test_phase5h_stage1.py")
    run(script, "preflight")
    for n, pairs in (("60", "2"), ("500", "1")):
        size = ["--nodes", n]
        folder = ROOT / "outputs" / "phase5h" / ("stage1_dev_" + n)
        if (folder / "completion.json").is_file():
            print(f"Found completed output for {n} nodes. Checking the saved pilot.", flush=True)
        else:
            extra = ["--resume"] if folder.exists() else []
            run(script, "pilot", *size, "--pairs", pairs, "--streams", "3",
                "--workers", str(args.workers), *extra)
        extra = ["--replay"] if n == "60" or args.replay_500 else []
        run(script, "verify", *size, *extra)
        run("compare_phase5h_stage1.py", *size)
        if args.small_only:
            print("PHASE5H_SMALL_PILOT_OK  Run without --small-only for 500 nodes.", flush=True)
            return
    print("\nPHASE5H_STAGE1_COMPLETE role=DEV_ONLY runs=72 decisions=59520 "
          "reference_matches=2 replay_500=" + str(args.replay_500), flush=True)


if __name__ == "__main__":
    main()
