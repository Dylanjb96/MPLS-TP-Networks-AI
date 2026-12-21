"""Matched traffic and topology transfer. Development only, no final-data command."""
from __future__ import annotations
import argparse
from pathlib import Path
from phase5h_stage1.design import SIZES
from phase5h_stage1.evaluate import preflight
from phase5h_stage1.workflow import ROOT, pilot, source_identity, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight", help="Check the freeze, paired generator, mesh structure and policy dispatch")
    run = sub.add_parser("pilot", help="Run both families on development data")
    run.add_argument("--nodes", type=int, choices=SIZES, default=60)
    run.add_argument("--pairs", type=int, default=2)
    run.add_argument("--streams", type=int, default=3)
    run.add_argument("--workers", type=int, choices=[1, 2, 3], default=1)
    run.add_argument("--resume", action="store_true")
    chk = sub.add_parser("verify", help="Verify saved reports against their traces")
    chk.add_argument("--nodes", type=int, choices=SIZES, default=60)
    chk.add_argument("--replay", action="store_true", help="Regenerate candidates and independently check all masks")
    args = parser.parse_args()
    try:
        if args.cmd == "preflight":
            source_identity()
            print(f"PHASE5H_STAGE1_PREFLIGHT_OK fingerprint={preflight()} role=DEV_ONLY")
            return
        base = (ROOT / "outputs" / "phase5h").resolve()
        root = base / f"stage1_dev_{args.nodes}"
        if args.cmd == "pilot":
            report = pilot(root, args.nodes, args.pairs, args.streams, args.resume, args.workers)
        else:
            report = verify(root, replay=args.replay)
            if args.nodes * 4 * report["runs"] != report["decisions"]:
                raise ValueError("Selected size does not match stored results")
        print(f"PHASE5H_STAGE1_{args.cmd.upper()}_OK role=DEV_ONLY "
              f"matched_streams={report['paired_streams']} cohorts={report['graph_cohorts']} "
              f"runs={report['runs']} decisions={report['decisions']} violations={report['violations']}")
        print("Evidence:", root)
    except (OSError, ValueError, RuntimeError, KeyError, EOFError) as err:
        parser.exit(1, f"PHASE5H_STAGE1_STOP {err}\n")


if __name__ == "__main__":
    main()
