"""Optional reproducibility comparison for the two bundled development pilots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from phase5h_stage1.design import FAMILIES, POLICIES, schedule
from phase5h_stage1.workflow import ROOT, case_file, unpack, verify


def compare(reference, local):
    stats = [verify(r) for r in (reference, local)]
    configs = [json.loads((r / "plan.json").read_bytes()) for r in (reference, local)]
    if {k: v for k, v in configs[0].items() if k != "software"} != {
            k: v for k, v in configs[1].items() if k != "software"}:
        raise ValueError("The study plans or sources differ. Compare identical pilot sizes and settings.")
    cfg = configs[0]
    actions = 0
    for case in schedule(cfg["nodes"], cfg["pairs"], cfg["streams"]):
        a, b = [unpack(case_file(root, case), stat["plan_sha256"])
                for root, stat in zip((reference, local), stats, strict=True)]
        if a["offers"] != b["offers"]:
            raise ValueError(f"{case.key} traffic templates differ")
        for family in FAMILIES:
            x, y = a["families"][family], b["families"][family]
            for field in ("inputs", "endpoints", "counts"):
                if x[field] != y[field]:
                    raise ValueError(f"{case.key} {family} mismatch in {field}")
            for policy in POLICIES:
                u, v = x["policies"][policy], y["policies"][policy]
                for i, (left, right) in enumerate(zip(u["trace"], v["trace"], strict=True)):
                    # Ignore floating-point probabilities if stored. Compare discrete decisions.
                    for k in ("admitted", "chosen_index", "chosen_candidate_id", "feasible_candidates",
                              "greedy_index", "overridden", "state_digest"):
                        if left[k] != right[k]:
                            raise ValueError(f"{case.key} {family} {policy} decision {i}: {k} differs")
                    actions += 1
                if u["oracle"]["oracle_sha256"] != v["oracle"]["oracle_sha256"]:
                    raise ValueError(f"{case.key} {family} {policy} terminal reservations differ")
    return actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, choices=(60, 500), required=True)
    opt = parser.parse_args()
    name = f"stage1_dev_{opt.nodes}"
    try:
        n = compare(ROOT / "phase5h_stage1_reference" / name, ROOT / "outputs" / "phase5h" / name)
        print(f"PHASE5H_REFERENCE_MATCH nodes={opt.nodes} decisions={n} role=DEV_ONLY")
    except (ValueError, KeyError, RuntimeError, FileNotFoundError) as err:
        parser.exit(1, f"PHASE5H_REFERENCE_CHECK_STOP {err}\n")
