"""Read-only, post hoc analysis of the eight Phase 5G Stage 4 cohort archives.
Run with Python 3.11+ and the standard library. See README.md.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import zipfile
from collections import Counter
from pathlib import Path

CELLS = [f"{family}_{suffix}" for family in ("H", "L") for suffix in ("BASE", "BW", "HOLD", "K2")]
POLICIES = ("scenario_minimax", "gnn_PPO", "mlp_PPO", "C_frozen", "footprint", "greedy")
PAIRS = (("gnn_PPO", "mlp_PPO"), ("scenario_minimax", "gnn_PPO"))
WEIGHT = dict(signalling_control=5, operational_voice=5, level_crossing=5,
              ocs_control=3, cctv_video=2, passenger_information=1)
TOPOS = range(801, 821)
STREAMS = range(77000, 77003)
MEAN = statistics.mean
T_975_19 = 2.093024054408263
N = 2000


def require(ok, text):
    if not ok:
        raise ValueError(text)


def find_input(folder, name, fingerprints):
    files = [p for p in folder.rglob(name) if p.is_file()]
    require(len(files) == 1, f"Expected one {name} under {folder}, found {len(files)}")
    with files[0].open("rb") as src:
        fingerprints.append(dict(name=name, sha256=hashlib.file_digest(src, "sha256").hexdigest()))
    return files[0]


def report_index(folder, fingerprints):
    path = find_input(folder, "Phase5G_Stage4_Final_Reports.zip", fingerprints)
    with zipfile.ZipFile(path) as archive:
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open("complete_policy_rows.csv"), encoding="utf-8-sig")))
    index = {(r["cell"], int(r["topology_seed"]), int(r["stream_seed"]), r["policy"]): r for r in rows}
    keys = {(c, t, s, p) for c in CELLS for t in TOPOS for s in STREAMS for p in POLICIES}
    require(len(index) == len(rows) and set(index) == keys, "Missing, duplicate or extra policy rows")
    return index


def decode_member(raw, key):
    raw = gzip.decompress(raw)
    item = json.loads(raw)
    b = item["body"]
    # Archives use compact, sorted JSON. Fall back to re-encoding for other formatting.
    prefix = b'{"body":'
    suffix = b',"body_sha256":"' + item["body_sha256"].encode("ascii") + b'"}'
    if raw.startswith(prefix) and raw.endswith(suffix):
        payload = raw[len(prefix):-len(suffix)]
    else:
        payload = json.dumps(b, sort_keys=True, separators=(",", ":")).encode("utf-8")
    require(hashlib.sha256(payload).hexdigest() == item["body_sha256"], f"Body checksum mismatch in {key}")
    require(b["cohort_key"] == key and set(b["traces"]) == set(POLICIES), f"Invalid cohort {key}")
    return b


def check_trace(trace, reference, row, key):
    require(len(trace) == N == int(row["requests"]), f"Request count mismatch in {key}")
    sequence = [(r["request_id"], r["service"], r["weight"]) for r in trace]
    if reference is None:
        require(len({x[0] for x in sequence}) == N and
                all(WEIGHT.get(c) == w for _, c, w in sequence), f"Bad request or weight in {key}")
    else:
        require(sequence == reference, f"Offered service sequence differs in {key}")
    require(all(r["request_index"] == i and r["admitted"] in (0, 1) for i, r in enumerate(trace)),
            f"Bad decision in {key}")
    offered = Counter(x[1] for x in sequence)
    accepted = Counter(r["service"] for r in trace if r["admitted"])
    require(set(offered) == set(WEIGHT), f"Missing service class in {key}")
    denominator = sum(WEIGHT[c] * offered[c] for c in WEIGHT)
    rate = {c: 100 * accepted[c] / offered[c] for c in WEIGHT}
    contribution = {c: 100 * WEIGHT[c] * accepted[c] / denominator for c in WEIGHT}
    score = 100 * float(row["weighted_admission"])
    require(sum(accepted.values()) == int(row["admitted"]) and abs(sum(contribution.values()) - score) < 1e-8,
            f"Trace and report totals differ in {key}")
    return sequence, (offered, accepted, rate, contribution, score)


def read_cell(path, cell, reports):
    result = {}
    with zipfile.ZipFile(path) as archive:
        names = {f"{cell}__{t}__{s}.json.gz" for t in TOPOS for s in STREAMS}
        require(len(archive.namelist()) == len(names) and set(archive.namelist()) == names, f"Unexpected files in {cell}")
        for t in TOPOS:
            for s in STREAMS:
                key = f"{cell}__{t}__{s}"
                body = decode_member(archive.read(key + ".json.gz"), key)
                ref = None
                for p in POLICIES:
                    row = reports[cell, t, s, p]
                    require(all(row[k] == body["input_hashes"][k]
                                for k in ("network_sha256", "request_sha256", "candidates_sha256")),
                            f"Input digests differ in {key} {p}")
                    ref, result[t, s, p] = check_trace(body["traces"][p], ref, row, key + " " + p)
    return result


def describe(d):
    require(len(d) == 20, "Expected 20 topology differences")
    avg = MEAN(d)
    half = T_975_19 * statistics.stdev(d) / math.sqrt(len(d))
    return dict(mean_difference_pp=avg, nominal_95_low_pp=avg-half, nominal_95_high_pp=avg+half,
                wins=sum(v > 1e-10 for v in d), ties=sum(abs(v) <= 1e-10 for v in d),
                losses=sum(v < -1e-10 for v in d))


def tabulate(cell, data, reports, out):
    for p in POLICIES:
        runs = [data[t, s, p] for t in TOPOS for s in STREAMS]
        rows = [reports[cell, t, s, p] for t in TOPOS for s in STREAMS]
        for c, w in WEIGHT.items():
            n = sum(r[0][c] for r in runs)
            a = sum(r[1][c] for r in runs)
            out["service_rates"].append(dict(cell=cell, policy=p, service=c, priority_weight=w,
                offered=n, admitted=a, rejected=n-a, mean_admission_pct=MEAN(r[2][c] for r in runs),
                weighted_score_contribution_pp=MEAN(r[3][c] for r in runs)))
        out["policy_summary"].append(dict(cell=cell, policy=p, runs=len(rows),
            mean_weighted_admission_pct=MEAN(r[4] for r in runs),
            discretionary=sum(int(r["discretionary"]) for r in rows),
            overrides=sum(int(r["overrides"]) for r in rows),
            runs_reaching_full_usable_capacity=sum(float(r["exact_trajectory_peak_scenario_utilization"]) == 1 for r in rows)))
    for p, q in PAIRS:
        ids = dict(cell=cell, first=p, second=q)
        totals = []
        services = {c: [] for c in WEIGHT}
        components = {c: [] for c in WEIGHT}
        for t in TOPOS:
            pairs = [(data[t, s, p], data[t, s, q]) for s in STREAMS]
            delta = MEAN(u[4]-v[4] for u, v in pairs)
            totals.append(delta)
            for c in WEIGHT:
                gap = MEAN(u[2][c]-v[2][c] for u, v in pairs)
                part = MEAN(u[3][c]-v[3][c] for u, v in pairs)
                services[c].append(gap)
                components[c].append(part)
                out["topology_differences"].append(dict(**ids, topology=t, service=c,
                    admission_difference_pp=gap, weighted_gap_contribution_pp=part))
            require(abs(sum(x[-1] for x in components.values()) - delta) < 1e-8, "Decomposition mismatch")
        out["weighted_comparisons"].append(dict(**ids, **describe(totals)))
        for c in WEIGHT:
            out["service_comparisons"].append(dict(**ids, service=c, **describe(services[c]),
                weighted_gap_contribution_pp=MEAN(components[c])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Parent folder containing the nine original ZIPs")
    parser.add_argument("--out", type=Path, required=True, help="New folder to create for results")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output folder. Existing results will be preserved.")
    if not args.inputs.is_dir():
        parser.error("Input folder does not exist")
    tables = {k: [] for k in ("input_hashes", "policy_summary", "weighted_comparisons",
                                "service_rates", "service_comparisons", "topology_differences")}
    reports = report_index(args.inputs, tables["input_hashes"])
    archives = {c: find_input(args.inputs, f"Phase5G_Stage4_{c}_Cohorts.zip", tables["input_hashes"]) for c in CELLS}
    for cell, path in archives.items():
        tabulate(cell, read_cell(path, cell, reports), reports, tables)
        print(f"Checked {cell} with 60 cohorts and six policies", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (args.out / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"Completed post hoc summaries for 480 cohorts, 2,880 runs and 5,760,000 decisions in {args.out}")


if __name__ == "__main__":
    main()
