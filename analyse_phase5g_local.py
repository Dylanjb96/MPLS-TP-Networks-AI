#Reproduce the Phase 5G exploratory CSVs without changing Stage 4 data.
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


REPORT = "Phase5G_Stage4_Final_Reports.zip"
CSV = "complete_policy_rows.csv"
BUNDLE = "Phase5G_Archives.zip"
ARCHIVES = [REPORT] + [f"Phase5G_Stage4_{c}_Cohorts.zip" for c in CELLS]
NAMES = {c: [f"{c}__{t}__{s}.json.gz" for t in TOPOS for s in STREAMS] for c in CELLS}
DEFAULT_OUT = Path("outputs/phase5g/exploratory_diagnostics")


def locate(base, auto):
    """Use one complete source. Never combine raw and archived cohorts."""
    base = base.expanduser().resolve()
    if base.is_file():
        return "bundle", base
    if not base.exists() and base.with_suffix(".zip").is_file():
        return "bundle", base.with_suffix(".zip")

    checks = []
    for folder in dict.fromkeys((base / "outputs" / "phase5g", base / "phase5g", base)):
        cohorts = folder / "stage4_final" / "cohorts"
        report = folder / "stage4_final_report" / CSV
        if not (report.is_file() or cohorts.is_dir()):
            continue
        found = {f.name for f in cohorts.glob("*.json.gz") if f.is_file()}
        missing = [n for c in CELLS for n in NAMES[c] if n not in found]
        if report.is_file() and not missing:
            return "raw", folder
        detail = f"{cohorts} has {480-len(missing)}/480 expected files."
        if missing:
            detail += f" Missing example: {missing[0]}"
        if not report.is_file():
            detail += f" Missing report: {report}"
        checks.append(detail)

    for folder in (base, base / "Phase5G_Archives", base / "Phase5G_Archives" / "Phase5G_Archives"):
        missing = [n for n in ARCHIVES if not (folder / n).is_file()]
        if not missing:
            return "zips", folder
        if len(missing) < len(ARCHIVES):
            checks.append(f"{folder} has {9-len(missing)}/9 archives. Missing example: {missing[0]}")
    for file in (base / BUNDLE, base / "Phase5G_Archives" / BUNDLE):
        if file.is_file():
            return "bundle", file

    # A user-specified folder may contain archives in separate subdirectories.
    if not auto and base.is_dir():
        matches = {n: [] for n in ARCHIVES}
        for p in base.rglob("Phase5G_Stage4_*.zip"):
            if p.name in matches and p.is_file():
                matches[p.name].append(p)
        if all(len(x) == 1 for x in matches.values()):
            return "nested", {n: paths[0] for n, paths in matches.items()}
        for name, paths in matches.items():
            if len(paths) > 1:
                checks.append(f"Multiple copies of {name}. Specify a folder containing a single set.")
                break
    if auto:
        # Only check the named Stage 4 archives in the default Downloads folder.
        down = Path.home() / "Downloads"
        if (down / BUNDLE).is_file():
            return "bundle", down / BUNDLE
        if all((down / "Phase5G_Archives" / n).is_file() for n in ARCHIVES):
            return "zips", down / "Phase5G_Archives"
        if all((down / n).is_file() for n in ARCHIVES):
            return "zips", down
    checks.append(f"No complete Stage 4 inputs found under {base}.")
    checks.append("Run in the MPLS-AI folder or give --inputs the full path of Phase5G_Archives.zip.")
    checks.append("An empty folder cannot supply the data. There is no need to rerun Stage 4.")
    raise ValueError(chr(10).join(checks))


def fingerprint(data, name, records):
    records.append(dict(name=name, sha256=hashlib.sha256(data).hexdigest()))
    return data


def chunks(mode, source, records):
    #Yield the report and then one cell at a time, reading only expected members.
    if mode == "raw":
        def load(path):
            return fingerprint(path.read_bytes(), path.relative_to(source).as_posix(), records)
        yield load(source / "stage4_final_report" / CSV)
        folder = source / "stage4_final" / "cohorts"
        for c in CELLS:
            yield {name: load(folder / name) for name in NAMES[c]}
        return

    from contextlib import ExitStack
    with ExitStack() as stack:
        if mode == "bundle":
            outer = stack.enter_context(zipfile.ZipFile(source))
            paths = {}
            for name in ARCHIVES:
                found = [i for i in outer.infolist() if i.filename.split("/")[-1] == name]
                require(len(found) == 1, f"Expected one {name} inside {source}. Choose the combined ZIP or the folder containing all nine ZIPs.")
                paths[name] = found[0]

        def open_archive(name):
            if mode == "bundle":
                contents = outer.read(paths[name])
            else:
                file = source[name] if mode == "nested" else source / name
                contents = file.read_bytes()
            return zipfile.ZipFile(io.BytesIO(fingerprint(contents, name, records)))

        with open_archive(REPORT) as archive:
            require(archive.namelist().count(CSV) == 1, f"Expected {CSV} in {REPORT}")
            report = archive.read(CSV)
        yield report
        for c, name in zip(CELLS, ARCHIVES[1:]):
            with open_archive(name) as archive:
                require(sorted(archive.namelist()) == sorted(NAMES[c]), f"Unexpected cohort file list in {name}")
                cohort_data = {n: archive.read(n) for n in NAMES[c]}
            yield cohort_data
            del cohort_data


def report_index(data):
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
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


def read_cell(files, cell, reports):
    result = {}
    for t in TOPOS:
        for s in STREAMS:
            key = f"{cell}__{t}__{s}"
            body = decode_member(files[key + ".json.gz"], key)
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
    parser.add_argument("--inputs", type=Path, help="Optional input directory or combined ZIP path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="New results folder, relative to current directory")
    parser.add_argument("--check", action="store_true", help="Locate files without calculating or writing results")
    args = parser.parse_args()
    try:
        mode, source = locate(args.inputs or Path.cwd(), auto=args.inputs is None)
        print(f"Input mode: {mode}", flush=True)
        print(f"Source: {source if mode != 'nested' else args.inputs.resolve()}", flush=True)
        print(f"Output: {args.out.resolve()}", flush=True)
        if args.check:
            print("Location check only. Full data validation takes place during analysis.")
            return
        require(not args.out.exists(), f"Output already exists: {args.out.resolve()}. Use --out with a fresh folder.")
        tables = {k: [] for k in ("input_hashes", "policy_summary", "weighted_comparisons",
                                  "service_rates", "service_comparisons", "topology_differences")}
        from contextlib import closing
        with closing(chunks(mode, source, tables["input_hashes"])) as data:
            reports = report_index(next(data))
            for cell in CELLS:
                tabulate(cell, read_cell(next(data), cell, reports), reports, tables)
                print(f"Checked {cell} with 60 cohorts and six policies", flush=True)
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in tables.items():
            with (args.out / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})
        print(f"Completed post hoc summaries for 480 cohorts, 2,880 runs and 5,760,000 decisions in {args.out.resolve()}")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, EOFError, csv.Error) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
