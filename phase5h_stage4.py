#Phase 5H Stage 4. Run from the existing MPLS-AI project root with Python 3.11+.

 # python phase5h_stage4.py preflight     Development checks only (default).
 # python phase5h_stage4.py run           Explicitly start or resume the locked evaluation.
 # python phase5h_stage4.py status        File counts only. Safe from another CMD window.
 # python phase5h_stage4.py verify        Rebuild all tables from the saved evidence.
 # python phase5h_stage4.py verify --replay   Also repeat the full capacity replay.

#Default 2 CPU workers. Add --workers 1 if memory is limited. The run command
#requires a successful local preflight. It handles simulation, replay, independent
#scoring, reporting and verification. Keep the same driver, frozen files, software
#and project. Never delete or replace partial evidence after a validation failure.

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import gzip
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics as stats
import sys
import tempfile
from types import ModuleType
import zlib

VERSION = "PHASE5H_STAGE4_CONFIRMATORY_V1"
PROTOCOL = "121e0abe73072a1a95c9d6d97aa1e7e4537571a7c7e7e58603cf2678d9194760"
LOCK = "794d72033f759cec50fc5ba7481898fe6fdcf944601f56e048a4a9d24b5a55e4"
STAGE3_SOURCE = "a10038125c6c42b889a64bd542182941f49eabd2f58470f89a3b0cc60a60a191"
SCRIPT = Path(__file__).resolve()
H, L = FAMILIES = ("hierarchical", "ladder")
G, M, O, R = POLICIES = ("gnn_PPO", "mlp_PPO", "scenario_minimax", "greedy")
ID_FIELDS = ("pair", "stream", "family", "policy", "graph_sha256", "template_sha256",
             "request_sha256", "candidates_sha256", "decision_sha256", "oracle_sha256",
             "admitted", "admitted_weight", "offered_weight")
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return sha(encode(obj))


def driver():
    return SCRIPT.read_bytes().replace(b"\r\n", b"\n")


def safe(path):
    require(not path.is_symlink() and path.resolve() == path, f"Unexpected linked path {path}")
    return path


def read(path):
    return safe(path).read_bytes()


def require_bytes(path, expected):
    require(path.is_file() and read(path) == expected, f"Missing or changed evidence {path}")


def install_root(root):
    require((root / "phase5h_stage1" / "workflow.py").is_file(),
            "Start in the MPLS-AI project folder containing phase5h_stage1.")
    if sys.path[0] != str(root):
        sys.path.insert(0, str(root))


@dataclass(frozen=True)
class ConfirmCase:
    """The confirmed schedule has its own namespace. No development seed overrides."""
    nodes: int
    pair: int
    stream: int

    def __post_init__(self):
        require(all(type(x) is int for x in (self.nodes, self.pair, self.stream))
                and self.nodes == 500 and 1 <= self.pair <= 20 and self.stream in range(3),
                "Outside the committed design")

    @property
    def key(self):
        return f"CF{self.pair:02d}_S{self.stream}"

    @property
    def count(self):
        return 2000

    @property
    def traffic_seed(self):
        return 9520000 + 3 * (self.pair - 1) + self.stream

    def topology_seed(self, family):
        return 9510000 + 2 * (self.pair - 1) + FAMILIES.index(family)

    def endpoint_seed(self, family):
        return 9530000 + 6 * (self.pair - 1) + 2 * self.stream + FAMILIES.index(family)


def assignments(cases):
    return [dict(case=c.key, pair=c.pair, stream=c.stream, family=f,
                 topology_seed=c.topology_seed(f), template_seed=c.traffic_seed,
                 endpoint_seed=c.endpoint_seed(f)) for c in cases for f in FAMILIES]


def bind_protocol(root):
    install_root(root)
    folder = safe(root / "outputs" / "phase5h" / "stage3_protocol")
    locked = read(folder / "PROTOCOL_LOCK.json")
    require(sha(locked) == LOCK, "The Stage 3 lock differs from the verified Windows lock. Preserve the files.")
    require(sha(read(folder / "design.json")) == PROTOCOL, "Wrong protocol design")
    # Use the exact source copy saved by Stage 3 even when its launcher has moved.
    src = folder / "phase5h_stage3_source.txt"
    program = read(src)
    require(sha(program) == STAGE3_SOURCE, "The locked Stage 3 analysis source changed")
    s3 = ModuleType("phase5h_locked_analysis")
    s3.__file__ = str(src)
    exec(compile(program, str(src), "exec"), s3.__dict__)
    from phase5h_stage1 import workflow as v1
    v1.torch.set_num_threads(1)
    v1.torch.set_num_interop_threads(1)
    print("Checking the Stage 3 files, frozen models and development evidence...", flush=True)
    # Stage 3's zero-observations line refers only to the time of the lock.
    with redirect_stdout(io.StringIO()):
        package, design_id, writer = s3.build_package(root)
        require(design_id == PROTOCOL, "Unexpected regenerated protocol")
        s3.process(folder, "verify", package, design_id, writer)
    package["PROTOCOL_LOCK.json"] = locked
    require(all(read(folder / k) == b for k, b in package.items()), "Protocol changed during verification")
    cases = tuple(ConfirmCase(500, i, j) for i in range(1, 21) for j in range(3))
    slots = assignments(cases)
    require(len(s3.check_schedule(slots)) == 220 and
            s3.csv_data(slots) == package["reserved_seeds.csv"] and
            len({c.key for c in cases}) == 60 and
            (s3.FAMILIES, s3.POLICIES) == (FAMILIES, POLICIES), "Protocol assignment mismatch")
    validation = json.loads(package["validation.json"])
    require(len(validation["passed_tests"]) == 29 and validation["pilot"]["discrete_sha256"] == s3.PILOT_REFERENCE,
            "Missing Stage 3 test or pilot evidence")
    context = dict(stage=VERSION, protocol_sha256=PROTOCOL, lock_sha256=LOCK,
                   driver_sha256=sha(driver()), stage3_files={k:sha(b) for k,b in package.items()},
                   environment=validation["environment"], source_sha256=s3.SOURCE,
                   evaluated_checkpoints=json.loads(package["design.json"])["sources"]["evaluated_checkpoints"])
    print("STAGE4_LOCK_OK design_tests=29 reserved_seeds=220 lock_sha256=" + LOCK, flush=True)
    return s3, v1, context, cases, json.loads(package["excluded_5h_500_inputs.json"])


def guard(root, v1, ctx):
    require(sha(driver()) == ctx["driver_sha256"] and v1.ROOT == root,
            "Driver or project location changed")
    for name, h in ctx["stage3_files"].items():
        require(sha(read(root / "outputs" / "phase5h" / "stage3_protocol" / name)) == h,
                "Changed Stage 3 record " + name)
    conf = v1.settings(500, 20, 3)
    require(digest(conf["source"]) == ctx["source_sha256"] and conf["software"] == ctx["environment"]
            and v1.torch.get_num_threads() == 1, "Changed simulator, models or environment")


def trace_sha(trace):
    fields = ("request_id", "admitted", "chosen_index", "chosen_candidate_id",
              "feasible_candidates", "greedy_index", "overridden", "state_digest")
    return digest([[x[k] for k in fields] for x in trace])


def rescore(case, body, rows, services, prior):
    """Count chosen routes directly from raw records and derive weights from the offer list."""
    from phase5f.traffic import CLASSES
    offers = body["offers"]
    n = case.count
    require(len(offers) == n and len(rows) == 8 and len(services) == 8 * len(CLASSES),
            "Incomplete records " + case.key)
    offered = Counter(x["service_class"] for x in offers)
    den = sum(x["priority_weight"] for x in offers)
    parts = {(x["family"], x["policy"], x["service"]):x for x in services}
    require(len(parts) == len(services), "Duplicated service record")
    for r, (f,p) in zip(rows, ((f,p) for f in FAMILIES for p in POLICIES), strict=True):
        tag = f"{case.key} {f} {p}"
        require((r["pair"],r["stream"],r["family"],r["policy"],r["nodes"],r["requests"],r["violations"])
                == (case.pair,case.stream,f,p,case.nodes,n,0), "Policy grid error " + tag)
        require((r["topology_seed"], r["template_seed"], r["endpoint_seed"]) ==
                (case.topology_seed(f), case.traffic_seed, case.endpoint_seed(f)), "Seed mismatch " + tag)
        if prior is not None:
            for k, old in prior.items():
                require(r[k] not in old, f"Reused development {k} in {tag}")
        trace = body["families"][f]["policies"][p]["trace"]
        counts = Counter()
        changes = 0
        for i, (o, t) in enumerate(zip(offers, trace, strict=True)):
            y = int(t["chosen_index"] >= 0)
            require(t["request_index"] == i and t["request_id"] == o["request_id"]
                    and t["admitted"] == y == int(t["feasible_candidates"] > 0)
                    and bool(t["chosen_candidate_id"]) == bool(t["greedy_candidate_id"]) == bool(y)
                    and t["weight"] == o["priority_weight"] == CLASSES[o["service_class"]][0]
                    and t["service"] == o["service_class"], f"Raw decision mismatch {tag} at {i}")
            counts[o["service_class"]] += y
            changes += int(t["chosen_candidate_id"] != t["greedy_candidate_id"])
        num = sum(CLASSES[k][0] * a for k, a in counts.items())
        taken = sum(counts.values())
        require((r["admitted"], r["rejected"], r["admitted_weight"], r["offered_weight"], r["overrides"])
                == (taken, n-taken, num, den, changes) and 0 <= changes <= r["discretionary"] <= taken
                and r["weighted_admission"] == num/den and r["ordinary_admission"] == taken/n,
                "Independent score mismatch " + tag)
        require(all(math.isfinite(r[k]) and r[k] >= 0 for k in
                    ("generation_seconds_shared","policy_seconds","oracle_seconds")), "Invalid duration " + tag)
        for k, (weight, _, _) in CLASSES.items():
            a = parts[f,p,k]
            require((a["offered"],a["admitted"],a["priority"],a["rejected"]) ==
                    (offered[k],counts[k],weight,offered[k]-counts[k])
                    and a["weighted_contribution_pp"] == 100*counts[k]*weight/den,
                    "Service score mismatch " + tag)
        r["decision_sha256"] = trace_sha(trace)
        r["case"] = case.key
    return [{k:r[k] for k in ID_FIELDS} for r in rows]


def audit(v1, case, body, prior, replay=False):
    # The frozen inspector regenerates the template, endpoints and graph. With replay
    # enabled it also regenerates every route, checks all options and the final loads.
    rows, parts = v1.inspect(case, body, replay=replay)
    ids = rescore(case, body, rows, parts, prior)
    return rows, parts, ids


def group_reports(s3, rows, services, slots, prior):
    """Use the locked analysis unmodified. Recheck pair weighting from raw numerators."""
    from phase5f.traffic import CLASSES
    result = s3.analyse(rows, slots, prior=prior)
    ids = sorted({r["pair"] for r in rows})
    by = {(r["pair"],r["stream"],r["family"],r["policy"]):r for r in rows}
    pairs, policies, cohorts, rates, contributions = [], [], [], [], []
    scores = {}
    share = {}
    for i in ids:
        for f in FAMILIES:
            for j in range(3):
                group = [by[i,j,f,p] for p in POLICIES]
                x = group[0]
                require(len({r["generation_seconds_shared"] for r in group}) == 1, "Shared timing mismatch")
                cohorts.append({k:x[k] for k in ("case","pair","stream","family","nodes","edges",
                    "topology_seed","template_seed","endpoint_seed",*s3.COLUMNS,"generation_seconds_shared")})
            for p in POLICIES:
                rr = [by[i,j,f,p] for j in range(3)]
                scores[i,f,p] = stats.mean(Fraction(100*r["admitted_weight"],r["offered_weight"]) for r in rr)
                pairs.append(dict(pair=i,family=f,policy=p,weighted_pct=float(scores[i,f,p]),
                                  ordinary_pct=100*sum(r["admitted"] for r in rr)/6000))
    for f in FAMILIES:
        for p in POLICIES:
            rr = [by[i,j,f,p] for i in ids for j in range(3)]
            def total(k):
                return sum(r[k] for r in rr)
            n, admitted, multi, changes = map(total, ("requests","admitted","discretionary","overrides"))
            weighted = stats.mean(scores[i,f,p] for i in ids)
            policies.append(dict(family=f,policy=p,weighted_pct=float(weighted),ordinary_pct=100*admitted/n,
                         offered=n,admitted=admitted,rejected=n-admitted,multiple_feasible=multi,
                         changes_from_first_feasible=changes,change_pct_when_multiple=100*changes/multi if multi else "",
                         policy_seconds=total("policy_seconds"),policy_ms_per_offer=1000*total("policy_seconds")/n,
                         oracle_seconds=total("oracle_seconds"),violations=total("violations")))
            for k, (weight, _, _) in CLASSES.items():
                subset = [v for v in services if (v["family"],v["policy"],v["service"]) == (f,p,k)]
                require(len(subset) == len(rr), "Incomplete service data")
                offered = sum(v["offered"] for v in subset)
                accepted = sum(v["admitted"] for v in subset)
                share[f,p,k] = stats.mean(Fraction(100*v["admitted"]*weight,
                     by[v["pair"],v["stream"],f,p]["offered_weight"]) for v in subset)
                rates.append(dict(family=f,policy=p,service=k,priority=weight,offered=offered,admitted=accepted,
                            pooled_within_service_pct=100*accepted/offered if offered else "",
                            contribution_pp=float(share[f,p,k])))
            require(sum(share[f,p,k] for k in CLASSES) == weighted, "Service contributions disagree")
    for k in CLASSES:
        h, l = [share[f,G,k]-share[f,M,k] for f in FAMILIES]
        contributions.append(dict(service=k,H_pp=float(h),L_pp=float(l),D_pp=float(l-h)))
    require(abs(sum(c["D_pp"] for c in contributions)-result["D"]["mean"]) < 1e-10, "Decomposition mismatch")
    for row in result["by_pair"]:
        i = row["pair"]
        h, l = [scores[i,f,G]-scores[i,f,M] for f in FAMILIES]
        require([row[k] for k in ("H","L","D")] == [float(h),float(l),float(l-h)], "Pair gap mismatch")
    comparisons = [dict(scope="primary" if k == "D" else "reversal criterion",
                   family=f,first=G,second=M,unit="pp",**result[k])
                   for k,f in (("D","ladder_minus_hierarchical"),("H",H),("L",L))]
    comparisons.extend(dict(scope="descriptive", unit="pp", **x) for x in result["comparisons"])
    # Stable column order across runs. Keep probabilities and durations at stored precision.
    comparisons = [{k:v[k] for k in comparisons[0]} for v in comparisons]
    tables = dict(policy_runs=rows,policy_summary=policies,cohorts=cohorts,
                  pair_policy_scores=pairs,paired_differences=result["by_pair"],comparisons=comparisons,
                  service_rates=services,service_summary=rates,service_contributions=contributions)
    return result, tables


def interval_text(x):
    if x["lower"] is None:
        return "unavailable (zero sample variance)"
    return f'[{x["lower"]:+.6f}, {x["upper"]:+.6f}]'


def render(result, tables):
    cover = {"decrease":"The GNN minus MLP score was lower on the ladder than on the hierarchy.",
             "increase":"The GNN minus MLP score was higher on the ladder than on the hierarchy.",
             "inconclusive":"The direction of the change in relative performance is inconclusive."}
    lines = ["# Phase 5H Stage 4 | Matched synthetic networks", "", cover[result["direction"]],
             "The joint ranking reversal criterion was " + ("met." if result["reversal"] else "not met."), "",
             "The score is 100 times admitted priority weight divided by offered priority weight in each stream. "
             "H and L compare GNN-PPO with MLP-PPO on hierarchical and ladder networks. "
             "The primary contrast D equals L minus H. Each of 20 independent topology pairs receives equal "
             "weight after averaging three matched streams. Intervals use Student's t with 19 degrees of freedom.",
             "", "| Contrast | Mean (pp) | Sample SD | 95% interval (pp) | Positive / zero / negative pairs |",
             "|---|---:|---:|---|---:|"]
    for k in ("D","H","L"):
        x = result[k]
        lines.append(f'| {k} | {x["mean"]:+.6f} | {x["sd"]:.6f} | {interval_text(x)} | '
                     f'{x["positive"]} / {x["zero"]} / {x["negative"]} |')
    lines += ["", "A decrease requires the upper bound for D to be below zero. A reversal additionally "
              "requires the lower bound for H above zero and the upper bound for L below zero. "
              "Decisions use unrounded values. All other comparisons are descriptive.",
              "", "## Admission and policy timing", "",
              "| Family | Policy | Weighted (%) | Ordinary (%) | Changes from first feasible | Policy ms per offer |",
              "|---|---|---:|---:|---:|---:|"]
    for x in tables["policy_summary"]:
        lines.append(f'| {x["family"]} | {x["policy"]} | {x["weighted_pct"]:.4f} | {x["ordinary_pct"]:.4f} | '
                     f'{x["changes_from_first_feasible"]:,} | {x["policy_ms_per_offer"]:.4f} |')
    time = sum(x["generation_seconds_shared"] for x in tables["cohorts"])
    lines += ["", f"Shared generation and route search totalled {time:,.2f} seconds across 120 cohorts, "
              "counted once per cohort. These elapsed times can overlap across CPU workers. "
              "Policy timing excludes shared route search and the separate capacity check.", "",
              "The replay covered 60 matched streams, 480 policy runs and 960,000 decisions with zero "
              "recorded model violations. The oracle checked every candidate, rejection and terminal reservation. "
              "A separate calculation reconstructed admission scores from the decisions and offers.",
              "", "## Scope", "",
              "These results concern the two frozen checkpoints in two synthetic network families. Matched "
              "offers leave differences in endpoints, distances, capacities and bottlenecks. The study cannot "
              "identify a single causal feature. Minimax optimises the current decision over a bounded candidate "
              "set. No operator data, vendor integration, protection switching, standards compliance or railway "
              "safety conclusions follow from these simulations.", "", "Protocol SHA-256 " + PROTOCOL,
              "", "Stage 3 lock SHA-256 " + LOCK, ""]
    return "\n".join(lines).encode()


def raw_path(folder, c):
    return safe(folder / "pairs" / (c.key + ".json.gz"))


def replay_path(folder, c):
    return safe(folder / "replay" / (c.key + ".json"))


def load_record(folder, c, sig):
    b = read(raw_path(folder,c))
    doc = json.loads(gzip.decompress(b))
    require(doc["signature"] == sig and doc["body_digest"] == digest(doc["body"]),
            "Wrong plan or damaged raw record " + c.key)
    return doc["body"], sha(b)


def proof(c, sig, file_id, ids):
    return encode(dict(case=c.key,plan_sha256=sig,raw_sha256=file_id,decisions=8*c.count,
                  decision_set_sha256=digest(ids),all_candidates_replayed=True,terminal_states_checked=True,
                  scores_recomputed=True,violations=0))


def closed_set(folder, cases, complete=False):
    for sub, fn in (("pairs",raw_path), ("replay",replay_path)):
        paths = {fn(folder,c) for c in cases}
        found = {safe(x) for x in safe(folder/sub).iterdir() if not x.name.endswith(".part")}
        require(found == paths if complete else found <= paths, "Missing or unexpected files in " + sub)
    for c in cases:
        require(not replay_path(folder,c).exists() or raw_path(folder,c).is_file(),
                "Replay without original evidence " + c.key)


def completed_record(v1, folder, c, sig, prior):
    body, h = load_record(folder, c, sig)
    rows, parts, ids = audit(v1, c, body, prior)
    expected = proof(c,sig,h,ids)
    require_bytes(replay_path(folder,c),expected)
    return rows, parts, ids, dict(case=c.key,raw_sha256=h,replay_sha256=sha(expected),decisions=8*c.count)


def collect(s3, v1, folder, cases, sig, prior):
    closed_set(folder,cases,complete=True)
    rows, parts, ids, streams = [], [], [], []
    for i, c in enumerate(cases,1):
        a,b,d,link = completed_record(v1,folder,c,sig,prior)
        rows.extend(a)
        parts.extend(b)
        ids.extend(d)
        streams.append(link)
        if i % 10 == 0:
            print(f"SCORE_CHECK_OK streams={i}/60",flush=True)
    slots = assignments(cases)
    require(len(s3.check_schedule(slots)) == 220 and prior is not None, "Invalid final grid")
    require((len(streams),len(rows),len(parts),sum(r["requests"] for r in rows),sum(r["violations"] for r in rows))
            == (60,480,2880,960000,0), "Final totals failed")
    result, tables = group_reports(s3, rows, parts, slots, prior)
    tables.update(decision_checksums=ids,stream_checksums=streams)
    files = {k+".csv":s3.csv_data(v) for k,v in tables.items()}
    files["summary.json"] = encode(result)
    files["RESULTS.md"] = render(result,tables)
    receipt = dict(stage=VERSION,role="CONFIRMATORY_SYNTHETIC",protocol_sha256=PROTOCOL,lock_sha256=LOCK,
                   plan_sha256=sig,pairs=20,graphs=40,matched_streams=60,cohorts=120,runs=480,
                   decisions=960000,replayed_streams=60,violations=0,model_updates=False,
                   discrete_results_sha256=digest(ids),files_sha256={k:sha(b) for k,b in files.items()})
    return receipt, files, streams, result


# Worker state is created in each spawned process, including on Windows.
def init_worker(root, ctx, final):
    global engine, models, production
    install_root(root)
    from phase5h_stage1 import workflow as engine
    engine.torch.set_num_threads(1)
    engine.torch.set_num_interop_threads(1)
    guard(root,engine,ctx)
    if final:
        require(ctx["lock_sha256"] == LOCK and ctx["protocol_sha256"] == PROTOCOL,
                "Worker received another protocol")
    production = final
    models = None


def worker(job):
    global models
    from phase5h_stage1.design import Case
    action, folder, c, sig, prior = job
    if production:
        require(type(c) is ConfirmCase and folder == engine.ROOT / "outputs" / "phase5h" / "stage4_final_500"
                and prior and sha(read(folder/"plan.json")) == sig, "Unbound final worker")
    else:
        require(type(c) is Case and c == Case(60,1,0) and prior is None, "Unexpected test fixture")
    try:
        if action == "evaluate":
            if models is None:
                models = engine.frozen_models()
                require(set(models) == {G,M} and all(not m.training and next(m.parameters()).device.type == "cpu"
                        for m in models.values()), "Expected both frozen CPU models")
            require(not raw_path(folder,c).exists(), "Stream already exists")
            body = engine.evaluate(c, models)
            data = encode(dict(signature=sig,body_digest=digest(body),body=body))
            engine.write_once(raw_path(folder,c),gzip.compress(data,compresslevel=5,mtime=0))
            audit(engine,c,body,prior)
        else:
            require(action == "replay", "Unknown operation")
            body,h = load_record(folder,c,sig)
            _,_,ids = audit(engine,c,body,prior,replay=True)
            require(sha(read(raw_path(folder,c))) == h, "Raw record changed during replay")
            record = proof(c,sig,h,ids)
            if replay_path(folder,c).exists():
                require_bytes(replay_path(folder,c),record)
            else:
                engine.write_once(replay_path(folder,c),record)
        return c.key
    except (ValueError,TypeError,KeyError,IndexError,AssertionError,EOFError,RuntimeError) as err:
        raise ValueError(f"{action} {c.key} failed. {err}") from err


def dispatch(pool, action, folder, pending, sig, prior):
    if not pending:
        return
    label = "PAIR_OK" if action=="evaluate" else "REPLAY_OK"
    count = 60-len(pending)
    futures = {}
    try:
        for c in pending:
            futures[pool.submit(worker,(action,folder,c,sig,prior))] = c
        for future in as_completed(futures):
            key = future.result()
            require(key == futures[future].key, "Worker returned wrong case")
            count += 1
            print(f"{label} {key} decisions=16000 progress={count}/60",flush=True)
    finally:
        for future in futures:
            future.cancel()


def pool_for(root,ctx,workers,final):
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                               initializer=init_worker,initargs=(root,ctx,final))


def preflight_record(ctx,s3):
    return encode(dict(**ctx,role="DEV_ONLY",pilot_sha256=s3.PILOT_REFERENCE,
                       stage2_discrete_results_sha256=s3.REFERENCE,
                       stage2_raw_decisions_checked=912000,stage2_original_streams=57,
                       worker_fixture="DEV_N60_P01_S0",worker_full_replay=True,
                       development_overlap_rejected=True,corrupt_score_rejected=True,
                       missing_receipt_rejected=True,heldout_decisions=0))


def must_fail(fn, reason):
    try:
        fn()
    except ValueError as exc:
        require(reason in str(exc), f"Unexpected development test failure {exc}")
        return
    raise ValueError("A negative test was accepted " + reason)


def preflight(root, s3, v1, ctx, checkpath):
    from phase5h_stage1.design import Case
    print("Testing the worker and full route replay on DEV_N60_P01_S0...",flush=True)
    c = Case(60,1,0)
    sig = digest({"role":"DEV_ONLY","case":c.key,"context":ctx})
    checkpath.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=checkpath.parent,prefix="dev_") as name:
        tmp = Path(name).resolve()
        (tmp/"pairs").mkdir()
        (tmp/"replay").mkdir()
        with pool_for(root,ctx,1,False) as pool:
            for action in ("evaluate","replay"):
                if action == "replay":
                    must_fail(lambda:completed_record(v1,tmp,c,sig,None), "Missing or changed")
                require(pool.submit(worker,(action,tmp,c,sig,None)).result() == c.key, "Pilot worker mismatch")
        rows,parts,ids,_ = completed_record(v1,tmp,c,sig,None)
        body,_ = load_record(tmp,c,sig)
        links = [[r["family"],r["policy"],body["families"][r["family"]]["inputs"],
                  r["decision_sha256"],r["oracle_sha256"]] for r in ids]
        require(digest(links)==s3.PILOT_REFERENCE and sum(r["requests"] for r in rows)==1920,
                "Frozen worker pilot differs from the original")
        bad = [dict(rows[0],admitted_weight=0)] + rows[1:]
        must_fail(lambda:rescore(c,body,bad,parts,None),"Independent score mismatch")
        must_fail(lambda:rescore(c,body,rows,parts,{"template_sha256":[rows[0]["template_sha256"]]}),
                  "Reused development")
    print("STAGE4_WORKER_OK role=DEV_ONLY decisions=1920 replay=True",flush=True)
    # Exercise the report calculations against all original Stage 2 observations, excluding the pilot.
    dev = root/"outputs"/"phase5h"/"stage2_dev_500"
    cases = [Case(500,i,j) for i in range(2,21) for j in range(3)]
    sig = sha(read(dev/"plan.json"))
    all_rows, all_parts, checks = [], [], []
    for i,c in enumerate(cases,1):
        body,_ = load_record(dev,c,sig)
        a,b,d = audit(v1,c,body,None)
        all_rows.extend(a)
        all_parts.extend(b)
        checks.extend(d)
        if i%10 == 0 or i == len(cases):
            print(f"DEV_RESCORE_OK {i}/57",flush=True)
    require(digest(checks)==s3.REFERENCE, "Stage 2 decisions differ from the audited reference")
    result,tables = group_reports(s3,all_rows,all_parts,assignments(cases),None)
    require(abs(result["D"]["mean"]+4.06476249323)<1e-9 and len(tables["service_summary"])==48,
            "Report regression on development data")
    for rows in tables.values():
        require(len(s3.read_csv(s3.csv_data(rows)))==len(rows),"CSV round-trip failed")
    print(f'STAGE4_DEV_MATCH decisions=912000 D={result["D"]["mean"]:+.6f}pp SHA256={digest(checks)}')
    guard(root,v1,ctx)
    v1.write_once(checkpath,preflight_record(ctx,s3))
    require_bytes(checkpath,preflight_record(ctx,s3))
    print("DRIVER_SHA256="+ctx["driver_sha256"])
    print("PHASE5H_STAGE4_PREFLIGHT_OK role=DEV_ONLY heldout_generated=False heldout_decisions=0")


def active_plan(s3, ctx, cases, prior):
    require(len(s3.check_schedule(assignments(cases))) == 220, "Schedule changed")
    require([len(prior[k]) for k in s3.COLUMNS] == [40,40,60,120,120] and
            sha(encode(prior)) == ctx["stage3_files"]["excluded_5h_500_inputs.json"], "Wrong exclusions")
    return encode(dict(**ctx, role="CONFIRMATORY_SYNTHETIC", scope=s3.SCOPE, families=FAMILIES,
                   policies=POLICIES, preflight_sha256=sha(preflight_record(ctx,s3)),
                   cases=[c.key for c in cases], cpu_threads_per_worker=1,
                   model_updates=False, replay_all_candidates=True, score_from_raw_decisions=True))


@contextmanager
def single_writer(checks):
    # The OS releases this short file lock if the process is interrupted.
    p = safe(checks/"active.lck")
    with p.open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            raise OSError("Cannot acquire the writer lock. Check for an active evaluation and use status.") from err
        yield


def snapshot(v1,folder,s3,ctx,cases,prior,create):
    safe(folder)
    plan = active_plan(s3,ctx,cases,prior)
    binding = {"plan.json":plan,"driver_source.txt":driver(),
               "reserved_seeds.csv":s3.csv_data(assignments(cases)),
               "preflight.json":preflight_record(ctx,s3)}
    if create:
        folder.mkdir(exist_ok=True)
        for k,b in binding.items():
            safe(folder/k)
            if (folder/k).exists():
                require_bytes(folder/k,b)
        if not (folder/"plan.json").exists():
            require(all(p.name.endswith(".part") for p in folder.iterdir()),"Existing evidence has no plan")
        for k,b in binding.items():
            v1.write_once(folder/k,b)
        for sub in ("pairs","replay"):
            safe(folder/sub).mkdir(exist_ok=True)
    for k,b in binding.items():
        require_bytes(folder/k,b)
    return sha(plan)


def execute(root, v1, ctx, folder, cases, prior, sig, workers, repeat=False):
    closed_set(folder,cases,complete=repeat)
    need_eval,need_replay = [],[]
    for c in cases:
        exists = raw_path(folder,c).is_file()
        if replay_path(folder,c).is_file():
            completed_record(v1,folder,c,sig,prior)
            if repeat:
                need_replay.append(c)
        else:
            if exists:
                body,_ = load_record(folder,c,sig)
                audit(v1,c,body,prior)
            else:
                need_eval.append(c)
            need_replay.append(c)
    require(not repeat or not need_eval,"Verify cannot start new simulations")
    if need_eval or need_replay:
        with pool_for(root,ctx,workers,True) as pool:
            print(f"STAGE4_PENDING simulations={len(need_eval)}/60 replays={len(need_replay)}/60 "
                  f"workers={workers}",flush=True)
            dispatch(pool,"evaluate",folder,need_eval,sig,prior)
            guard(root,v1,ctx)
            require(all(raw_path(folder,c).is_file() for c in cases), "Incomplete simulation")
            dispatch(pool,"replay",folder,need_replay,sig,prior)
    closed_set(folder,cases,complete=True)


def publish(v1,folder,receipt,files,links,create):
    # Check every byte again before publishing the completion marker or printing estimates.
    for link in links:
        k = link["case"]
        require(sha(read(folder/"pairs"/(k+".json.gz"))) == link["raw_sha256"] and
                sha(read(folder/"replay"/(k+".json"))) == link["replay_sha256"],
                "Evidence changed during report generation " + k)
    for name,b in files.items():
        p = safe(folder/name)
        if p.exists() or not create:
            require_bytes(p,b)
    for name,b in files.items():
        if create:
            v1.write_once(folder/name,b)
        require_bytes(folder/name,b)
    if create:
        v1.write_once(folder/"completion.json",encode(receipt))
    require_bytes(folder/"completion.json",encode(receipt))


def final_session(root,s3,v1,ctx,cases,prior,checkpath,folder,args):
    require(ctx["lock_sha256"] == LOCK and ctx["protocol_sha256"] == PROTOCOL, "Wrong protocol")
    require(checkpath.is_file(),"Run preflight first with this same file and environment.")
    require_bytes(checkpath,preflight_record(ctx,s3))
    require(not safe(folder/"DISCREPANCY.json").exists(),
            "A validation discrepancy is recorded. Preserve the evidence and review it.")
    done = safe(folder/"completion.json").is_file()
    create = args.command == "run" and not done
    require(create or done, "No completed run. The run command starts or resumes the fixed evaluation.")
    sig = snapshot(v1,folder,s3,ctx,cases,prior,create)
    guard(root,v1,ctx)
    try:
        if create or args.replay:
            execute(root,v1,ctx,folder,cases,prior,sig,args.workers,args.replay)
        print("Checking raw scores, replay receipts, matching and development exclusions...",flush=True)
        receipt, files, links, result = collect(s3,v1,folder,cases,sig,prior)
        guard(root,v1,ctx)
        require_bytes(checkpath,preflight_record(ctx,s3))
        require(snapshot(v1,folder,s3,ctx,cases,prior,False)==sig, "Plan changed during the run")
        closed_set(folder,cases,complete=True)
        publish(v1,folder,receipt,files,links,create)
    except (BrokenProcessPool,InterruptedError,MemoryError):
        raise
    except (ValueError,AssertionError,TypeError,KeyError,IndexError,RuntimeError,EOFError,
            gzip.BadGzipFile,zlib.error,FileNotFoundError) as err:
        incident = dict(time_utc=datetime.now(timezone.utc).isoformat(),plan_sha256=sig,
                        command=args.command,error=type(err).__name__,reason=str(err),
                        reporting="Withhold conclusions. Preserve all records for review.")
        v1.write_once(folder/"DISCREPANCY.json",encode(incident))
        raise
    print("PHASE5H_STAGE4_VERIFY_OK pairs=20 matched_streams=60 cohorts=120 runs=480 "
          "decisions=960000 replayed_streams=60 violations=0")
    for k in ("D","H","L"):
        x=result[k]
        print(f'{k}={x["mean"]:+.6f}pp SD={x["sd"]:.6f}pp CI95={interval_text(x)}')
    print("Direction="+result["direction"],"ranking_reversal="+str(result["reversal"]))
    print("DISCRETE_RESULTS_SHA256="+receipt["discrete_results_sha256"])
    print("COMPLETION_SHA256="+sha(encode(receipt)))
    print("PHASE5H_STAGE4_COMPLETE role=CONFIRMATORY_SYNTHETIC")
    print("Evidence",folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command",choices=("preflight","run","status","verify"),nargs="?",default="preflight")
    parser.add_argument("--workers",type=int,choices=range(1,10),default=2)
    parser.add_argument("--replay",action="store_true",help="Repeat every capacity check during verify")
    parser.add_argument("--project",type=Path,help="Existing MPLS-AI root, default current directory")
    args = parser.parse_args()
    if args.replay and args.command!="verify":
        parser.error("--replay is only for verify. The run command already replays all streams.")
    require(sys.version_info >= (3,11),"Use Python 3.11 or newer in the Stage 3 environment.")
    root = (args.project or Path.cwd()).expanduser().resolve()
    install_root(root)
    home = safe(root/"outputs"/"phase5h")
    folder = safe(home/"stage4_final_500")
    checks = safe(home/"stage4_checks")
    if args.command=="status":
        count = len(list((folder/"pairs").glob("*.json.gz")))
        replay = len(list((folder/"replay").glob("*.json")))
        print(f"File counts only. Streams={count}/60 replays={replay}/60 "
              f"completion={(folder/'completion.json').is_file()} discrepancy={(folder/'DISCREPANCY.json').is_file()}")
        return
    print("Phase 5H Stage 4 |",args.command,flush=True)
    s3,v1,ctx,cases,prior = bind_protocol(root)
    checkpath = safe(checks/(ctx["driver_sha256"]+".json"))
    if args.command=="preflight":
        preflight(root,s3,v1,ctx,checkpath)
        return
    require(checks.is_dir(),"Run preflight with the same driver first.")
    with single_writer(checks):
        final_session(root,s3,v1,ctx,cases,prior,checkpath,folder,args)


if __name__=="__main__":
    mp.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("PHASE5H_STAGE4_INTERRUPTED Existing records retained. Resume run with the same file.")
    except (BrokenProcessPool,InterruptedError,MemoryError) as err:
        sys.exit(f"PHASE5H_STAGE4_INTERRUPTED {err} Preserve the output and retry with fewer workers.")
    except Exception as err:
        sys.exit(f"PHASE5H_STAGE4_STOP {type(err).__name__} {err}\nPreserve the existing evidence. Withhold conclusions.")

