"""Phase 5H Stage 3 | Prepare, lock or verify the 20-pair protocol.
Use the working Phase 5H environment. Start in the MPLS-AI project root.
    python -B phase5h_stage3.py prepare
    python -B phase5h_stage3.py lock
    python -B phase5h_stage3.py verify
This file has no command to generate or evaluate the new scenarios.
It uses only the existing 500-node development records and one 60-node pilot.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

SCRIPT = Path(__file__).resolve()
VERSION = "PHASE5H_STAGE3_PROTOCOL_V1"
H, L = FAMILIES = ("hierarchical", "ladder")
G, M, O, R = POLICIES = ("gnn_PPO", "mlp_PPO", "scenario_minimax", "greedy")
REFERENCE = "b5ddd5fa6b5ef98a1befec677c7485384dff12791be4400710d950b75410b230"
STAGE2_CORE = "9824862fd5ca4061ec8388cea222ede43ecb1bb2b42b843cd9dcc2e9b6d22ba3"
STAGE2_SCRIPT = "bf787e221bc8d57c26feb4006d937ae0f2dc43fe3e1ce3a56b3fcab610d10c7b"
SOURCE = "b1eb11fcf26ac32d914affe802c2526067e09188707336334cb1de3d8cceabeb"
PILOT_REFERENCE = "ffca88d6c0bf630fa9a3e1041efc44e8f27bdd7d33ae2be04dfd81b923d953a7"
SCOPE = dict(nodes=500, topology_pairs=20, graph_instances=40, streams_per_pair=3,
             templates=60, offers_per_template=2000, cohorts=120, policy_runs=480,
             decisions=960000, mode="dynamic", k=6, max_working_paths=40, headroom_percent=10)
COLUMNS = ("graph_sha256", "structural_sha256", "template_sha256", "request_sha256", "candidates_sha256")
SEEDS = ("topology_seed", "template_seed", "endpoint_seed")
TCRIT = {19:2.10092204024096, 20:2.093024054408263}  # keyed by the number of pairs
STAGE2_TABLES = set("""comparisons decision_checksums graphs leave_one_out pair_policy_scores
paired_differences policy_runs policy_summary precision_planning route_agreement
route_agreement_by_stream seeds service_rates stream_checksums subgroup_contributions
subgroup_rates""".split())


def check(ok, text):
    if not ok:
        raise ValueError(text)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return sha256(data).hexdigest()


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def csv_data(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


PROTOCOL = """# Phase 5H Stage 3 | Prospective matched-network evaluation

**Version 1 • 22 December 2026 • Synthetic single-link protection study**

The presence of this document alone does not lock the study. A verified PROTOCOL_LOCK.json records the local commitment. This is an internal research record. It does not record supervisor approval or public registration.

## Question and decision rule

Does the advantage of the frozen graph neural network (GNN-PPO) over the frozen multilayer perceptron (MLP-PPO) decrease when moving from hierarchical to corridor-ladder networks with matched service requirements?

There is one primary contrast. Within each family and stream, subtract the MLP score from the GNN score. For each topology pair, average these differences over its three streams, giving H for the hierarchy and L for the ladder. Define D = L − H, in percentage points. Report the mean D across 20 pairs, sample SD and two-sided 95% Student t interval with 19 degrees of freedom. Use unrounded values. Each pair gets the same weight. The 60 streams, 120 cohorts and 960,000 decisions are nested observations.

- Support for the predicted loss of relative performance requires the upper endpoint of the interval for mean D to be strictly below zero. A lower endpoint strictly above zero supports the opposite direction. Otherwise the direction is inconclusive.
- Use the stronger description “ranking reversal” only if the primary criterion passes AND the 95% interval for H lies wholly above zero AND the interval for L lies wholly below zero. This is a joint requirement. A negative D alone can occur when the GNN leads on both families.
- An endpoint of zero fails the corresponding strict criterion. For zero sample variance, report the observed mean and flag the interval as unavailable. Do not make a directional claim from that interval.
- All other comparisons are descriptive. No additional confirmatory tests, early stopping, adaptive sample increases, exclusions based on performance or post hoc model selection are permitted.

## Fixed sample

Evaluate 20 fresh pairs at 500 nodes. Each pair has one independently generated graph of each family. Reuse those two graphs for three dedicated, mutually distinct traffic templates. Each template contains 2,000 dynamic offers. This yields 40 graphs, 60 templates, 120,000 template offers, 120 graph-stream cohorts and 480 policy runs. The new evaluation is independent of the development scenarios, conditional on the fixed generators and checkpoints.

The earlier 19-pair development estimate of the SD of D was 0.83573 pp. The design uses a target half-width of 0.50 pp and allows for a 25% larger SD. With 20 pairs the planning half-width is approximately 2.093 × 1.25 × 0.83573 / √20 = 0.489 pp. This is a precision assumption, with no guaranteed width or statistical power. Report the realised interval even if it is wider.

## Data separation and schedule

Reserve identifiers CF01 through CF20. For pair i from 1 to 20 set j = i − 1. Let f = 0 for hierarchy and 1 for ladder. Let s = 0, 1 or 2.

| Draw | Seed |
|---|---|
| Graph | 9,510,000 + 2j + f |
| Matched template | 9,520,000 + 3j + s |
| Actual endpoints | 9,530,000 + 6j + 2s + f |

The schedule fixes 220 distinct seeds. Graph seeds repeat only across streams within one graph. The template seed is shared only by the two families in the same pair and stream. Endpoints are drawn separately. Keep all earlier Phase 5F, 5G and 5H outcomes out of the estimates. Stage 3 reserves seed numbers only. Generating new graphs, offers, candidates or policy outputs belongs to a later evaluation run. Keep the 5H development Case seed methods unchanged.

## Simulation specification

Use the frozen Phase 5G hierarchy and corridor ladder generators, routing and policy code with the Phase 5H matched offer generator. Run the existing CPU inference path with one numerical thread per process, identical requests and identically ordered candidate sets for all policies within a cohort. Record the runtime environment. Each policy starts empty and has its own reservation history. No future traffic is visible.

An offer arrives each tick starting at zero. Before choosing, release expired services. Sample durations uniformly from 300, 700, 1,200, 2,000 and 3,000 ticks. Sample endpoint roles with probabilities 42% within a region, 34% region to backbone and 24% between regions. Match request ID, arrival, expiry, service class, priority, bandwidth and endpoint role across families. Reconstruct the roles from the realised endpoints.

| Service | Probability | Priority | Uniform choice of Mbps |
|---|---:|---:|---|
| Signalling and control | 19% | 5 | 5, 10, 20 |
| Operational voice | 16% | 5 | 2, 5, 10 |
| Level crossing | 16% | 5 | 5, 10, 20 |
| OCS control | 14% | 3 | 10, 25, 50 |
| CCTV video | 23% | 2 | 50, 100, 200 |
| Passenger information | 12% | 1 | 25, 50, 100 |

Consider at most 40 working paths and keep at most six distinct working and backup path pairs. The two paths in each pair must be physically link-disjoint. Reserve 10% capacity headroom. Check the intact network and each single physical-link failure. A service whose working path fails uses its backup in that scenario. All other services retain working paths. Accept whenever at least one pair is feasible. A voluntary rejection is a protocol failure.

| Policy | Fixed choice |
|---|---|
| GNN-PPO | Phase 5G seed 27, episode 48 |
| MLP-PPO | Phase 5G seed 17, episode 24 |
| Scenario minimax | Enumerate currently feasible pairs. Minimise peak utilisation, then incremental squared utilisation, footprint and path ordering |
| Greedy | First feasible candidate in the common ordering |

No training, new algorithm, checkpoint selection or retuning. Minimax optimises the current decision over a bounded candidate set. There is no claim of global optimality.

## Outcomes and integrity checks

The score is 100 × sum of admitted priority weights / sum of offered priority weights in each stream. Form the ratios before averaging. Also report each policy's ordinary and weighted admission by family, GNN and MLP gaps versus both references, pair-level signs, within-service rates and contributions, first-feasible changes, timing and violations. For each service pool admission counts within class. Compute its weighted contribution using total priority offered across all classes per stream, then average as above. Count the shared route search once per cohort. Timing is descriptive.

Validate the lock, model hashes, reserved schedule and separate evaluation driver before any final generation. Validate the driver on development fixtures only. Reject any overlap with the included development fingerprints, duplicates, incomplete pairings, mismatched templates, invalid routes or inconsistent feasibility. Replay all choices and rejections against all candidates with the single-fault capacity oracle. Validate terminal reservations and independently recalculate scores from raw decisions. Keep raw records, software identity, decision digests and audit results.

Require all 480 runs, 20 complete pairs and zero model violations before drawing the primary conclusion. If validation fails, preserve the affected records, document the discrepancy and withhold the conclusion. Resume a technical interruption on identical inputs without replacing completed work. Do not substitute seeds or pool old results. A substantive design or model change after exposure requires a new protocol and fresh data.

## Scope of interpretation

Results apply to the two synthetic generators and the two frozen checkpoints. Matched offers do not hold distances, bottlenecks, capacities or endpoints fixed. The design cannot isolate a single causal feature, training-seed variability or unseen-family performance. No operator data, TXCare integration, vendor validation, switching latency, standards compliance or railway safety claims are supported. Record engineer and supervisor feedback separately before making railway-specific claims.
"""


def schedule():
    """Only integer reservations. This function invokes no generator."""
    return [dict(case=f"CF{i:02d}_S{s}",pair=i,stream=s,family=f,
                 topology_seed=9510000+2*(i-1)+fi, template_seed=9520000+3*(i-1)+s,
                 endpoint_seed=9530000+6*(i-1)+2*s+fi)
            for i in range(1,21) for s in range(3) for fi,f in enumerate(FAMILIES)]


def check_schedule(rows):
    check(rows == schedule(), "Schedule changed, is incomplete or has reordered cases")
    sets = [{r[k] for r in rows} for k in SEEDS]
    check(len(rows)==120 and list(map(len,sets))==[40,60,120], "Invalid reservation counts")
    union = set.union(*sets)
    check(len(union)==220 and min(union)>6000000, "Overlapping or non-reserved seeds")
    for p in range(1,21):
        for s in range(3):
            a,b = [v for v in rows if (v["pair"],v["stream"])==(p,s)]
            check(a["template_seed"]==b["template_seed"] and a["endpoint_seed"]!=b["endpoint_seed"],
                  "Broken demand pairing")
    return union


def interval(xs):
    n=len(xs)
    check(n in TCRIT and all(math.isfinite(x) for x in xs), "Invalid pair count or scores")
    m=float(statistics.mean(xs))
    sd=statistics.stdev(xs)
    half=TCRIT[n]*sd/math.sqrt(n)
    return dict(pairs=n,mean=m,sd=sd,lower=m-half if sd else None,upper=m+half if sd else None,
                positive=sum(x>0 for x in xs),negative=sum(x<0 for x in xs),zero=sum(x==0 for x in xs))


def analyse(rows, slots, prior=None):
    """Pure paired analysis for integer run summaries after simulation and replay.
    Reusable on the development grid and the eventual locked evaluation grid.
    """
    lookup={(r["pair"],r["stream"],r["family"]):r for r in slots}
    ids=sorted({k[0] for k in lookup})
    keys={(i,j,f) for i in ids for j in range(3) for f in FAMILIES}
    check(len(ids) in TCRIT and len(slots)==len(lookup) and set(lookup)==keys, "Incomplete schedule")
    check(len(rows)==len(keys)*4, "Missing or extra policy run")
    seen={}; templates={}; graphs={}; cohorts={}
    for r in rows:
        i,j,f,p=(r[k] for k in ("pair","stream","family","policy"))
        k=i,j,f
        check(k in lookup and p in POLICIES and (k,p) not in seen, "Unexpected or duplicate run")
        check(all(r[name]==lookup[k][name] for name in SEEDS), "Unscheduled seed")
        n,a,b=r["admitted"],r["admitted_weight"],r["offered_weight"]
        check(all(type(x) is int for x in (n,a,b)) and n<=a<=5*n and 2000-n<=b-a<=5*(2000-n)
              and 0<=n<=2000 and r["requests"]==2000 and r["nodes"]==500 and r["violations"]==0,
              "Invalid totals, request count or protection violation")
        for col in COLUMNS:
            x=r[col]
            check(isinstance(x,str) and len(x)==64 and all(t in "0123456789abcdef" for t in x),
                  "Invalid input fingerprint")
            check(prior is None or x not in prior[col], "Development input reused")
        graph=(r["graph_sha256"],r["structural_sha256"])
        template=(r["template_sha256"],b)
        cohort=(r["request_sha256"],r["candidates_sha256"])
        check(graphs.setdefault((i,f),graph)==graph,"Graph changed across policies or streams")
        check(templates.setdefault((i,j),template)==template,"Traffic or denominator mismatch")
        check(cohorts.setdefault(k,cohort)==cohort,"Policy input mismatch")
        seen[k,p]=Fraction(100*a,b)
    for d,columns in ((graphs,2),(templates,1),(cohorts,2)):
        for idx in range(columns):
            check(len({x[idx] for x in d.values()})==len(d), "Repeated input fingerprint")
    scores={(i,f,p):sum(seen[(i,j,f),p] for j in range(3))/3
            for i in ids for f in FAMILIES for p in POLICIES}
    hh=[scores[i,H,G]-scores[i,H,M] for i in ids]
    ll=[scores[i,L,G]-scores[i,L,M] for i in ids]
    dd=[y-x for x,y in zip(hh,ll,strict=True)]
    h,l,d=map(interval,(hh,ll,dd))
    decrease=d["upper"] is not None and d["upper"]<0
    increase=d["lower"] is not None and d["lower"]>0
    reversal=bool(decrease and h["lower"] is not None and h["lower"]>0 and
                  l["upper"] is not None and l["upper"]<0)
    return dict(H=h,L=l,D=d,direction="decrease" if decrease else "increase" if increase else "inconclusive",
                reversal=reversal,by_pair=[dict(pair=i,H=float(x),L=float(y),D=float(z))
                                            for i,x,y,z in zip(ids,hh,ll,dd,strict=True)],
                comparisons=[dict(family=f,first=a,second=b,**interval(
                    [scores[i,f,a]-scores[i,f,b] for i in ids]))
                    for f in FAMILIES for a in (G,M) for b in (O,R)])


def outcome_fingerprint(trace):
    fields=("request_id","admitted","chosen_index","chosen_candidate_id",
            "feasible_candidates","greedy_index","overridden","state_digest")
    return sha(canonical([[x[k] for k in fields] for x in trace]))


def dev_smoke(v1,Case):
    # The only live inference entry point in this file. No case or seed arguments.
    case=Case(60,1,0)
    check(case.key=="DEV_N60_P01_S0" and case.traffic_seed==5820003,"Unexpected pilot")
    models=v1.frozen_models()
    check(set(models)=={G,M},"Wrong frozen model selection")
    body=v1.evaluate(case,models)
    rows,_=v1.inspect(case,body,replay=True)
    links=[]
    for f in FAMILIES:
        item=body["families"][f]
        for p in POLICIES:
            v=item["policies"][p]
            links.append([f,p,item["inputs"],outcome_fingerprint(v["trace"]),v["oracle"]["oracle_sha256"]])
    value=sha(canonical(links))
    check(value==PILOT_REFERENCE and len(rows)==8 and sum(r["requests"] for r in rows)==1920
          and sum(r["violations"] for r in rows)==0,"60-node smoke test differed from the pilot")
    return dict(case=case.key,runs=8,decisions=1920,full_candidate_replay=True,discrete_sha256=value)


def dev_inputs(v1,Case,folder):
    """Check all saved Stage 2 bytes, including replay receipts. Never redo policy inference here."""
    p=folder/"stage2_dev_500"
    manifest=(p/"completion.json").read_bytes()
    receipt=json.loads(manifest)
    needed=dict(stage="PHASE5H_STAGE2_DEV_500_V1",role="DEVELOPMENT_ONLY",pairs=19,
                graph_instances=38,paired_streams=57,graph_cohorts=114,policy_runs=456,
                decisions=912000,violations=0,replayed_streams=57,script_sha256=STAGE2_SCRIPT,
                discrete_results_sha256=REFERENCE,model_updates=False,final_data_accessed=False)
    check(all(receipt.get(k)==v for k,v in needed.items()),"Stage 2 completion or reference mismatch")
    planbytes=(p/"plan.json").read_bytes()
    plan=json.loads(planbytes)
    check(canonical(plan)==planbytes and sha(planbytes)==receipt["plan_sha256"],"Changed Stage 2 plan")
    check(sha(canonical({k:v for k,v in plan.items() if k!="software"}))==STAGE2_CORE,
          "Stage 2 design differs from the verified reference")
    files=receipt["files_sha256"]
    check(set(files)=={t+".csv" for t in STAGE2_TABLES},"Wrong Stage 2 table set")
    tables={name:(p/name).read_bytes() for name in files}
    for name,raw in tables.items():
        check(sha(raw)==files[name],"Changed Stage 2 table "+name)
    rows=read_csv(tables["policy_runs.csv"])
    decisions=read_csv(tables["decision_checksums.csv"])
    for r in rows:
        for k in ("pair","stream","admitted","admitted_weight","offered_weight","requests","nodes","violations",*SEEDS):
            r[k]=int(r[k])
    for r in decisions:
        for k in ("pair","stream","admitted","admitted_weight","offered_weight"):
            r[k]=int(r[k])
    check(len(rows)==len(decisions)==456 and sha(canonical(decisions))==REFERENCE,"Changed decision digest")
    for r,d in zip(rows,decisions,strict=True):
        check(all(r[k]==v for k,v in d.items()),"Mismatch between decisions and run table")
    slots=[]
    for i in range(2,21):
        for j in range(3):
            c=Case(500,i,j)
            for f in FAMILIES:
                slots.append(dict(pair=i,stream=j,family=f,topology_seed=c.topology_seed(f),
                                  template_seed=c.traffic_seed,endpoint_seed=c.endpoint_seed(f)))
    keys=set(plan["cases"])
    links=read_csv(tables["stream_checksums.csv"])
    check(len(links)==len(keys)==57 and {x["case"] for x in links}==keys,"Stream list incomplete")
    check({x.name for x in (p/"pairs").glob("*.json.gz")}=={k+".json.gz" for k in keys},
          "Wrong development record set")
    check({x.name for x in (p/"replay").glob("*.json")}=={k+".json" for k in keys},
          "Wrong development replay set")
    for link in links:
        k=link["case"]
        data=(p/"pairs"/(k+".json.gz")).read_bytes()
        replay=(p/"replay"/(k+".json")).read_bytes()
        expected=dict(case=k,plan_sha256=sha(planbytes),pair_sha256=sha(data),decisions=16000,
                      all_candidates_replayed=True,violations=0)
        check(link["decisions"]=="16000" and link["pair_sha256"]==sha(data)
              and link["replay_sha256"]==sha(replay) and canonical(expected)==replay,"Evidence mismatch for "+k)
    out=analyse(rows,slots)
    for k,target in (("H",2.18941272362),("L",-1.87534976961),("D",-4.06476249323)):
        check(abs(out[k]["mean"]-target)<1e-9,"Wrong development contrast "+k)
    check(abs(out["D"]["sd"]-0.835729726702)<1e-9 and out["reversal"],"Planning variance mismatch")
    comp=read_csv(tables["comparisons.csv"])
    for label,key in ((H,"H"),(L,"L"),("ladder_minus_hierarchical","D")):
        ref,=[x for x in comp if (x["first"],x["second"],x["contrast"])==(G,M,label)]
        for col,stat in (("mean","mean"),("lower_95","lower"),("upper_95","upper")):
            check(abs(float(ref[col])-out[key][stat])<1e-9,"Previously reported interval disagrees")
    pp=folder/"stage1_dev_500"
    pilot=v1.verify(pp)
    check(pilot["decisions"]==48000 and pilot["violations"]==0,"Original 500-node pilot required")
    old=read_csv((pp/"policy_runs.csv").read_bytes())
    all_dev=rows+old
    exclusions={k:sorted({r[k] for r in all_dev}) for k in COLUMNS}
    check([len(exclusions[k]) for k in COLUMNS]==[40,40,60,120,120],"Incomplete development inventory")
    check(check_schedule(schedule()).isdisjoint({int(r[k]) for k in SEEDS for r in all_dev}),
          "Development seed reused")
    return dict(stage2_completion_sha256=sha(manifest),stage1_pilot_sha256=sha(canonical(pilot)),
                stage2_decisions_sha256=REFERENCE,stage2_pairs=19,development_only=True,
                development_effect_pp=out["D"]["mean"],development_sd_pp=out["D"]["sd"],
                planning_half_width_pp=1.25*out["D"]["sd"]*TCRIT[20]/math.sqrt(20)),exclusions


def fixture(diffs):
    # Artificial counts and hashes only. Even these tests use a distinct dummy seed space.
    slots=[]; rows=[]
    for i in range(1,21):
        for s in range(3):
            for fi,f in enumerate(FAMILIES):
                key=f"mock{i}_{s}_{fi}"
                sl=dict(pair=i,stream=s,family=f,topology_seed=-1000-2*i-fi,
                        template_seed=-2000-3*i-s,endpoint_seed=-3000-6*i-2*s-fi)
                slots.append(sl)
                hashes={k:sha(x.encode()) for k,x in zip(COLUMNS,(f"g{i}_{fi}",f"z{i}_{fi}",
                        f"t{i}_{s}","r"+key,"c"+key),strict=True)}
                for p in POLICIES:
                    # Equal probability weights within each stream but different totals across streams.
                    mult=(1,2,4)[s]
                    delta=diffs[fi](i,s) if p==G else 0
                    rows.append(dict(**sl,**hashes,nodes=500,requests=2000,policy=p,admitted=1300+delta,
                           offered_weight=2000*mult,admitted_weight=(1300+delta)*mult,violations=0))
    return rows,slots


def self_tests():
    passed=[]
    def expect(name, ok):
        check(ok,"Test failed "+name)
        passed.append(name)
    def reject(name, fn):
        try:
            fn()
        except ValueError:
            passed.append(name)
            return
        raise ValueError("Should have rejected "+name)

    s=schedule()
    expect("grid",len(s)==120 and len(check_schedule(s))==220)
    reject("changed_reservation",lambda:check_schedule([dict(s[0],endpoint_seed=5831806)]+s[1:]))
    reject("missing_reservation",lambda:check_schedule(s[:-1]))
    a,b=fixture((lambda i,j:20+i+3*j, lambda i,j:-40-i+j))
    r=analyse(a,b)
    expect("paired_mean",abs(r["H"]["mean"]-1.675)<1e-12 and abs(r["L"]["mean"]+2.475)<1e-12
           and abs(r["D"]["mean"]+4.15)<1e-12)
    expect("paired_variance",abs(r["D"]["sd"]-math.sqrt(35)/10)<1e-12)
    expect("t_interval",abs(r["D"]["upper"]-(-4.15+2.093024054408263*math.sqrt(35/20)/10))<1e-12)
    expect("reversal",r["reversal"] and r["direction"]=="decrease")
    expect("row_order",analyse(list(reversed(a)),b)==r)
    expect("non_reversal",not analyse(*fixture((lambda i,j:70+i,lambda i,j:55-i)))["reversal"])
    expect("opposite_direction",analyse(*fixture((lambda i,j:-i,lambda i,j:i)))["direction"]=="increase")
    expect("zero_variance",analyse(*fixture((lambda i,j:10,lambda i,j:-10)))["direction"]=="inconclusive")
    expect("includes_zero",analyse(*fixture((lambda i,j:2*i-21,lambda i,j:21-2*i)))["direction"]=="inconclusive")
    reject("missing_run",lambda:analyse(a[1:],b))
    reject("duplicate_run",lambda:analyse(a[1:]+[a[1]],b))
    for k,v in (("offered_weight",2001),("nodes",60),("requests",1999),("violations",1),
                ("policy","other"),("topology_seed",99),("endpoint_seed",98),("template_seed",97),
                *((col,"f"*64) for col in COLUMNS)):
        reject(k,lambda:analyse([dict(a[0],**{k:v})]+a[1:],b))
    prior={k:set() for k in COLUMNS}
    prior["template_sha256"].add(a[0]["template_sha256"])
    reject("seen_template",lambda:analyse(a,b,prior))
    reject("repeated_graph",lambda:analyse([dict(z,graph_sha256=a[0]["graph_sha256"])
              if z["pair"]==2 and z["family"]==H else z for z in a],b))
    return passed


def build_package(root):
    # All operations in this function are read-only with respect to the project.
    # No final-data generator, arbitrary-seed override or model fitting command is exposed.
    if str(root) not in sys.path[:1]:
        sys.path.insert(0,str(root))
    from phase5h_stage1 import workflow as v1
    from phase5h_stage1.design import Case
    check(v1.ROOT==root,"Wrong source location")
    config=v1.settings(500,20,3)
    source=config["source"]
    check(sha(canonical(source))==SOURCE,"Frozen checkpoints, dependencies or Stage 1 source changed")
    check(tuple(config["policies"])==POLICIES and tuple(config["families"])==FAMILIES,
          "The simulator does not match the fixed design")
    reserved=schedule()
    seeds=check_schedule(reserved)
    passed=self_tests()
    print(f"STAGE3_DESIGN_OK tests={len(passed)} reserved_seeds={len(seeds)} "
          "pairs=20 streams=60 cohorts=120 planned_runs=480 planned_decisions=960000",flush=True)
    old,excluded=dev_inputs(v1,Case,root/"outputs"/"phase5h")
    print(f"STAGE3_STAGE2_MATCH development_decisions=912000 D={old['development_effect_pp']:+.6f}pp "
          f"planning_half_width={old['planning_half_width_pp']:.4f}pp",flush=True)
    print("Checking the original 60-node pilot with both frozen models and both baselines...",flush=True)
    smoke=dev_smoke(v1,Case)
    print("STAGE3_SMOKE_OK role=DEV_ONLY case=DEV_N60_P01_S0 runs=8 decisions=1920 replay=True",flush=True)

    program=SCRIPT.read_bytes().replace(b"\r\n",b"\n")
    methods=PROTOCOL.encode("utf-8")
    assignments=csv_data(reserved)
    excluded_json=canonical(excluded)
    design=dict(version=VERSION,scope=SCOPE,families=FAMILIES,policies=POLICIES,
                primary="(GNN - MLP)_ladder minus (GNN - MLP)_hierarchical",
                measure="priority weighted admission, percentage points",
                paired_unit="topology pair with three dedicated matched streams",
                critical_t_df19=TCRIT[20],confidence=0.95,secondary="descriptive",
                directional_rule="upper95(D) < 0",
                reversal_rule="upper95(D) < 0 and lower95(H) > 0 and upper95(L) < 0",
                zero_variance="no directional conclusion for a zero-variance contrast",
                planned_precision_pp=0.50,sd_multiplier=1.25,model_updates=False,
                schedule_sha256=sha(assignments),methods_sha256=sha(methods),
                prior_5h_500_exclusion_sha256=sha(excluded_json),
                development_reference=REFERENCE,stage3_script_sha256=sha(program),sources=source)
    protocol_id=sha(canonical(design))
    audit=dict(version=VERSION,protocol_sha256=protocol_id,environment=config["software"],
               stage2=old,pilot=smoke,passed_tests=passed,
               reserved_numbers_only=True,new_evaluation_graphs_generated=0,
               new_evaluation_templates_generated=0,new_evaluation_decisions=0)
    package={"PROTOCOL.md":methods,"design.json":canonical(design),
             "reserved_seeds.csv":assignments,"excluded_5h_500_inputs.json":excluded_json,
             "validation.json":canonical(audit),"phase5h_stage3_source.txt":program}
    manifest=dict(version=VERSION,protocol_sha256=protocol_id,files={k:sha(v) for k,v in package.items()})
    package["manifest.json"]=canonical(manifest)
    return package,protocol_id,v1.write_once


def expected_lock(package,protocol_id,time_text):
    check(isinstance(time_text,str) and time_text.endswith("+00:00"),"Missing UTC lock time")
    datetime.fromisoformat(time_text)
    return canonical(dict(version=VERSION,status="PROTOCOL_LOCKED",locked_at_utc=time_text,
           protocol_sha256=protocol_id,manifest_sha256=sha(package["manifest.json"]),
           new_evaluation_generated=False,execution_authorised=False,
           scope="Internal design commitment only. No supervisor sign-off or external registration."))


def process(folder,mode,package,protocol_id,write_once):
    check(mode in ("prepare","lock","verify"),"Unknown mode")
    check(folder.resolve()==folder and not folder.is_symlink(),"Unexpected redirected protocol folder")
    lock=folder/"PROTOCOL_LOCK.json"
    for p in (lock,*(folder/n for n in package)):
        check(not p.is_symlink(),"Linked protocol file "+p.name)
    if mode=="prepare" and not lock.exists():
        folder.mkdir(parents=True,exist_ok=True)
        for k,b in package.items():
            f=folder/k
            check(not f.exists() or f.read_bytes()==b,"Existing file differs. Preserve "+str(f))
        for k,b in package.items():
            write_once(folder/k,b)
    for k,b in package.items():
        p=folder/k
        check(p.is_file() and p.read_bytes()==b,"Missing or changed protocol component "+str(p))
    print("PROTOCOL_SHA256="+protocol_id,flush=True)
    if mode=="lock" and not lock.exists():
        stamp=datetime.now(timezone.utc).isoformat(timespec="seconds")
        write_once(lock,expected_lock(package,protocol_id,stamp))
    if lock.exists():
        raw=lock.read_bytes()
        stamp=json.loads(raw)["locked_at_utc"]
        check(raw==expected_lock(package,protocol_id,stamp),"Changed protocol lock")
        print("LOCK_SHA256="+sha(raw),flush=True)
        print("PHASE5H_STAGE3_VERIFY_OK locked=True heldout_generated=False heldout_decisions=0")
        if mode=="lock":
            print("PHASE5H_STAGE3_LOCK_OK protocol_only=True")
    else:
        check(mode=="prepare","Missing protocol lock. Review PROTOCOL.md before using lock.")
        print("PHASE5H_STAGE3_PREPARED locked=False heldout_generated=False heldout_decisions=0")
        print("Review",folder/"PROTOCOL.md")
    print("Stage 3 records:",folder)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command",choices=("prepare","lock","verify"),nargs="?",default="prepare",
                        help="Default prepares and validates a draft. Lock only after review.")
    parser.add_argument("--project",type=Path,help="Path to the MPLS-AI project (default current directory)")
    args=parser.parse_args()
    check(sys.version_info>=(3,11),"Use Python 3.11 or newer in the Stage 2 environment")
    root=(args.project or Path.cwd()).expanduser().resolve()
    check((root/"phase5h_stage1"/"workflow.py").is_file(),"Run from your existing MPLS-AI project root")
    folder=root/"outputs"/"phase5h"/"stage3_protocol"
    check((folder.parent/"stage2_dev_500"/"completion.json").is_file(),
          "Local Stage 2 evidence is missing. Check the project location.")
    if args.command!="prepare":
        check((folder/"manifest.json").is_file(),"Run prepare first. No protocol was locked.")
    if args.command=="verify":
        check((folder/"PROTOCOL_LOCK.json").is_file(),"The protocol has not been locked yet.")
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="1"
    print("Phase 5H Stage 3 |",args.command,"| development checks only",flush=True)
    package,protocol_id,writer=build_package(root)
    process(folder,args.command,package,protocol_id,writer)


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,TypeError,KeyError,ImportError,RuntimeError,AssertionError,EOFError) as err:
        sys.exit(f"PHASE5H_STAGE3_STOP {err}")
