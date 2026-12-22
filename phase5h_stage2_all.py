#Run all five Phase 5H Stage 2 Python tools from an existing Stage 1 project.

#From the MPLS-AI root, use PowerShell: python -B "$HOME\Downloads\phase5h_stage2_all.py" --workers 2

#Requires the working Stage 1 environment, its 500-node pilot, the frozen models and pytest.
#Default: preflight, tests, run/resume with replay (or verify if complete),
#score audit, graph context, precision estimates and decision fingerprint check.
#--verify-only never starts or resumes the simulations.
#--status just prints progress. --replay repeats a completed local replay.
#The five readable tool sources are embedded verbatim at the end of this file.

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REFERENCE = "b5ddd5fa6b5ef98a1befec677c7485384dff12791be4400710d950b75410b230"
ENTRY = "run_phase5h_stage2.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_csv(data, expected_rows, field):
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    require(len(rows) == expected_rows and all(row.get(field) for row in rows),
            "Unexpected supplementary output for " + field)


def save_new(folder, extras):
    # Existing supplementary files must either agree byte-for-byte or be preserved.
    for name, data in extras.items():
        p = folder / name
        require(not p.is_symlink() and (not p.exists() or (p.is_file() and p.read_bytes() == data)),
                f"Different file already exists at {p}. Preserve it before continuing.")
    for name, data in extras.items():
        p = folder / name
        if not p.exists():
            with p.open("xb") as out:
                out.write(data)
        require(p.read_bytes() == data, "Saved file did not match " + name)
        print("Verified", p, flush=True)


def run_all(opts, root, tools, stage):
    def call(*args, capture=False, tests=False):
        env = os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        if tests:
            env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
            env.pop("PYTEST_ADDOPTS", None)
        cmd = [sys.executable, "-B", "-u", *map(str, args)]
        result = subprocess.run(cmd, check=True, cwd=root, env=env,
                                stdout=subprocess.PIPE if capture else None)
        return result.stdout

    for name, (digest, source) in SOURCES.items():
        data = source.encode("utf-8")
        require(hashlib.sha256(data).hexdigest() == digest, "Changed embedded source " + name)
        (tools / name).write_bytes(data)

    runner = tools / ENTRY
    if opts.status:
        call(runner, "--status")
        return 0
    receipt = stage / "completion.json"
    was_complete = receipt.is_file()
    if opts.verify_only or opts.replay:
        require(was_complete, "No completed local Stage 2. Run without --verify-only or --replay to start or resume.")

    print("[1/5] Preflight and tests", flush=True)
    call(runner, "--preflight")
    pilot_test = root / "tests" / "test_phase5h_stage1.py"
    tests = [tools / "test_phase5h_stage2.py"]
    if pilot_test.is_file():
        tests.append(pilot_test)
    call("-m", "pytest", "-q", "-p", "no:cacheprovider", *tests, tests=True)

    if opts.replay:
        print("[2/5] Repeating candidate replay on existing local results", flush=True)
        call(runner, "--replay", "--workers", opts.workers)
    elif was_complete:
        print("[2/5] Verifying completed local results without repeating the simulation", flush=True)
        call(runner, "--verify")
    else:
        print("[2/5] Starting or resuming Stage 2 and its full candidate replay", flush=True)
        call(runner, "--workers", opts.workers)
        print("Checking the saved reports", flush=True)
        call(runner, "--verify")

    original = receipt.read_bytes()
    record = json.loads(original)
    require(record["stage"] == "PHASE5H_STAGE2_DEV_500_V1" and
            record["role"] == "DEVELOPMENT_ONLY" and record["policy_runs"] == 456 and
            record["decisions"] == 912000 and record["replayed_streams"] == 57 and
            record["violations"] == 0 and not record["model_updates"] and
            not record["final_data_accessed"], "Invalid Stage 2 completion record")
    print("[3/5] Checking all scores separately from the simulator", flush=True)
    call(tools / "check_stage2_scores.py", stage)
    print("[4/5] Measuring network structures and endpoint distances", flush=True)
    context = tools / "context"
    call(tools / "topology_context.py", stage, context)
    structures = (context / "topology_structure.csv").read_bytes()
    hops = (context / "endpoint_hops.csv").read_bytes()
    check_csv(structures, 38, "graph_sha256")
    check_csv(hops, 152, "mean_min_hops")
    print("[5/5] Calculating illustrative precision scenarios", flush=True)
    data = call(tools / "precision_supplement.py", stage / "comparisons.csv", capture=True)
    precision = data.replace(b"\r\n", b"\n")
    check_csv(precision, 9, "t_pairs")
    require(original == receipt.read_bytes(), "The completion file changed during analysis")
    save_new(stage.parent, {
        "stage2_topology_structure.csv": structures,
        "stage2_endpoint_hops.csv": hops,
        "stage2_t_precision.csv": precision,
    })
    print("Main results:", stage, flush=True)
    actual = record["discrete_results_sha256"]
    if actual != REFERENCE:
        print("PHASE5H_STAGE2_REFERENCE_DIFFERENCE", flush=True)
        print("Local checks passed, but the decisions differ from the Linux reference.")
        print("Keep your results and inspect decision_checksums.csv before drawing conclusions.")
        print("Local   ", actual)
        print("Expected", REFERENCE)
        return 2
    print("PHASE5H_STAGE2_REFERENCE_MATCH decisions=912000", flush=True)
    print("PHASE5H_STAGE2_ALL_TOOLS_OK tools=5 runs=456 decisions=912000 violations=0", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2, choices=range(1,10),
                        help="CPU processes for the simulation and replay (default 2)")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="MPLS-AI root (default current directory)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--status", action="store_true", help="Count local result files only")
    actions.add_argument("--verify-only", action="store_true", help="Require a complete local run and check it")
    actions.add_argument("--replay", action="store_true", help="Repeat the full candidate replay for a completed run")
    opts = parser.parse_args()
    require(sys.version_info >= (3,11), "Use Python 3.11 or newer in the working Stage 1 environment")
    root = opts.project.expanduser().resolve()
    require((root / "phase5h_stage1" / "workflow.py").is_file() and
            (root / "run_phase5h_stage1.py").is_file(),
            "Start PowerShell in your MPLS-AI root, where run_phase5h_stage1.py is located.")
    stage = root / "outputs" / "phase5h" / "stage2_dev_500"
    print("Project:", root, flush=True)
    print("Python:", sys.executable, flush=True)
    with tempfile.TemporaryDirectory(prefix="phase5h_tools_") as folder:
        return run_all(opts, root, Path(folder), stage)


# Each script below is copied byte-for-byte from the Phase 5H Stage 2 evidence tools.
SOURCES = {
    "check_stage2_scores.py": ("366153d71e0372cb1e12dc531dcb0995208e3cbabb6b831b988cdc73efe2baee", r'''"""Recompute the Stage 2 scores directly from every archived decision.
Usage: python check_stage2_scores.py Phase5H_Stage2_Evidence.zip
Also accepts the local stage2_dev_500 directory. Python 3.11+ standard library.
This implementation does not import the simulator or the reporting code.
It checks saved decisions. The separate replay checks route feasibility.
"""
from collections import Counter, defaultdict
from csv import DictReader
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile
from math import sqrt, isclose
import gzip
import json
import sys

H,L='hierarchical','ladder'
G,M,O,R='gnn_PPO','mlp_PPO','scenario_minimax','greedy'
families=(H,L)
policies=(G,M,O,R)
indices=range(2,21)
classes={'signalling_control':5,'operational_voice':5,'level_crossing':5,
         'ocs_control':3,'cctv_video':2,'passenger_information':1}


def require(ok,where):
    if not ok:
        raise ValueError('Check failed at '+str(where))


def close(a,b,where):
    require(isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(where,a,b))


def sha(b):
    return sha256(b).hexdigest()


def js(d):
    return json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def critical():
    # For 18 degrees of freedom the t density becomes proportional to
    # (1 - y**2)**8 under y = t / sqrt(18 + t**2). Integrate by recurrence.
    def area(x):
        val=x
        for k in range(1,9):
            val=(x*(1-x*x)**k + 2*k*val)/(2*k+1)
        return val
    a,b=0.,5.
    for _ in range(60):
        t=(a+b)*.5
        if area(t/sqrt(18+t*t))/area(1.) < .95:
            a=t
        else:
            b=t
    return (a+b)*.5


def audit(read):
    def table(name):
        return list(DictReader(StringIO(read(name+'.csv').decode())))
    plan=json.loads(read('plan.json'))
    done=json.loads(read('completion.json'))
    sig=sha(js(plan))
    require(sig==done['plan_sha256'] and done['script_sha256'] and plan['pair_ids']==list(indices),'plan')
    require(plan['role']==done['role']=='DEVELOPMENT_ONLY' and not plan['pilot_pooled'] and
            not done['model_updates'] and not done['final_data_accessed'],'scope')
    require((plan['nodes'],plan['streams'],plan['headroom_percent'],plan['k'],
             plan['max_working_paths'],plan['mode'])==(500,3,10,6,40,'dynamic'),'settings')
    require(len(done['files_sha256'])==16,'table count')
    for file,h in done['files_sha256'].items():
        require(file.endswith('.csv') and Path(file).name==file and '/' not in file and '\\' not in file,'file name')
        require(sha(read(file))==h,file)
    raw_runs=table('policy_runs')
    key=lambda r:(int(r['pair']),int(r['stream']),r['family'],r['policy'])
    runs={key(r):r for r in raw_runs}
    require(len(runs)==len(raw_runs)==456,'run count')
    streams={r['case']:r for r in table('stream_checksums')}
    require(len(streams)==done['replayed_streams']==57,'stream count')
    total=0
    scores=defaultdict(list)
    ctr=Counter()
    contrib=defaultdict(list)
    decisions=[]
    graphs={}
    templates=set()
    demands=set()
    for i in indices:
        for j in range(3):
            block=300+i
            name=f'DEV_N500_P{i:02d}_S{j}'
            raw=read('pairs/'+name+'.json.gz')
            replay=read('replay/'+name+'.json')
            require(sha(raw)==streams[name]['pair_sha256'] and sha(replay)==streams[name]['replay_sha256'],name)
            require(json.loads(replay)==dict(case=name,plan_sha256=sig,pair_sha256=sha(raw),
                     all_candidates_replayed=True,decisions=16000,violations=0),name)
            doc=json.loads(gzip.decompress(raw))
            b=doc['body']
            require(doc['signature']==sig and doc['body_digest']==sha(js(b)),name)
            offers=b['offers']
            require(b['case']==dict(nodes=500,pair=i,stream=j) and set(b['families'])==set(families),name)
            require(len(offers)==2000 and all(o['arrival']==k and o['request_id']==f'H{k+1:05d}' and
                    o['priority_weight']==classes[o['service_class']] for k,o in enumerate(offers)),name)
            w=sum(classes[o['service_class']] for o in offers)
            template=sha(js(offers))
            templates.add(template)
            for fi,f in enumerate(families):
                z=b['families'][f]
                meta=z['inputs']
                require((meta['topology_seed'],meta['template_seed'],meta['endpoint_seed'])==
                        (5810000+3*block+fi,5820000+3*block+j,5830000+6*block+2*j+fi),name)
                require(meta['template_sha256']==template and set(z['policies'])==set(policies),name)
                require(meta['graph_sha256']==graphs.setdefault((i,f),meta['graph_sha256']),name)
                demand=[{**{k:v for k,v in x.items() if k!='role'},'source':a,'destination':d}
                        for x,(a,d) in zip(offers,z['endpoints'],strict=True)]
                require(sha(js(demand))==meta['request_sha256'],name)
                demands.add(meta['request_sha256'])
                for p in policies:
                    k=(i,j,f,p)
                    run=runs[k]
                    saved=z['policies'][p]
                    require(saved['input_digest']==sha(js(meta)),k)
                    tr=saved['trace']
                    require(len(tr)==2000,k)
                    accepted=Counter()
                    sums=Counter()
                    serial=[]
                    for q,(o,x,number) in enumerate(zip(offers,tr,z['counts'],strict=True)):
                        require(x['request_id']==o['request_id'] and x['weight']==classes[o['service_class']] and
                                x['service']==o['service_class'] and x['request_index']==q and
                                x['structural_candidates']==number and 0<=x['feasible_candidates']<=number<=6 and
                                x['admitted']==int(x['feasible_candidates']>0),k)
                        svc=o['service_class']
                        sums[svc]+=1
                        accepted[svc]+=x['admitted']
                        serial.append([x['request_id'],x['admitted'],x['chosen_index'],x['chosen_candidate_id'],
                                       x['feasible_candidates'],x['greedy_index'],x['overridden'],x['state_digest']])
                    total+=len(tr)
                    n=sum(accepted.values())
                    a=sum(v*classes[t] for t,v in accepted.items())
                    require((int(run['admitted']),int(run['admitted_weight']),int(run['offered_weight']),
                             int(run['violations']))==(n,a,w,0),k)
                    require(saved['oracle']['accepted']==n and saved['oracle']['exact_trajectory_peak_scenario_utilization']<=1,k)
                    require(sha(js(serial))==run['decision_sha256'],k)
                    close(run['weighted_admission'],a/w,k)
                    scores[i,f,p].append(Fraction(a*100,w))
                    for svc in classes:
                        ctr[f,p,svc,'offered']+=sums[svc]
                        ctr[f,p,svc,'admitted']+=accepted[svc]
                        contrib[f,p,svc].append(100*accepted[svc]*classes[svc]/w)
                    decisions.append(dict(pair=i,stream=j,family=f,policy=p,graph_sha256=meta['graph_sha256'],
                        template_sha256=template,request_sha256=meta['request_sha256'],
                        candidates_sha256=meta['candidates_sha256'],decision_sha256=sha(js(serial)),
                        oracle_sha256=saved['oracle']['oracle_sha256'],admitted=n,admitted_weight=a,offered_weight=w))
    require(total==done['decisions']==912000 and done['violations']==0,'total')
    require((len(set(graphs.values())),len(templates),len(demands))==(38,57,114),'unique inputs')
    require(sha(js(decisions))==done['discrete_results_sha256'],'discrete results')
    print('PASS 38 graphs, 57 templates, 114 cohorts, 456 runs, 912000 decisions, 57 linked replay receipts')
    require(all(len(s)==3 for s in scores.values()) and len(scores)==152,'pair units')
    av={k:mean(s) for k,s in scores.items()}
    for r in table('pair_policy_scores'):
        close(r['weighted_pct'],av[int(r['pair']),r['family'],r['policy']],'pair mean')
    for r in table('policy_summary'):
        close(r['mean'],mean(av[i,r['family'],r['policy']] for i in indices),'policy mean')
    service_rows=[r for r in table('subgroup_rates') if r['dimension']=='service']
    require(len(service_rows)==48,'services')
    for r in service_rows:
        f,p,svc=r['family'],r['policy'],r['value']
        n,a=ctr[f,p,svc,'offered'],ctr[f,p,svc,'admitted']
        require((int(r['offered']),int(r['admitted']))==(n,a),svc)
        close(r['pooled_within_group_pct'],100*a/n,svc)
        close(r['contribution_to_weighted_score_pp'],mean(contrib[f,p,svc]),svc)
    results=table('comparisons')
    require(len(results)==18 and len({(r['first'],r['second'],r['contrast']) for r in results})==18,'comparisons')
    tc=critical()
    for r in results:
        a,b,scope=r['first'],r['second'],r['contrast']
        diffs=[]
        for i in indices:
            h,l=[av[i,f,a]-av[i,f,b] for f in families]
            diffs.append({H:h,L:l,'ladder_minus_hierarchical':l-h}[scope])
        m=float(mean(diffs))
        sd=stdev(diffs)
        half=tc*sd/sqrt(19)
        for label,target in [('mean',m),('sd',sd),('lower_95',m-half),('upper_95',m+half)]:
            close(r[label],target,(a,b,scope,label))
        require((int(r['positive']),int(r['zero']),int(r['negative']))==
                (sum(v>0 for v in diffs),diffs.count(0),sum(v<0 for v in diffs)),scope)
        if (a,b)==(G,M):
            print(f'{scope:26} {m:+.6f} pp  [{m-half:+.6f}, {m+half:+.6f}]')
    print('PASS 152 pair-policy means, 48 service rows and all 18 paired comparisons including intervals and signs')
    print('DISCRETE_RESULTS_SHA256='+done['discrete_results_sha256'])
    print('PHASE5H_STAGE2_SCORE_AUDIT_OK')


if __name__=='__main__':
    if len(sys.argv)!=2:
        sys.exit(__doc__)
    source=Path(sys.argv[1])
    if source.is_dir():
        audit(lambda name:(source/name).read_bytes())
    else:
        with ZipFile(source) as archive:
            require(len(set(archive.namelist()))==len(archive.namelist()),'duplicate ZIP members')
            audit(lambda name:archive.read('stage2_dev_500/'+name))
'''),
    "precision_supplement.py": ("a45023a8bdd055d2f906dc3a5efa49d9b38d73404211c295e45a05db3fba6b5f", r'''"""Optional small-sample supplement using the standard library only.
Run with the path to comparisons.csv. CSV output goes to the console.
Assumed SD is fixed. Width is a planning approximation and cannot be guaranteed.
"""
import csv
import math
import sys
from functools import lru_cache


@lru_cache(None)
def t_critical(df):
    # For T with df degrees of freedom, theta=atan(T/sqrt(df)) has density
    # proportional to cos(theta)**(df-1). Integrate by the power reduction recurrence.
    def area(x):
        power=df-1
        sn,cs=math.sin(x),math.cos(x)
        val=sn if power%2 else x
        for k in range(2+power%2,power+1,2):
            val=(sn*cs**(k-1)+(k-1)*val)/k
        return val
    a,b=0.0,math.pi/2
    target=.95*area(b)
    for _ in range(65):
        m=(a+b)/2
        if area(m)<target:
            a=m
        else:
            b=m
    return math.tan((a+b)/2)*math.sqrt(df)


def table(sd):
    for mult in (1,1.25,1.50):
        assumed=sd*mult
        def halfwidth(n):
            return t_critical(n-1)*assumed/math.sqrt(n)
        for goal in (.25,.5,1.):
            n=next(n for n in range(2,1001) if halfwidth(n)<=goal)
            yield dict(sd_multiplier=mult,target_pp=goal,assumed_sd_pp=assumed,
                       normal_pairs=max(2,math.ceil((1.959963984540054*assumed/goal)**2)),
                       t_pairs=n,approx_t_halfwidth_pp=halfwidth(n),
                       approx_t_halfwidth_at_20_pairs_pp=halfwidth(20),graphs=2*n,
                       policy_runs=24*n,decisions=48000*n)


if __name__=='__main__':
    with open(sys.argv[1],newline='',encoding='utf-8') as f:
        primary,=[r for r in csv.DictReader(f) if (r['first'],r['second'],r['contrast'])==
                  ('gnn_PPO','mlp_PPO','ladder_minus_hierarchical')]
    data=list(table(float(primary['sd'])))
    out=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(data)
'''),
    "run_phase5h_stage2.py": ("bf787e221bc8d57c26feb4006d937ae0f2dc43fe3e1ce3a56b3fcab610d10c7b", r'''"""Phase 5H Stage 2. Matched development extension. Place beside the Stage 1
launcher or run by absolute path from the project root. No training, final
datasets, third-family scores, installations or edits to previous stages.
Python 3.11+. Run 'python run_phase5h_stage2.py --help' for instructions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import csv
import gzip
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics as st
import sys
import time

SCRIPT = Path(__file__).resolve()
BASE = SCRIPT.parent if (SCRIPT.parent / "phase5h_stage1").is_dir() else Path.cwd().resolve()
if not (BASE / "phase5h_stage1").is_dir():
    sys.exit("Run from the MPLS-AI project root with the original Stage 1 add-on installed.")
sys.path.insert(0, str(BASE))
from phase5h_stage1 import workflow as v1
from phase5h_stage1.design import (Case, FAMILIES, POLICIES, canonical, check, digest, schedule)
from phase5h_stage1.evaluate import inspect

VERSION = "PHASE5H_STAGE2_DEV_500_V1"
EXPECTED_V1 = "b1eb11fcf26ac32d914affe802c2526067e09188707336334cb1de3d8cceabeb"
PAIR_IDS = tuple(range(2, 21))
CASES = tuple(Case(500, i, s) for i in PAIR_IDS for s in range(3))
HOME = BASE / "outputs" / "phase5h"
PILOT = HOME / "stage1_dev_500"
DEST = HOME / "stage2_dev_500"
STATS = {
    "primary_development_contrast_pp": "(GNN-MLP)_ladder minus (GNN-MLP)_hierarchical",
    "metric": "100 * admitted_priority_weight / offered_priority_weight",
    "unit": "one matched topology pair, mean over three dedicated streams, equal pair weights",
    "interval": "descriptive two-sided 95% Student t interval across 19 pair means, df 18",
    "planning": "sensitivity of approximate independent pair counts to precision targets of 0.25, 0.50 and 1.00 pp",
    "descriptive": ["family scores", "reference contrasts and win/tie/loss",
                    "within-service rates and contributions", "candidate availability and overrides",
                    "runtime", "leave-one-pair-out sensitivity", "single-fault oracle checks"],
    "exclusions": "pair 0 preflight, pair 1 pilot, all other sizes and all held-out sets",
    "status": "exploratory development only, no tuning, training, selection or confirmatory inference",
}
def filehash(path):
    return sha256(path.read_bytes()).hexdigest()


def engine_hash():
    data = SCRIPT.read_bytes().replace(b"\r\n", b"\n")
    return sha256(data.split(b"\n# ANALYSIS SECTION\n", 1)[0]).hexdigest()


def make_plan():
    check(v1.ROOT == BASE, "Wrong Stage 1 module location")
    base = v1.settings(500, 20, 3)
    check(digest(base["source"]) == EXPECTED_V1, "Stage 1 code, dependencies or freeze changed")
    check(tuple(schedule(500, 20, 3)[3:]) == CASES, "Development schedule changed")
    check((len(CASES), len({c.traffic_seed for c in CASES}),
           len({c.topology_seed(f) for c in CASES for f in FAMILIES}),
           len({c.endpoint_seed(f) for c in CASES for f in FAMILIES})) == (57,57,38,114),
          "Unexpected seed reuse")
    legacy = {s for c in (Case(500, i, j) for i in (0, 1) for j in range(3))
              for s in [c.traffic_seed, *(c.topology_seed(f) for f in FAMILIES),
                        *(c.endpoint_seed(f) for f in FAMILIES)]}
    seeds = {s for c in CASES for s in [c.traffic_seed, *(c.topology_seed(f) for f in FAMILIES),
                                       *(c.endpoint_seed(f) for f in FAMILIES)]}
    check(len(seeds) == 209 and seeds.isdisjoint(legacy), "Seed collision")
    base.update(version=VERSION, pairs=19, pair_ids=list(PAIR_IDS), cases=[c.key for c in CASES],
                analysis=STATS, engine_sha256=engine_hash(), pilot_pooled=False,
                expected={"cohorts":114,"runs":456,"decisions":912000,"unique_offers":114000})
    return base


def read_plan(dest, resume=False):
    plan = json.loads((dest / "plan.json").read_bytes())
    wanted = make_plan()
    if not resume:
        wanted["software"] = plan["software"]
    check(plan == wanted and (dest / "plan.json").read_bytes() == canonical(plan),
          "Plan, code or environment mismatch. Preserve the existing output.")
    return plan


def check_pilot():
    rec = v1.verify(PILOT)
    info = json.loads((PILOT / "plan.json").read_bytes())
    check((info["nodes"],info["pairs"],info["streams"],rec["decisions"],rec["violations"]) ==
          (500,1,3,48000,0), "Expected the original completed 500-node pilot")
    check(set(info["cases"]).isdisjoint(c.key for c in CASES), "Pilot overlap")
    print("STAGE1_INTACT 500 nodes | pilot excluded | 19 new development pairs", flush=True)


def seed_table():
    return [dict(case=c.key,**asdict(c),family=f,topology_seed=c.topology_seed(f),
                 template_seed=c.traffic_seed,endpoint_seed=c.endpoint_seed(f))
            for c in CASES for f in FAMILIES]


def run_pool(fn, jobs, workers):
    if not jobs:
        return
    if workers == 1:
        for j in jobs:
            fn(j)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(fn, j) for j in jobs]
            try:
                for fut in as_completed(futures):
                    fut.result()
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise


def check_folder(dest):
    check(dest.resolve() == dest and dest != PILOT, "Use a separate, unlinked Stage 2 output folder")
    for d in (dest / "pairs", dest / "replay"):
        check(d.resolve() == d, "Unexpected linked subfolder")


def launch(workers):
    check_pilot()
    dest = DEST
    check_folder(dest)
    config = make_plan()
    if dest.exists():
        already_complete = (dest / "completion.json").exists()
        config = read_plan(dest, resume=not already_complete)
        if already_complete:
            print("Completed evidence found. Rechecking it in place.", flush=True)
            return
    else:
        dest.mkdir(parents=True, exist_ok=False)
        v1.write_once(dest / "plan.json", canonical(config))
    v1.write_once(dest / "seeds.csv", v1.csv_bytes(seed_table()))
    (dest / "pairs").mkdir(exist_ok=True)
    check(set((dest / "pairs").glob("*.json.gz")) <= {v1.case_file(dest,c) for c in CASES},
          "Unexpected case files in Stage 2")
    sig = digest(config)
    jobs = []
    for c in CASES:
        path = v1.case_file(dest, c)
        if path.exists():
            inspect(c, v1.unpack(path, sig))
        else:
            jobs.append((dest,c,sig))
    print(f"PHASE5H_STAGE2_DEV plan={sig} pending={len(jobs)}/57 workers={workers}", flush=True)
    run_pool(v1._job, jobs, workers)
    check(read_plan(dest, resume=True) == config, "Plan changed during the pilot")
    check(len(list((dest / "pairs").glob("*.json.gz"))) == 57, "Incomplete expansion")


def replay_case(job):
    dest,c,sig = job
    path = v1.case_file(dest,c)
    original = filehash(path)
    body = v1.unpack(path,sig)
    rows, _ = inspect(c,body,replay=True)
    check(len(rows)==8 and sum(r["requests"] for r in rows)==16000 and
          not any(r["violations"] for r in rows), "Replay failed")
    check(filehash(path)==original, "Pair file changed during replay")
    v1.write_once(dest/"replay"/(c.key+".json"), canonical(replay_record(c,sig,original)))
    print("REPLAY_OK",c.key,"decisions=16000",flush=True)


def replay_record(c,sig,h):
    return {"case":c.key,"plan_sha256":sig,"pair_sha256":h,"decisions":16000,
            "all_candidates_replayed":True,"violations":0}


def replay_all(dest,workers,force=False):
    check_folder(dest)
    sig = digest(read_plan(dest))
    (dest/"replay").mkdir(exist_ok=True)
    jobs=[]
    for c in CASES:
        path=v1.case_file(dest,c)
        check(path.is_file(), "Missing development stream " + c.key)
        receipt=dest/"replay"/(c.key+".json")
        if receipt.exists():
            check(receipt.read_bytes()==canonical(replay_record(c,sig,filehash(path))),
                  "Stale replay receipt " + c.key)
        if force or not receipt.exists():
            jobs.append((dest,c,sig))
    print(f"Candidate replay pending={len(jobs)}/57", flush=True)
    run_pool(replay_case,jobs,workers)
    print("PHASE5H_STAGE2_REPLAY_OK streams=57 decisions=912000",flush=True)

# ANALYSIS SECTION
# Everything below summarises existing decisions. The plan binds the execution
# code separately. The final completion file also binds this entire script.
from fractions import Fraction
from zipfile import ZipFile
from phase5f.traffic import CLASSES
from phase5h_stage1.design import ROLES

GNN, MLP, OPT, GREEDY = POLICIES
H, L = FAMILIES
T18 = 2.10092204024096
KEY = "ladder_minus_hierarchical_gnn_mlp_pp"
COMPS = ((GNN, MLP), (GNN, OPT), (GNN, GREEDY),
         (MLP, OPT), (MLP, GREEDY), (OPT, GREEDY))
GROUP = {"service":"service_class", "role":"role", "bandwidth":"bandwidth_mbps"}
GROUP_VALUES = {"service":tuple(CLASSES), "role":tuple(ROLES),
                "bandwidth":tuple(sorted({bw for _,_,bws in CLASSES.values() for bw in bws}))}


GROUP_VALUES["service_role"]=tuple(c+"|"+r for c in CLASSES for r in ROLES)
GROUP_VALUES["service_bandwidth"]=tuple(c+"|"+str(b) for c,(_,_,v) in CLASSES.items() for b in v)


def summary(values):
    xs=list(map(float,values))
    check(len(xs)==19 and all(map(math.isfinite,xs)), "Expected 19 finite pair values")
    m=st.mean(xs)
    s=st.stdev(xs)
    half=T18*s/math.sqrt(len(xs))
    return dict(pairs=len(xs),mean=m,sd=s,median=st.median(xs),minimum=min(xs),maximum=max(xs),
                lower_95=m-half,upper_95=m+half)


def wins(values):
    return dict(positive=sum(x>0 for x in values),zero=sum(x==0 for x in values),
                negative=sum(x<0 for x in values))


def trace_id(trace):
    # The identifier covers discrete choices, feasibility counts and reservations.
    # Inference timings and probability formatting are deliberately excluded.
    return digest([[x[k] for k in ("request_id","admitted","chosen_index","chosen_candidate_id",
                                   "feasible_candidates","greedy_index","overridden","state_digest")]
                   for x in trace])


def inspect_more(c, body, rows):
    """Provide interpretable outcomes for each stream. No rescoring or policy changes."""
    subgroups=[]
    disagreements=[]
    for f in FAMILIES:
        item=body["families"][f]
        offered=body["offers"]
        traces={p:item["policies"][p]["trace"] for p in POLICIES}
        amounts=Counter()
        totals=Counter()
        accepted={p:Counter() for p in POLICIES}
        delivered={p:Counter() for p in POLICIES}
        total_weight=sum(t["priority_weight"] for t in offered)
        for i,o in enumerate(offered):
            w=o["priority_weight"]
            labels=[(dim,o[col]) for dim,col in GROUP.items()]
            labels.extend((("service_role",o["service_class"]+"|"+o["role"]),
                           ("service_bandwidth",o["service_class"]+"|"+str(o["bandwidth_mbps"]))))
            for k in labels:
                amounts[k]+=1
                totals[k]+=w
            for p in POLICIES:
                if traces[p][i]["admitted"]:
                    for k in labels:
                        accepted[p][k]+=1
                        delivered[p][k]+=w
        for p,trace in traces.items():
            r=next(x for x in rows if x["policy"]==p and x["family"]==f)
            r.update(decision_sha256=trace_id(trace),
                     no_structural_pair=sum(n==0 for n in item["counts"]),
                     feasible_one=sum(t["feasible_candidates"]==1 for t in trace),
                     structural_candidates=sum(item["counts"]),
                     feasible_candidates=sum(t["feasible_candidates"] for t in trace))
            r["no_feasible_despite_candidates"]=r["rejected"]-r["no_structural_pair"]
            check(r["feasible_one"]+r["discretionary"]==r["admitted"] and
                  r["no_feasible_despite_candidates"]>=0 and 0<=r["overrides"]<=r["discretionary"],
                  "Candidate accounting failed")
            check(all(math.isfinite(r[k]) and r[k]>=0 for k in
                      ("generation_seconds_shared","oracle_seconds","policy_seconds")),
                  "Invalid timing")
            for dim,labels in GROUP_VALUES.items():
                check(sum(delivered[p][dim,x] for x in labels)==r["admitted_weight"],
                      "Group weight discrepancy")
                for x in labels:
                    k=(dim,x)
                    subgroups.append(dict(pair=c.pair,stream=c.stream,family=f,policy=p,dimension=dim,
                             value=x,offered=amounts[k],admitted=accepted[p][k],offered_weight=totals[k],
                             admitted_weight=delivered[p][k],total_offered_weight=total_weight))
        for a,b in COMPS:
            t=Counter()
            for u,v in zip(traces[a],traces[b],strict=True):
                if u["admitted"] and v["admitted"]:
                    t["same_route" if u["chosen_candidate_id"]==v["chosen_candidate_id"]
                      else "different_route"]+=1
                elif u["admitted"]:
                    t["a_only"]+=1
                elif v["admitted"]:
                    t["b_only"]+=1
                else:
                    t["both_reject"]+=1
            check(sum(t.values())==c.count,"Incomplete action comparison")
            disagreements.append(dict(pair=c.pair,stream=c.stream,family=f,first=a,second=b,
                    same_route=t["same_route"],different_route=t["different_route"],
                    first_only=t["a_only"],second_only=t["b_only"],both_reject=t["both_reject"]))
    return subgroups,disagreements


def pair_tables(rows):
    contrasts=v1.contrasts(rows,CASES)
    by={(r["pair"],r["stream"],r["family"],r["policy"]):r for r in rows}
    pairs=[]
    for i in PAIR_IDS:
        for f in FAMILIES:
            for p in POLICIES:
                rr=[by[i,j,f,p] for j in range(3)]
                mean_score=st.mean(Fraction(100*r["admitted_weight"],r["offered_weight"]) for r in rr)
                pairs.append(dict(pair=i,family=f,policy=p,streams=3,
                     weighted_pct=float(mean_score),
                     ordinary_pct=st.mean(100*r["ordinary_admission"] for r in rr),
                     admitted=sum(r["admitted"] for r in rr),
                     overrides=sum(r["overrides"] for r in rr),
                     graph_sha256=rr[0]["graph_sha256"]))
    scores={(i,f,p):sum((Fraction(100*r["admitted_weight"],r["offered_weight"])
                          for r in (by[i,j,f,p] for j in range(3))),Fraction())/3
            for i in PAIR_IDS for f in FAMILIES for p in POLICIES}
    comps=[]
    for a,b in COMPS:
        deltas={f:[scores[i,f,a]-scores[i,f,b] for i in PAIR_IDS] for f in FAMILIES}
        deltas["ladder_minus_hierarchical"]=[l-h for h,l in zip(deltas[H],deltas[L],strict=True)]
        for label,values in deltas.items():
            comps.append(dict(contrast=label,first=a,second=b,unit="pp",**summary(values),**wins(values)))
        if (a,b)==(GNN,MLP):
            for r,h,l,d in zip(contrasts,deltas[H],deltas[L],deltas["ladder_minus_hierarchical"],strict=True):
                check(abs(r[KEY]-float(d))<1e-10,"Mismatched paired contrast")
                r["sign_reversal_h_positive_l_negative"]=int(h>0 and l<0)
                r["sign_reversal_h_negative_l_positive"]=int(h<0 and l>0)
    loo=[dict(omitted_pair=r["pair"],remaining=18,mean_pp=st.mean(x[KEY] for x in contrasts if x!=r))
         for r in contrasts]
    return contrasts,pairs,comps,loo


def aggregate_policy(rows,pairs):
    out=[]
    for f in FAMILIES:
        for p in POLICIES:
            rr=[r for r in rows if r["family"]==f and r["policy"]==p]
            pp=[r for r in pairs if r["family"]==f and r["policy"]==p]
            def total(field):
                return sum(r[field] for r in rr)
            n=total("requests")
            check(len(rr)==57 and n==114000,"Wrong policy denominators")
            times=[r["policy_seconds"]*1000/r["requests"] for r in rr]
            out.append(dict(family=f,policy=p,unit="weighted_pct",**summary(r["weighted_pct"] for r in pp),
                    ordinary_pct=st.mean(r["ordinary_pct"] for r in pp),
                    offered=n,admitted=total("admitted"),rejected=total("rejected"),
                    no_structural_pair=total("no_structural_pair"),
                    no_feasible_despite_candidates=total("no_feasible_despite_candidates"),
                    one_feasible=total("feasible_one"),multiple_feasible=total("discretionary"),
                    multiple_feasible_pct=100*total("discretionary")/n,
                    changes_from_first_feasible=total("overrides"),
                    change_pct_when_multiple=100*total("overrides")/total("discretionary")
                                             if total("discretionary") else "",
                    mean_candidates=total("structural_candidates")/n,
                    mean_feasible_candidates=total("feasible_candidates")/n,
                    mean_policy_ms_per_offer=st.mean(times),median_run_ms_per_offer=st.median(times),
                    peak_scenario_utilisation=max(x["exact_trajectory_peak_scenario_utilization"] for x in rr),
                    violations=total("violations")))
    return out


def groups_tables(groups,primary):
    indexed={}
    counts=defaultdict(list)
    for r in groups:
        key=(r["pair"],r["stream"],r["dimension"],r["value"])
        signature=(r["offered"],r["offered_weight"],r["total_offered_weight"])
        check(indexed.setdefault(key,signature)==signature,"Unmatched subgroup denominator")
        counts[r["dimension"],r["value"],r["family"],r["policy"]].append(r)
    sizes=[]
    gap=[]
    for dim,labels in GROUP_VALUES.items():
        for label in labels:
            contributions={}
            total=None
            for f in FAMILIES:
                for p in POLICIES:
                    rr=counts[dim,label,f,p]
                    check(len(rr)==57 and len({(r["pair"],r["stream"]) for r in rr})==57,
                          "Incomplete group")
                    total=sum(r["offered"] for r in rr)
                    accepted=sum(r["admitted"] for r in rr)
                    vals=defaultdict(list)
                    for r in rr:
                        vals[r["pair"]].append(100*r["admitted_weight"]/r["total_offered_weight"])
                    contributions[f,p]=[st.mean(vals[i]) for i in PAIR_IDS]
                    sizes.append(dict(dimension=dim,value=label,family=f,policy=p,offered=total,
                           admitted=accepted,pooled_within_group_pct=100*accepted/total if total else "",
                           contribution_to_weighted_score_pp=st.mean(contributions[f,p])))
            a={f:[u-v for u,v in zip(contributions[f,GNN],contributions[f,MLP],strict=True)]
               for f in FAMILIES}
            change=[l-h for h,l in zip(a[H],a[L],strict=True)]
            gap.append(dict(dimension=dim,value=label,offered=total,
                            hierarchy_gnn_mlp_pp=st.mean(a[H]),ladder_gnn_mlp_pp=st.mean(a[L]),
                            **summary(change)))
        check(abs(sum(q["mean"] for q in gap if q["dimension"]==dim)-primary)<1e-9,
              "Decomposition does not sum to the primary contrast")
    return sizes,gap


def precision(values):
    # Fixed normal-approximation planning scenarios, not a significance or power test.
    sd=st.stdev(values)
    z=1.959963984540054
    rows=[]
    for mult in (1.0,1.25,1.5):
        for half in (0.25,0.50,1.0):
            n=max(2,math.ceil((z*sd*mult/half)**2))
            rows.append(dict(target_half_width_pp=half,sd_multiplier=mult,pilot_sd_pp=sd,
                             assumed_sd_pp=sd*mult,approx_new_pairs=n,graphs=n*2,runs=n*24,
                             decisions=n*48000))
    return rows


def graph_table(rows):
    by=defaultdict(list)
    for r in rows:
        by[r["pair"],r["family"]].append(r)
    out=[]
    for i in PAIR_IDS:
        for f in FAMILIES:
            rr=by[i,f]
            check(len(rr)==12, "Each graph needs 3 streams x 4 policies")
            g={k:rr[0][k] for k in ("pair","family","nodes","edges","topology_seed",
                                    "graph_sha256","structural_sha256")}
            check(all(r[k]==v for k,v in g.items() for r in rr),"Graph changed between streams")
            out.append(g)
    for k in ("topology_seed","graph_sha256","structural_sha256"):
        check(len({g[k] for g in out})==38,"Unexpected duplicate graph identifier " + k)
    check(len({r["template_sha256"] for r in rows})==57,"Traffic template reused")
    for k in ("endpoint_seed","request_sha256","candidates_sha256"):
        check(len({r[k] for r in rows})==114,"Unexpected repeated cohort input " + k)
    return out


def decision_summary(diffs):
    keys=("same_route","different_route","first_only","second_only","both_reject")
    out=[]
    for f in FAMILIES:
        for a,b in COMPS:
            rr=[t for t in diffs if (t["family"],t["first"],t["second"])==(f,a,b)]
            vals={k:sum(r[k] for r in rr) for k in keys}
            check(len(rr)==57 and sum(vals.values())==114000,"Wrong paired decision total")
            out.append(dict(family=f,first=a,second=b,**vals,
                  different_route_pct_both_admitted=100*vals["different_route"]/
                              (vals["same_route"]+vals["different_route"])))
    return out


def compact_csv(rows):
    # Stable display precision for tables. Analysis always uses unrounded ratios.
    return v1.csv_bytes([{k:(format(v,".12g") if isinstance(v,float) else v)
                          for k,v in row.items()} for row in rows])


def required_members():
    return ({f"pairs/{c.key}.json.gz" for c in CASES} |
            {f"replay/{c.key}.json" for c in CASES})


class Source:
    """Read a local results folder or inspect a results ZIP without extracting it."""
    def __init__(self, path=None, archive=None):
        self.path=path
        self.archive=archive
        self.prefix="stage2_dev_500/"
        if archive is not None:
            members=archive.namelist()
            check(len(members)==len(set(members)),"Duplicate archive member")
            check(sum(x.file_size for x in archive.infolist())<450_000_000,"Unexpected archive size")

    def read(self,name):
        if self.archive is None:
            return (self.path/name).read_bytes()
        return self.archive.read(self.prefix+name)

    def members(self):
        if self.archive is not None:
            return {x[len(self.prefix):] for x in self.archive.namelist() if x.startswith(self.prefix)}
        return {p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file()}


def load_case(source,c,sig):
    raw=source.read("pairs/"+c.key+".json.gz")
    h=sha256(raw).hexdigest()
    receipt=source.read("replay/"+c.key+".json")
    check(receipt==canonical(replay_record(c,sig,h)), "Replay receipt differs for " + c.key)
    doc=json.loads(gzip.decompress(raw))
    check(doc["signature"]==sig and digest(doc["body"])==doc["body_digest"],"Payload mismatch: "+c.key)
    return doc["body"],h,sha256(receipt).hexdigest()


def read_inputs(source):
    raw=source.read("plan.json")
    config=json.loads(raw)
    expected=make_plan()
    expected["software"]=config["software"]
    check(raw==canonical(expected),"Stage 2 plan or frozen input changed")
    check(source.read("seeds.csv")==v1.csv_bytes(seed_table()),"Seed table mismatch")
    found={k for k in source.members() if k.startswith(("pairs/","replay/")) and not k.endswith(".part")}
    check(required_members()==found,"Unexpected or missing case files or replay receipts")
    return config


def build_reports(source):
    config=read_inputs(source)
    sig=digest(config)
    rows,services,groups,actions,ids=[],[],[],[],[]
    for idx,c in enumerate(CASES,1):
        body,h,rh=load_case(source,c,sig)
        rr,ss=inspect(c,body)
        gg,aa=inspect_more(c,body,rr)
        rows.extend(rr)
        services.extend(ss)
        groups.extend(gg)
        actions.extend(aa)
        ids.append(dict(case=c.key,pair_sha256=h,replay_sha256=rh,decisions=16000))
        if idx%10==0 or idx==57:
            print(f"Checked {idx}/57 matched streams",flush=True)
    check(len(rows)==456 and len(services)==2736 and sum(r["requests"] for r in rows)==912000,
          "Unexpected grid size")
    check(not any(r["violations"] for r in rows),"Invalid simulation result")
    graphs=graph_table(rows)
    paired,pairs,comps,loo=pair_tables(rows)
    primary=next(x for x in comps if (x["first"],x["second"],x["contrast"])==
                 (GNN,MLP,"ladder_minus_hierarchical"))
    check(abs(st.mean(r[KEY] for r in paired)-primary["mean"])<1e-10,"Primary mean mismatch")
    pol=aggregate_policy(rows,pairs)
    group_sum,group_gap=groups_tables(groups,primary["mean"])
    actions_sum=decision_summary(actions)
    for r in pol:
        for dim in GROUP_VALUES:
            a=[x for x in group_sum if x["dimension"]==dim and x["family"]==r["family"]
               and x["policy"]==r["policy"]]
            check(sum(x["offered"] for x in a)==r["offered"] and
                  sum(x["admitted"] for x in a)==r["admitted"] and
                  abs(sum(x["contribution_to_weighted_score_pp"] for x in a)-r["mean"])<1e-9,
                  "Group totals do not reconcile")
    checks=[{k:r[k] for k in ("pair","stream","family","policy","graph_sha256","template_sha256",
             "request_sha256","candidates_sha256","decision_sha256","oracle_sha256",
             "admitted","admitted_weight","offered_weight")} for r in rows]
    stable=digest(checks)
    tables={"policy_runs":rows, "policy_summary":pol,"pair_policy_scores":pairs,
            "paired_differences":paired,"comparisons":comps,"leave_one_out":loo,
            "service_rates":services,"subgroup_rates":group_sum,"subgroup_contributions":group_gap,
            "route_agreement_by_stream":actions,"route_agreement":actions_sum,
            "precision_planning":precision([x[KEY] for x in paired]),"graphs":graphs,
            "stream_checksums":ids,"decision_checksums":checks}
    files={name+".csv":compact_csv(values) for name,values in tables.items()}
    files["seeds.csv"]=v1.csv_bytes(seed_table())
    full=sha256(SCRIPT.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    receipt=dict(stage=VERSION,role="DEVELOPMENT_ONLY",pairs=19,graph_instances=38,
                 paired_streams=57,graph_cohorts=114,policy_runs=456,decisions=912000,
                 violations=0,replayed_streams=57,plan_sha256=sig,script_sha256=full,
                 discrete_results_sha256=stable,model_updates=False,final_data_accessed=False,
                 files_sha256={k:sha256(data).hexdigest() for k,data in files.items()})
    return receipt,files,primary


def report(source,write=False):
    rec,files,primary=build_reports(source)
    if write:
        check(source.archive is None, "Refusing to edit a reference archive")
        for name,payload in files.items():
            v1.write_once(source.path/name,payload)
        v1.write_once(source.path/"completion.json",canonical(rec))
    check(source.read("completion.json")==canonical(rec),"Completion or script identity differs")
    for name,payload in files.items():
        check(source.read(name)==payload, "Report mismatch: "+name)
    print("GNN minus MLP gap on ladder minus hierarchy "
          f"{primary['mean']:+.4f} pp, descriptive 95% interval "
          f"[{primary['lower_95']:+.4f}, {primary['upper_95']:+.4f}]",flush=True)
    print("DISCRETE_RESULTS_SHA256="+rec["discrete_results_sha256"],flush=True)
    return rec


def check_archive(path):
    with ZipFile(path) as a:
        rec=report(Source(archive=a))
    print("PHASE5H_STAGE2_ARCHIVE_OK regenerated_reports=15 prior_replay_receipts=57")
    return rec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight",action="store_true",help="Check pilot, source hashes and development plan")
    mode.add_argument("--status",action="store_true",help="Print file counts without evaluating any policies")
    mode.add_argument("--verify",action="store_true",help="Reconstruct tables and check all local hashes")
    mode.add_argument("--replay",action="store_true",help="Repeat every local candidate replay and verify")
    mode.add_argument("--check-archive",type=Path,metavar="ZIP",
                      help="Read stored evidence without writing files or running new simulations")
    parser.add_argument("--workers",type=int,choices=range(1,10),default=2,
                        help="Parallel CPU processes for pilots and replay. Default 2.")
    parser.add_argument("--compare",type=Path,metavar="ZIP",help="Compare the local discrete outcomes with a verified archive")
    args=parser.parse_args()
    if args.compare and (args.status or args.preflight or args.check_archive):
        parser.error("--compare is for local execution or verification")
    if args.status:
        completed=len(list((DEST/"pairs").glob("*.json.gz")))
        replayed=len(list((DEST/"replay").glob("*.json")))
        print(f"Files only: streams={completed}/57 replays={replayed}/57 receipt={(DEST/'completion.json').is_file()}")
        return
    if args.preflight:
        check_pilot()
        plan=make_plan()
        v1.frozen_models()
        print(f"PHASE5H_STAGE2_PREFLIGHT_OK role=DEV_ONLY pairs=2..20 cases={len(CASES)} "
              f"pilot_excluded=True plan={digest(plan)}")
        return
    if args.check_archive:
        check_archive(args.check_archive)
        return
    if args.verify or args.replay:
        check_folder(DEST)
        check((DEST/"completion.json").is_file(), "No completion file. Run the default command to resume.")
        if args.replay:
            replay_all(DEST,args.workers,force=True)
        rec=report(Source(path=DEST))
    else:
        launch(args.workers)
        if not (DEST/"completion.json").is_file():
            replay_all(DEST,args.workers)
        rec=report(Source(path=DEST),write=not (DEST/"completion.json").exists())
    if args.compare:
        remote=check_archive(args.compare)
        check(rec["discrete_results_sha256"]==remote["discrete_results_sha256"],
              "Discrete results differ. Compare decision_checksums.csv and retain both runs.")
        print("PHASE5H_STAGE2_REFERENCE_MATCH decisions=912000")
    print("PHASE5H_STAGE2_COMPLETE role=DEV_ONLY pairs=19 cohorts=114 runs=456 "
          "decisions=912000 violations=0 replayed_streams=57")
    print("Evidence:",DEST)


if __name__=="__main__":
    mp.freeze_support()
    try:
        main()
    except (OSError,ValueError,RuntimeError,AssertionError,EOFError,KeyError) as err:
        sys.exit(f"PHASE5H_STAGE2_STOP {err}")
'''),
    "test_phase5h_stage2.py": ("1af2e5c2a28cd58bf21cde90cfa50043b3a925a783575a43f80684679ad1f4b3", r'''"""Non-destructive Stage 2 tests. From the project root run
python -m pytest -q path/to/test_phase5h_stage2.py
with run_phase5h_stage2.py beside this test file or in the project root.
"""
import csv
import gzip
import io
import json
import math
import sys
import warnings
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_phase5h_stage2 as s


def test_locked_scope():
    plan=s.make_plan()
    assert plan['pairs']==19 and plan['pair_ids']==list(range(2,21))
    assert plan['nodes']==500 and plan['streams']==3
    assert len(plan['cases'])==57 and plan['cases'][0]=='DEV_N500_P02_S0'
    assert plan['cases'][-1]=='DEV_N500_P20_S2'
    assert plan['role']=='DEVELOPMENT_ONLY' and not plan['pilot_pooled']
    assert not plan['final_data_accessed'] and not plan['model_updates']
    assert plan['families']==['hierarchical','ladder']
    assert plan['policies']==['gnn_PPO','mlp_PPO','scenario_minimax','greedy']
    assert (plan['k'],plan['max_working_paths'],plan['headroom_percent'])==(6,40,10)
    assert plan['expected']==dict(cohorts=114,runs=456,decisions=912000,unique_offers=114000)


def test_seeds_are_disjoint():
    items=s.seed_table()
    assert len(items)==114
    unique=[set(r[k] for r in items) for k in ('topology_seed','template_seed','endpoint_seed')]
    assert list(map(len,unique))==[38,57,114] and len(set.union(*unique))==209
    for r in items:
        i=r['pair']+300
        f=int(r['family']=='ladder')
        assert r['topology_seed']==5810000+3*i+f
        assert r['template_seed']==5820000+3*i+r['stream']
        assert r['endpoint_seed']==5830000+6*i+2*r['stream']+f


def test_source_drift_stops(monkeypatch):
    monkeypatch.setattr(s.v1,'source_identity',lambda:{'wrong_version':1})
    with pytest.raises(ValueError,match='changed'):
        s.make_plan()


def test_preserve_evidence(tmp_path):
    p=tmp_path/'results.csv'
    s.v1.write_once(p,b'old')
    s.v1.write_once(p,b'old')
    with pytest.raises(ValueError,match='Conflicting'):
        s.v1.write_once(p,b'wrong')
    assert p.read_bytes()==b'old'


def test_software_change_verification_only(tmp_path):
    plan=s.make_plan()
    plan['software']['system']='different'
    (tmp_path/'plan.json').write_bytes(s.canonical(plan))
    assert s.read_plan(tmp_path)==plan
    with pytest.raises(ValueError,match='mismatch'):
        s.read_plan(tmp_path,resume=True)


def test_settings_drift(tmp_path):
    plan=s.make_plan()
    plan['k']=2
    (tmp_path/'plan.json').write_bytes(s.canonical(plan))
    with pytest.raises(ValueError,match='mismatch'):
        s.read_plan(tmp_path)


def test_mean_interval():
    out=s.summary(range(1,20))
    assert (out['pairs'],out['mean'],out['median'])==(19,10,10)
    half=2.10092204024*math.sqrt((19*20/12)/19)
    assert (out['lower_95'],out['upper_95'])==pytest.approx((10-half,10+half))
    assert s.summary([3]*19)['lower_95']==3
    assert s.wins([Fraction(1,3),0,Fraction(-1,3),1])==dict(positive=2,zero=1,negative=1)


@pytest.mark.parametrize('bad',[[1]*18,[0]*20,[1]*18+[float('nan')]])
def test_bad_mean(bad):
    with pytest.raises(ValueError,match='19 finite'):
        s.summary(bad)


def test_planning_precision():
    p=s.precision([-1]*9+[0]+[1]*9)
    assert len(p)==9 and p[0]['pilot_sd_pp']==1
    assert [r['approx_new_pairs'] for r in p[:3]]==[62,16,4]
    assert p[0]['decisions']==62*48000 and p[0]['runs']==62*24


def grid():
    # Deliberately unequal offered weights. The estimand averages ratios,
    # not a single ratio over all requests from three streams.
    rows=[]
    for c in s.CASES:
        for f in s.FAMILIES:
            for p in s.POLICIES:
                w=(100,200,100)[c.stream]
                d=(1 if f==s.H else -2) if p==s.GNN else 0
                accepted=w//2+d
                rows.append(dict(pair=c.pair,stream=c.stream,family=f,policy=p,
                    weighted_admission=accepted/w,admitted_weight=accepted,offered_weight=w,
                    admitted=accepted,ordinary_admission=accepted/2000,requests=2000,
                    graph_sha256=f+str(c.pair),structural_sha256=f+str(c.pair),nodes=500,edges=608,
                    overrides=0,template_seed=c.traffic_seed,template_sha256=c.key,
                    request_sha256=c.key+f,candidates_sha256=c.key+f,
                    topology_seed=c.topology_seed(f),endpoint_seed=c.endpoint_seed(f)))
    return rows


def test_primary_paired_direction_and_denominator():
    rows=grid()
    paired,scores,comparisons,leave=s.pair_tables(rows)
    assert len(paired)==19 and len(scores)==152 and len(comparisons)==18
    assert all(r['sign_reversal_h_positive_l_negative']==1 for r in paired)
    assert comparisons[0]['mean']==pytest.approx(5/6)
    assert comparisons[1]['mean']==pytest.approx(-5/3)
    assert comparisons[2]['mean']==pytest.approx(-2.5)
    assert comparisons[2]['negative']==19
    assert comparisons[-1]['zero']==19
    assert all(r['mean_pp']==pytest.approx(-2.5) for r in leave)
    assert len(s.graph_table(rows))==38


@pytest.mark.parametrize('field',['template_sha256','request_sha256','candidates_sha256','offered_weight'])
def test_unmatched_inputs(field):
    a=grid()
    a[0][field]='wrong'
    with pytest.raises(ValueError,match='Unmatched'):
        s.pair_tables(a)


def test_duplicate_grid():
    a=grid()
    with pytest.raises(ValueError,match='grid'):
        s.pair_tables(a[:-1])
    with pytest.raises(ValueError,match='grid'):
        s.pair_tables(a+[a[0]])


@pytest.mark.parametrize('field',['graph_sha256','structural_sha256','topology_seed','endpoint_seed','template_sha256'])
def test_duplicate_inputs(field):
    a=grid()
    for r in a:
        r[field]='same'
    with pytest.raises(ValueError,match='duplicate|reused|repeated'):
        s.graph_table(a)


def test_graph_changed():
    a=grid()
    a[0]['edges']+=1
    with pytest.raises(ValueError,match='changed'):
        s.graph_table(a)


def test_group_counts_and_agreement_from_stage1():
    # The published 500-node pilot provides a real fixture. It never enters the Stage 2 analysis.
    c=s.Case(500,1,0)
    sig=s.digest(json.loads((s.PILOT/'plan.json').read_bytes()))
    body=s.v1.unpack(s.v1.case_file(s.PILOT,c),sig)
    rows,_=s.inspect(c,body)
    gr,act=s.inspect_more(c,body,rows)
    for r in rows:
        for dim in s.GROUP_VALUES:
            x=[k for k in gr if (k['dimension'],k['family'],k['policy'])==(dim,r['family'],r['policy'])]
            assert sum(k['offered'] for k in x)==2000
            assert sum(k['admitted_weight'] for k in x)==r['admitted_weight']
            assert sum(k['admitted'] for k in x)==r['admitted']
        assert r['no_structural_pair']+r['no_feasible_despite_candidates']==r['rejected']
    assert len(act)==12
    assert all(sum(x[k] for k in ('same_route','different_route','first_only','second_only','both_reject'))==2000 for x in act)
    body['families'][s.L]['policies'][s.MLP]['policy_seconds']=-1
    with pytest.raises(ValueError,match='timing'):
        s.inspect_more(c,body,rows[:-1]+[dict(rows[-1],policy_seconds=-1)])


def test_required_receipts(tmp_path):
    plan=s.make_plan()
    (tmp_path/'plan.json').write_bytes(s.canonical(plan))
    (tmp_path/'seeds.csv').write_bytes(s.v1.csv_bytes(s.seed_table()))
    with pytest.raises(ValueError,match='missing'):
        s.read_inputs(s.Source(path=tmp_path))
    (tmp_path/'seeds.csv').write_bytes(b'wrong')
    with pytest.raises(ValueError,match='Seed'):
        s.read_inputs(s.Source(path=tmp_path))


def test_zip_duplicate():
    b=io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        with ZipFile(b,'w') as z:
            for _ in range(2):
                z.writestr('stage2_dev_500/plan.json',b'A')
    with ZipFile(b) as z, pytest.raises(ValueError,match='Duplicate'):
        s.Source(archive=z)


@pytest.mark.parametrize('problem',['none','payload','replay','plan'])
def test_archive_receipt_binding(problem):
    c=s.CASES[0];sig='plan'
    b=io.BytesIO()
    body={'test':1}
    doc={'signature':'wrong' if problem=='plan' else sig,'body':body,
         'body_digest':'wrong' if problem=='payload' else s.digest(body)}
    raw=gzip.compress(s.canonical(doc))
    receipt=s.replay_record(c,sig,'bad' if problem=='replay' else s.sha256(raw).hexdigest())
    with ZipFile(b,'w') as z:
        z.writestr(f'stage2_dev_500/pairs/{c.key}.json.gz',raw)
        z.writestr(f'stage2_dev_500/replay/{c.key}.json',s.canonical(receipt))
    with ZipFile(b) as z:
        src=s.Source(archive=z)
        if problem=='none':
            assert s.load_case(src,c,sig)[0]==body
        else:
            with pytest.raises(ValueError,match='receipt|Payload'):
                s.load_case(src,c,sig)


def test_cannot_mix_pilot_and_stage2():
    with pytest.raises(ValueError,match='separate'):
        s.check_folder(s.PILOT)


def test_resume_matching_cases_only(monkeypatch,tmp_path):
    dest=tmp_path/'stage2'
    monkeypatch.setattr(s,'DEST',dest)
    monkeypatch.setattr(s,'check_pilot',lambda:None)
    def capture(fn,jobs,workers):
        assert len(jobs)==57 and workers==1
        raise RuntimeError('stop test')
    monkeypatch.setattr(s,'run_pool',capture)
    with pytest.raises(RuntimeError,match='stop test'):
        s.launch(1)
    (dest/'pairs'/'other.json.gz').write_bytes(b'wrong')
    with pytest.raises(ValueError,match='Unexpected'):
        s.launch(1)


def test_finished_launch_does_not_run_jobs(monkeypatch,tmp_path):
    monkeypatch.setattr(s,'DEST',tmp_path)
    monkeypatch.setattr(s,'check_pilot',lambda:None)
    monkeypatch.setattr(s,'run_pool',lambda *args:pytest.fail('Unexpected rerun'))
    (tmp_path/'plan.json').write_bytes(s.canonical(s.make_plan()))
    (tmp_path/'completion.json').write_bytes(b'test-only')
    s.launch(1)
    assert (tmp_path/'completion.json').read_bytes()==b'test-only'
'''),
    "topology_context.py": ("6f318640cb7d54482c5936974364a52085509c9a2db77cbf36b08439e8069eed", r'''"""Exploratory follow-up. Run from the Stage 1 project root with two arguments.
First argument is the stage2_dev_500 folder or the unextracted evidence ZIP.
Second argument is a new, empty destination for the two optional CSVs.
--graph-only prints just the structural checks, even before traces exist.
Topology identifiers are verified before using shortest-hop distances.
These distances are unweighted and do not measure selected protection paths.
"""
import argparse
import csv
import gzip
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
sys.path.insert(0,str(Path.cwd()))
from phase5h_stage1.design import Case, FAMILIES, ROLES, graph_for, digest
from phase5f_stage2.topology import fingerprint


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_csv(p, data):
    with p.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def examine(read, graph_only):
    graphs=[]
    roles=[]
    plan=json.loads(read('plan.json'))
    require(plan['pair_ids']==list(range(2,21)) and plan['families']==list(FAMILIES),'Wrong design')
    for pair in plan['pair_ids']:
        traces=[]
        if not graph_only:
            for j in range(3):
                c=Case(500,pair,j)
                payload=json.loads(gzip.decompress(read('pairs/'+c.key+'.json.gz')))
                require(payload['signature']==digest(plan) and digest(payload['body'])==payload['body_digest'],
                        'Payload mismatch')
                traces.append(payload['body'])
        for family in FAMILIES:
            c=Case(500,pair,0)
            g=graph_for(c,family)
            distances=dict(nx.all_pairs_shortest_path_length(g))
            hist=Counter(d for x,ds in distances.items() for y,d in ds.items() if x<y)
            n=sum(hist.values())
            require(n==500*499//2,'Disconnected')
            graphhash=fingerprint(g)
            graphs.append(dict(pair=pair,family=family,graph_sha256=graphhash,
                links=g.number_of_edges(),regions=len(g.graph['regions']),backbone_nodes=len(g.graph['backbone_nodes']),
                total_capacity_mbps=sum(a['capacity_mbps'] for _,_,a in g.edges(data=True)),
                degree_two_nodes=sum(v==2 for _,v in g.degree()),
                diameter=max(hist),mean_all_pairs_hops=sum(d*k for d,k in hist.items())/n,
                hop_histogram_sha256=digest(sorted(hist.items())),
                unordered_hop_histogram=json.dumps(dict(sorted(hist.items())),separators=(',',':'))))
            if graph_only:
                continue
            hops=defaultdict(list)
            candidates=defaultdict(list)
            for body in traces:
                fam=body['families'][family]
                require(fam['inputs']['graph_sha256']==graphhash,'Graph mismatch')
                for o,(x,y),k in zip(body['offers'],fam['endpoints'],fam['counts'],strict=True):
                    for role in (o['role'],'all'):
                        hops[role].append(distances[x][y])
                        candidates[role].append(k)
            require(len(hops['all'])==6000,'Wrong stream length')
            for role in (*ROLES,'all'):
                items=hops[role]
                options=candidates[role]
                roles.append(dict(pair=pair,family=family,role=role,offers=len(items),
                                  sum_hops=sum(items),mean_min_hops=statistics.mean(items),
                                  sum_candidates=sum(options),mean_candidates=statistics.mean(options),
                                  zero_candidate_offers=options.count(0),six_candidate_offers=options.count(6)))
    distinct=len({r['hop_histogram_sha256'] for r in graphs})
    print('Distinct all-pairs hop histograms',distinct,'of',len(graphs))
    for f in FAMILIES:
        z=[r for r in graphs if r['family']==f]
        print(f,'links',min(r['links'] for r in z),max(r['links'] for r in z),
              'mean unweighted distance',round(statistics.mean(r['mean_all_pairs_hops'] for r in z),4),
              'mean sum of link capacities in Mbps',round(statistics.mean(r['total_capacity_mbps'] for r in z),1),
              'degree-2 nodes',round(statistics.mean(r['degree_two_nodes'] for r in z),1))
        if not graph_only:
            for role in (*ROLES,'all'):
                a=[r for r in roles if r['family']==f and r['role']==role]
                denominator=sum(r['offers'] for r in a)
                print(f,role,denominator,round(sum(r['sum_hops'] for r in a)/denominator,4),
                    round(sum(r['sum_candidates'] for r in a)/denominator,4))
    return graphs,roles


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('source',type=Path)
    args.add_argument('out',type=Path,nargs='?')
    args.add_argument('--graph-only',action='store_true')
    arg=args.parse_args()
    if not arg.graph_only:
        require(arg.out is not None and not arg.out.exists(),'Use a new output directory')
    if arg.source.is_dir():
        graphs,roles=examine(lambda n:(arg.source/n).read_bytes(),arg.graph_only)
    else:
        with ZipFile(arg.source) as z:
            graphs,roles=examine(lambda n:z.read('stage2_dev_500/'+n),arg.graph_only)
    if not arg.graph_only:
        arg.out.mkdir(parents=True,exist_ok=False)
        write_csv(arg.out/'topology_structure.csv',graphs)
        write_csv(arg.out/'endpoint_hops.csv',roles)
'''),
}

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Stopped. Repeat the same command to resume unfinished work.")
    except subprocess.CalledProcessError as e:
        sys.exit(f"PHASE5H_STAGE2_STOP A step failed (exit {e.returncode}). See its error above.")
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"PHASE5H_STAGE2_STOP {e}")
