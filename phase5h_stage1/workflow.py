"""Small, restartable development pilots and self-checking results."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import platform
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import mean

import networkx as nx
import numpy as np
import torch

from phase5g_stage4 import evaluation as prior
from . import VERSION
from .design import (FAMILIES, HEADROOM, K, LIMIT, LOAD, POLICIES, canonical, check,
                     digest, schedule)
from .evaluate import evaluate, frozen_models, inspect

ROOT = Path(__file__).resolve().parents[1]
# Confirm the exact original evaluator and its protection / minimax dependencies.
PRIOR = {
    "phase5g_stage4/evaluation.py": "a6aadaa142d983b6c887590014603250716cb039efaa3d464fba7a687456d2b9",
    "phase5g_stage4/protocol.py": "8505ca17e53d4b1828c97077f9c7ef6783f316f8044a161452e60cfdca1fb5c2",
    "phase5g/optimization.py": "3fe0beec2d887988a5bd65fa9f81df91cf83a0dac794027953a9f297c4365a53",
    "phase5f_stage5/oracle.py": "b2628387d66807a67c2293382d3f1545c74dc5b26f0644be217389b4e430eb5c",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_identity():
    for name, checksum in PRIOR.items():
        check(prior.sha_file(ROOT / name) == checksum, "Prior source mismatch: " + name)
    freeze = prior.freeze_lock()
    here = sorted((ROOT / "phase5h_stage1").glob("*.py")) + [ROOT / "run_phase5h_stage1.py"]
    own = {p.relative_to(ROOT).as_posix(): prior.sha_file(p) for p in here}
    return dict(stage1=own, dependencies={**PRIOR, **freeze["source_sha256"]},
                freeze_manifest=prior.sha_file(prior.FREEZE / "freeze_manifest.json"),
                evaluated_checkpoints={k: prior.CHECKPOINT_SHA[k] for k in POLICIES[:2]})


def settings(nodes, pairs, streams):
    cases = schedule(nodes, pairs, streams)
    return dict(version=VERSION, role="DEVELOPMENT_ONLY", nodes=nodes, pairs=pairs, streams=streams,
                families=list(FAMILIES), policies=list(POLICIES), mode="dynamic",
                requests_per_node=LOAD, k=K, max_working_paths=LIMIT, headroom_percent=HEADROOM,
                cases=[c.key for c in cases], model_updates=False, final_data_accessed=False,
                software=dict(python=platform.python_version(), system=platform.platform(),
                              networkx=nx.__version__, numpy=np.__version__, torch=str(torch.__version__)),
                source=source_identity())


def write_once(path, data):
    """Use a fresh temporary file in the same folder and never replace evidence."""
    if path.exists():
        check(path.read_bytes() == data, "Conflicting existing evidence: " + str(path))
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        # Windows rename refuses an existing destination. POSIX link has the same guarantee.
        if os.name == "nt":
            tmp.rename(path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def case_file(root, case):
    return root / "pairs" / (case.key + ".json.gz")


def unpack(path, signature):
    doc = json.loads(gzip.decompress(path.read_bytes()))
    check(doc["signature"] == signature and digest(doc["body"]) == doc["body_digest"],
          "Pair checksum or plan mismatch: " + path.name)
    return doc["body"]


@lru_cache(maxsize=1)
def _load(signature):
    return frozen_models()


def _job(args):
    root, case, signature = args
    body = evaluate(case, _load(signature))
    inspect(case, body)
    data = canonical(dict(signature=signature, body_digest=digest(body), body=body))
    write_once(case_file(root, case), gzip.compress(data, compresslevel=5, mtime=0))
    print("PAIR_OK", case.key, "families=2 policies=4 decisions=" + str(8 * case.count), flush=True)


def contrasts(rows, cases):
    """Each point is a within-topology mean over its dedicated matched streams."""
    by = {(x["pair"], x["stream"], x["family"], x["policy"]): x for x in rows}
    keys = {(c.pair, c.stream, f, p) for c in cases for f in FAMILIES for p in POLICIES}
    check(len(by) == len(rows) and set(by) == keys, "Incomplete or duplicate policy grid")
    for c in cases:
        allrows = [by[c.pair, c.stream, f, p] for f in FAMILIES for p in POLICIES]
        for field in ("template_sha256", "requests", "offered_weight", "template_seed"):
            check(len({x[field] for x in allrows}) == 1, "Unmatched demand: " + field)
        for f in FAMILIES:
            for field in ("graph_sha256", "request_sha256", "candidates_sha256"):
                check(len({by[c.pair, c.stream, f, p][field] for p in POLICIES}) == 1,
                      "Unmatched policy input: " + field)
    result = []
    for pair in sorted({c.pair for c in cases}):
        matched = [c.stream for c in cases if c.pair == pair]
        row = dict(nodes=cases[0].nodes, pair=pair, streams=len(matched))
        for f in FAMILIES:
            for ref in ("mlp_PPO", "scenario_minimax", "greedy"):
                row[f+"_gnn_minus_"+ref+"_pp"] = mean(
                    100*(by[pair, s, f, "gnn_PPO"]["weighted_admission"] -
                         by[pair, s, f, ref]["weighted_admission"]) for s in matched)
        row["ladder_minus_hierarchical_gnn_mlp_pp"] = (
            row["ladder_gnn_minus_mlp_PPO_pp"] - row["hierarchical_gnn_minus_mlp_PPO_pp"])
        result.append(row)
    return result


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def collect(root, config, replay):
    cases = schedule(config["nodes"], config["pairs"], config["streams"])
    check(set((root / "pairs").glob("*.json.gz")) == {case_file(root, c) for c in cases},
          "Incomplete or extra pair files")
    sig = digest(config)
    rows, services, files = [], [], {}
    for c in cases:
        path = case_file(root, c)
        body = unpack(path, sig)
        result, parts = inspect(c, body, replay)
        rows.extend(result)
        services.extend(parts)
        files[path.name] = prior.sha_file(path)
        if replay:
            print("REPLAY_OK", c.key, flush=True)
    paired = contrasts(rows, cases)
    tables = {"policy_runs.csv": csv_bytes(rows), "service_rates.csv": csv_bytes(services),
              "paired_differences.csv": csv_bytes(paired)}
    receipt = dict(version=VERSION, role=config["role"], plan_sha256=sig,
                   paired_streams=len(cases), graph_cohorts=2*len(cases), runs=len(rows),
                   decisions=sum(x["requests"] for x in rows), violations=sum(x["violations"] for x in rows),
                   pair_sha256=files, tables_sha256={k: sha(v) for k, v in tables.items()})
    return receipt, tables


def verify(root, replay=False):
    root = Path(root)
    plan = json.loads((root / "plan.json").read_bytes())
    expected = settings(plan["nodes"], plan["pairs"], plan["streams"])
    # Verification can run on a different platform. Resume requires the original environment.
    expected["software"] = plan["software"]
    check(plan == expected, "Source or design mismatch")
    saved = json.loads((root / "completion.json").read_bytes())
    check(saved["plan_sha256"] == digest(plan), "Plan changed after completion")
    receipt, tables = collect(root, plan, replay)
    check(receipt == saved, "Evidence does not match completion record")
    for filename, payload in tables.items():
        check((root / filename).read_bytes() == payload, "Report mismatch: " + filename)
    return receipt


def pilot(root, nodes, pairs, streams, resume=False, workers=1):
    root = Path(root).resolve()
    check(type(workers) is int and 1 <= workers <= 3, "Use 1..3 workers")
    plan = settings(nodes, pairs, streams)
    path = root / "plan.json"
    if resume:
        check(path.is_file() and json.loads(path.read_bytes()) == plan, "Resume needs the same plan and software")
        if (root / "completion.json").exists():
            return verify(root)
    else:
        if root.exists():
            raise FileExistsError(f"Folder exists: {root}. Use verify or resume the same pilot with --resume.")
        root.mkdir(parents=True, exist_ok=False)
        write_once(path, canonical(plan))
    (root / "pairs").mkdir(exist_ok=True)
    signature = digest(plan)
    jobs = []
    for case in schedule(nodes, pairs, streams):
        fn = case_file(root, case)
        if fn.exists():
            inspect(case, unpack(fn, signature))
        else:
            jobs.append((root, case, signature))
    if workers == 1 or len(jobs) < 2:
        for item in jobs:
            _job(item)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(_job, jobs))
    check(plan == settings(nodes, pairs, streams), "Inputs changed while the pilot was running")
    receipt, tables = collect(root, plan, False)
    for name, payload in tables.items():
        write_once(root / name, payload)
    write_once(root / "completion.json", canonical(receipt))
    return receipt
