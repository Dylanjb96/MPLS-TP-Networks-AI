"""Use the unmodified Phase 5G policy dispatcher on new development inputs."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import time

import torch

from phase5f.traffic import CLASSES
from phase5f_stage5.oracle import SingleFaultOracle
from phase5f_stage2.topology import fingerprint
from phase5f_stage2.candidates import candidates_digest
from phase5g_stage4 import evaluation as prior
from .design import (Case, FAMILIES, HEADROOM, K, POLICIES, SIZES, check, digest,
                     graph_for, inputs, routes, signatures, template)


def frozen_models():
    models = prior.models_load()
    return {p: models[p] for p in POLICIES if p in models}


def preflight():
    models = frozen_models()
    summary = []
    for n in SIZES:
        case = Case(n, 0, 0)
        offers = template(case)
        hs = []
        for f in FAMILIES:
            g, d, h = inputs(case, f, offers)
            sample = routes(g, d[:3])
            check(all(sample), "Missing structural preflight routes")
            hs.append(h)
            if n == 60:
                for p in POLICIES:
                    prior._summary(p, g, d[:3], sample, K, models)
            summary.append([n, f, h, candidates_digest(sample)])
        check(hs[0]["template_sha256"] == hs[1]["template_sha256"], "Unmatched traffic")
        mesh = graph_for(case, "mesh")
        summary.append([n, "mesh", fingerprint(mesh)])
        print(f"PASS n={n} matched_requests={len(offers)} hierarchy_links={hs[0]['edges']} "
              f"ladder_links={hs[1]['edges']} mesh_links={mesh.number_of_edges()} (structure only)")
    return digest(summary)


def audit_decisions(policy, demands, trace, meta, counts, oracle_info, *, replay=None):
    """Reconstruct scores from ordered requests. Replay can check every feasible mask."""
    check(len(trace) == len(demands) == len(counts), "Trace length differs from offered traffic")
    total = weighted = accepted = changes = discretionary = 0
    offered, admits = Counter(), Counter()
    active = {}
    if replay is not None:
        graph, inventory = replay
        checker = SingleFaultOracle(graph, HEADROOM)
    for i, (d, t, count) in enumerate(zip(demands, trace, counts, strict=True)):
        check((t["request_index"], t["request_id"], t["service"], t["weight"]) ==
              (i, d.request_id, d.service_class, d.priority_weight), "Request identity mismatch")
        check(t["structural_candidates"] == count and 0 <= t["feasible_candidates"] <= count <= K,
              "Invalid candidate counts")
        choice, first, feasible = t["chosen_index"], t["greedy_index"], t["feasible_candidates"]
        taken = int(t["admitted"])
        check((taken == 0 and choice == first == -1 and feasible == 0) or
              (taken == 1 and feasible > 0 and 0 <= first <= choice < count),
              "Invalid admission or action")
        check(policy != "greedy" or choice == first, "Greedy deviation")
        check(int(t["overridden"]) == int(choice != first), "Invalid override")
        if replay is not None:
            checker.release(d.arrival)
            plans = inventory[i]
            valid = [j for j, p in enumerate(plans) if checker.feasible(d, p)]
            check(len(valid) == feasible and first == (valid[0] if valid else -1),
                  "Oracle feasibility mask mismatch")
            if taken:
                check(choice in valid and plans[choice].candidate_id == t["chosen_candidate_id"]
                      and plans[first].candidate_id == t["greedy_candidate_id"], "Wrong protected route")
                checker.admit(d, plans[choice])
        total += d.priority_weight
        weighted += taken * d.priority_weight
        offered[d.service_class] += 1
        admits[d.service_class] += taken
        accepted += taken
        discretionary += int(feasible > 1)
        changes += int(first != choice)
        active.pop(d.arrival, None)
        if taken:
            active[d.expiry] = active.get(d.expiry, 0) + 1
        check(t["cumulative_admitted"] == accepted and t["active_after"] == sum(active.values()),
              "Active or cumulative count mismatch")
    if replay is not None:
        check(checker.digest() == oracle_info["oracle_sha256"], "Terminal reservation mismatch")
    remaining = sum(active.values())
    fields = dict(accepted=accepted, overrides=changes, discretionary=discretionary,
                  departures=accepted-remaining, active_end=remaining, never_feasible_requests=len(demands)-accepted)
    check(all(oracle_info[k] == v for k, v in fields.items()), "Oracle summary disagreement")
    check(0 <= oracle_info["end_of_episode_peak_scenario_utilization"] <=
          oracle_info["exact_trajectory_peak_scenario_utilization"] <= 1, "Invalid peak utilisation")
    summary = dict(**meta, policy=policy, requests=len(demands), admitted=accepted,
                   rejected=len(demands)-accepted, admitted_weight=weighted, offered_weight=total,
                   weighted_admission=weighted / total, ordinary_admission=accepted / len(demands),
                   violations=0, **oracle_info)
    services = [dict(nodes=meta["nodes"], pair=meta["pair"], stream=meta["stream"],
                     family=meta["family"], policy=policy, service=c, priority=CLASSES[c][0],
                     offered=offered[c], admitted=admits[c], rejected=offered[c]-admits[c],
                     admission_pct=100*admits[c]/offered[c] if offered[c] else "",
                     weighted_contribution_pp=100*admits[c]*CLASSES[c][0]/total) for c in CLASSES]
    return summary, services


def evaluate(case, models):
    check(1 <= case.pair <= 20, "Pilot requires a development pair")
    offered = template(case)
    body = dict(case=asdict(case), offers=[asdict(x) for x in offered], families={})
    for f in FAMILIES:
        start = time.perf_counter()
        g, d, h = inputs(case, f, offered)
        inv = routes(g, d)
        h["candidates_sha256"] = candidates_digest(inv)
        counts = [len(plans) for plans in inv]
        rec = dict(inputs=h, endpoints=[[x.source, x.destination] for x in d], counts=counts,
                   generation_seconds=round(time.perf_counter()-start, 6), policies={})
        for policy in POLICIES:
            stat, trace, oracle, pt, ot = prior._summary(policy, g, d, inv, K, models)
            check(signatures(g, d, inv) == (h["graph_sha256"], h["request_sha256"], h["candidates_sha256"]),
                  "Shared inputs changed during evaluation")
            check(abs(stat["weighted_admission"] -
                      sum(t["weight"]*int(t["admitted"]) for t in trace) / sum(x.priority_weight for x in d))
                  < 1e-12, "Weighted score and decisions disagree")
            rec["policies"][policy] = dict(trace=trace, oracle=oracle, policy_seconds=round(pt, 6),
                                           oracle_seconds=round(ot, 6), input_digest=digest(h))
        body["families"][f] = rec
    check(body["families"][FAMILIES[0]]["inputs"]["template_sha256"] ==
          body["families"][FAMILIES[1]]["inputs"]["template_sha256"], "Traffic mismatch")
    return body


def inspect(case, body, replay=False):
    """Cheap validation regenerates graphs, templates and mapped requests without policy inference."""
    check(body["case"] == asdict(case) and set(body["families"]) == set(FAMILIES), "Incomplete pair")
    offers = template(case)
    check(body["offers"] == [asdict(x) for x in offers], "Traffic template changed")
    rows, services = [], []
    for f in FAMILIES:
        g, d, h = inputs(case, f, offers)
        item = body["families"][f]
        meta = item["inputs"]
        check({**h, "candidates_sha256": meta["candidates_sha256"]} == meta and
              len(meta["candidates_sha256"]) == 64 and meta["template_sha256"] == digest(body["offers"]),
              "Input digest mismatch")
        check(item["endpoints"] == [[x.source, x.destination] for x in d], "Endpoints changed")
        check(set(item["policies"]) == set(POLICIES), "Missing or unexpected policy")
        replay_args = None
        if replay:
            inv = routes(g, d)
            check(candidates_digest(inv) == meta["candidates_sha256"] and
                  [len(x) for x in inv] == item["counts"], "Recomputed candidates disagree")
            replay_args = (g, inv)
        for policy in POLICIES:
            p = item["policies"][policy]
            check(p["input_digest"] == digest(meta), "Policy did not share cohort inputs")
            info = dict(**asdict(case), family=f, **meta)
            row, parts = audit_decisions(policy, d, p["trace"], info, item["counts"],
                                         p["oracle"], replay=replay_args)
            row.update(policy_seconds=p["policy_seconds"], oracle_seconds=p["oracle_seconds"],
                       generation_seconds_shared=item["generation_seconds"])
            rows.append(row)
            services.extend(parts)
    return rows, services
