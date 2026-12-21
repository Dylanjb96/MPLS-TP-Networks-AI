"""Development-only Phase 5H Stage 1 checks. No held-out networks are generated."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import copy
import csv
import gzip
import json
import random
import shutil
import sys

import networkx as nx
import pytest

import run_phase5h_stage1
from phase5f.protection import path_edges
from phase5f.traffic import CLASSES
from phase5h_stage1.design import (
    Case, FAMILIES, POLICIES, ROLES, SIZES, bind, canonical, digest, graph_for, inputs,
    recover_template, routes, schedule, template)
from phase5h_stage1.evaluate import inspect
from phase5h_stage1.workflow import (
    PRIOR, case_file, contrasts, pilot, source_identity, unpack, verify)


def test_separate_rng_namespaces():
    cases = [Case(n, i, j) for n in SIZES for i in range(21) for j in range(3)]
    graph_ids = {c.topology_seed(f) for c in cases for f in (*FAMILIES, "mesh")}
    streams = {c.traffic_seed for c in cases}
    endpoint_ids = {c.endpoint_seed(f) for c in cases for f in FAMILIES}
    assert len(graph_ids) == 4 * 21 * 3 and len(streams) == len(cases)
    assert len(endpoint_ids) == 2 * len(cases)
    assert not (graph_ids & streams or graph_ids & endpoint_ids or streams & endpoint_ids)
    assert min(graph_ids | streams | endpoint_ids) > 77_002
    for family in FAMILIES:
        assert Case(60, 1, 0).topology_seed(family) == Case(60, 1, 2).topology_seed(family)


@pytest.mark.parametrize("bad", [(60, 401, 0), (60, 801, 0), (500, 2, 77000),
                                  (60, 0, -1), (60, True, 0), (250, 1, 3), (42, 1, 1)])
def test_bad_ids_rejected(bad):
    with pytest.raises(ValueError):
        Case(*bad)


def test_no_final_cli(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_phase5h_stage1.py", "final"])
    with pytest.raises(SystemExit) as exc:
        run_phase5h_stage1.main()
    assert exc.value.code == 2


def test_preflight_separate_from_pilot():
    assert len(schedule(60, 2, 3)) == 6
    assert min(c.pair for c in schedule(500, 20, 3)) == 1
    for pairs, streams in ((0, 1), (21, 1), (1, 0), (1, 4)):
        with pytest.raises(ValueError):
            schedule(500, pairs, streams)


@pytest.mark.parametrize("nodes", SIZES)
def test_two_families_exact_template_from_realised_endpoints(nodes):
    c = Case(nodes, 1, 0)
    state = random.getstate()
    offers = template(c)
    assert len(offers) == nodes*4
    assert set(x.role for x in offers) == set(ROLES)
    assert all(x.expiry > x.arrival == i and x.priority_weight == CLASSES[x.service_class][0]
               and x.bandwidth_mbps in CLASSES[x.service_class][2] for i, x in enumerate(offers))
    h, l = (inputs(c, f, offers) for f in FAMILIES)
    for graph, demands, hashes in (h, l):
        assert recover_template(graph, demands) == offers
        assert all(d.source != d.destination for d in demands)
    assert h[2]["template_sha256"] == l[2]["template_sha256"]
    assert h[2]["request_sha256"] != l[2]["request_sha256"]
    assert h[2]["graph_sha256"] != l[2]["graph_sha256"]
    assert template(c) == offers and random.getstate() == state


def test_template_independent_of_endpoint_choices():
    c = Case(60, 1, 0)
    g = graph_for(c, "hierarchical")
    offers = template(c)
    one = bind(c, "hierarchical", g, offers)
    g.graph["regions"] = tuple(tuple(reversed(r)) for r in g.graph["regions"])
    two = bind(c, "hierarchical", g, offers)
    assert one != two and recover_template(g, one) == recover_template(g, two) == offers
    assert template(Case(60, 1, 1)) != offers


@pytest.mark.parametrize("nodes", SIZES)
def test_mesh_structure_only(nodes):
    c = Case(nodes, 0, 0)
    g = graph_for(c, "mesh")
    assert nx.is_connected(g) and not list(nx.bridges(g))
    assert len(g) == nodes and g.graph["synthetic"]
    assert len({a["physical_link_id"] for u, v, a in g.edges(data=True)}) == len(g.edges())
    with pytest.raises(ValueError):
        bind(c, "mesh", g, template(c))
    with pytest.raises(ValueError):
        graph_for(Case(nodes, 1, 0), "mesh")


def test_route_pairs_stable_and_disjoint():
    c = Case(60, 2, 2)
    for family in FAMILIES:
        g, d, _ = inputs(c, family, template(c))
        a = routes(g, d[:8])
        assert a == routes(g, d[:8])
        for options in a:
            assert 0 < len(options) <= 6
            assert all(not set(path_edges(p.working)) & set(path_edges(p.backup)) for p in options)


def test_no_mislabelled_graph():
    c = Case(60, 1, 0)
    with pytest.raises(ValueError):
        bind(c, "hierarchical", graph_for(c, "ladder"), template(c))


def test_source_and_freeze():
    checks = source_identity()
    assert set(checks["evaluated_checkpoints"]) == set(POLICIES[:2])
    assert checks["freeze_manifest"] == "cde024cf52dbb56fc55c6380d5d0dd9c00fc731a2eac627276b8b88c03b8f04b"


def test_reject_prior_source_drift(monkeypatch):
    monkeypatch.setitem(PRIOR, "phase5g/optimization.py", "0"*64)
    with pytest.raises(ValueError, match="Prior source"):
        source_identity()


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("study with spaces") / "development"
    receipt = pilot(path, 60, 1, 1)
    c = Case(60, 1, 0)
    return path, c, unpack(case_file(path, c), receipt["plan_sha256"])


def test_four_policies_shared_inputs_and_replay(demo):
    path, case, b = demo
    stats = verify(path, replay=True)
    assert stats["violations"] == 0 and stats["runs"] == 8 and stats["decisions"] == 1920
    rows, services = inspect(case, b)
    for family in FAMILIES:
        sub = [r for r in rows if r["family"] == family]
        assert {r["policy"] for r in sub} == set(POLICIES)
        for key in ("request_sha256", "graph_sha256", "candidates_sha256"):
            assert len({r[key] for r in sub}) == 1
    for row in rows:
        classes = [s for s in services if s["policy"] == row["policy"] and s["family"] == row["family"]]
        assert len(classes) == 6 and sum(s["offered"] for s in classes) == 240
        assert sum(s["weighted_contribution_pp"] for s in classes) == pytest.approx(100*row["weighted_admission"])
        assert row["active_end"] + row["departures"] == row["admitted"]


def test_contrast_sign_and_pair_units(demo):
    _, case, b = demo
    rows, _ = inspect(case, b)
    # Construct two matched streams of one pair with known GNN-minus-MLP gaps.
    sample = []
    for s in (0, 1):
        for r in rows:
            rate = .5
            if r["policy"] == "gnn_PPO":
                rate += .01 * ((2 + 2*s) if r["family"] == "hierarchical" else -2)
            sample.append(dict(r, stream=s, weighted_admission=rate))
    out = contrasts(sample, [case, replace(case, stream=1)])
    assert len(out) == 1 and out[0]["ladder_minus_hierarchical_gnn_mlp_pp"] == pytest.approx(-5)
    with pytest.raises(ValueError):
        contrasts(sample[:-1], [case, replace(case, stream=1)])
    with pytest.raises(ValueError):
        contrasts(rows + [rows[0]], [case])


@pytest.mark.parametrize("defect", ["missing_policy", "offer", "endpoint", "input", "weight", "admission", "mask"])
def test_corrupt_content_rejected(demo, defect):
    _, c, original = demo
    b = copy.deepcopy(original)
    family = b["families"]["hierarchical"]
    model = family["policies"]["gnn_PPO"]
    t = model["trace"][0]
    if defect == "missing_policy":
        family["policies"].pop("greedy")
    elif defect == "offer":
        b["offers"][1]["bandwidth_mbps"] += 1
    elif defect == "endpoint":
        family["endpoints"][0].reverse()
    elif defect == "input":
        model["input_digest"] = "wrong"
    elif defect == "weight":
        t["weight"] += 1
    elif defect == "admission":
        t["admitted"] = 1-int(t["admitted"])
    elif defect == "mask":
        t["feasible_candidates"] = 7
    with pytest.raises(ValueError):
        inspect(c, b)


def test_replay_rejects_bad_route_id(demo):
    _, c, original = demo
    b = copy.deepcopy(original)
    b["families"]["hierarchical"]["policies"]["gnn_PPO"]["trace"][0]["chosen_candidate_id"] = "invalid"
    with pytest.raises(ValueError, match="protected route"):
        inspect(c, b, replay=True)


def test_non_overwrite_and_resume(demo, tmp_path):
    original, c, _ = demo
    root = tmp_path / "dest"
    shutil.copytree(original, root)
    before = case_file(root, c).read_bytes()
    with pytest.raises(FileExistsError):
        pilot(root, 60, 1, 1)
    with pytest.raises(ValueError):
        pilot(root, 60, 1, 2, resume=True)
    (root / "completion.json").unlink()
    (root / "policy_runs.csv").unlink()
    pilot(root, 60, 1, 1, resume=True)
    assert case_file(root, c).read_bytes() == before
    assert verify(root) == verify(original)


@pytest.mark.parametrize("defect", ["extra", "removed", "digest", "csv", "plan"])
def test_on_disk_integrity(demo, tmp_path, defect):
    original, c, _ = demo
    root = tmp_path / "dest"
    shutil.copytree(original, root)
    f = case_file(root, c)
    if defect == "extra":
        shutil.copy(f, root / "pairs" / "extra.json.gz")
    elif defect == "removed":
        f.unlink()
    elif defect == "digest":
        doc = json.loads(gzip.decompress(f.read_bytes()))
        doc["body_digest"] = "wrong"
        f.write_bytes(gzip.compress(canonical(doc)))
    elif defect == "csv":
        (root / "service_rates.csv").write_bytes(b"corrupted")
    else:
        p = root / "plan.json"
        doc = json.loads(p.read_bytes())
        doc["role"] = "final"
        p.write_bytes(canonical(doc))
    with pytest.raises(ValueError):
        verify(root)
