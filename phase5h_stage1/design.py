"""Pair traffic by role, independently of topology size, labels and endpoint draws."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass

import networkx as nx

from phase5f.traffic import CLASSES, Demand, stream_digest
from phase5f.protection import verify_pair
from phase5f_stage2.topology import fingerprint, validate_network
from phase5f_stage2.candidates import candidates_digest, generate_pairs
from phase5g.topology import build_network as existing_network

FAMILIES = ("hierarchical", "ladder")
POLICIES = ("gnn_PPO", "mlp_PPO", "scenario_minimax", "greedy")
SIZES = (60, 150, 250, 500)
ROLES = ("same_region", "to_backbone", "different_regions")
DURATIONS = (.15, .35, .60, 1.0, 1.5)
K = 6
LIMIT = 40
HEADROOM = 10
LOAD = 4
MAX_PAIRS = 20
STREAMS = 3


def check(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


@dataclass(frozen=True)
class Case:
    """Pair zero is for tests and preflight. There is no arbitrary seed argument."""
    nodes: int
    pair: int
    stream: int

    def __post_init__(self):
        check(type(self.nodes) is int and self.nodes in SIZES, "Unsupported network size")
        check(type(self.pair) is int and 0 <= self.pair <= MAX_PAIRS, "Invalid development pair")
        check(type(self.stream) is int and 0 <= self.stream < STREAMS, "Invalid development stream")

    @property
    def key(self):
        return f"DEV_N{self.nodes}_P{self.pair:02d}_S{self.stream}"

    @property
    def count(self):
        return LOAD * self.nodes

    @property
    def block(self):
        return 100 * SIZES.index(self.nodes) + self.pair

    @property
    def traffic_seed(self):
        return 5_820_000 + 3 * self.block + self.stream

    def topology_seed(self, family):
        return 5_810_000 + 3 * self.block + (*FAMILIES, "mesh").index(family)

    def endpoint_seed(self, family):
        return 5_830_000 + 6 * self.block + 2 * self.stream + FAMILIES.index(family)


def schedule(nodes, pairs, streams):
    check(type(pairs) is int and 1 <= pairs <= MAX_PAIRS, "Expected 1..20 development pairs")
    check(type(streams) is int and 1 <= streams <= STREAMS, "Expected 1..3 streams per pair")
    return [Case(nodes, p, s) for p in range(1, pairs + 1) for s in range(streams)]


@dataclass(frozen=True)
class Offer:
    request_id: str
    arrival: int
    expiry: int
    service_class: str
    priority_weight: int
    bandwidth_mbps: int
    role: str


def template(case):
    """No graph or endpoint random number generator is available to this function."""
    rng = random.Random(case.traffic_seed)
    labels = tuple(CLASSES)
    frequencies = [CLASSES[c][1] for c in labels]
    rows = []
    for i in range(case.count):
        label = rng.choices(labels, weights=frequencies, k=1)[0]
        weight, _, options = CLASSES[label]
        bw = rng.choice(options)
        u = rng.random()
        role = ROLES[0] if u < .42 else ROLES[1] if u < .76 else ROLES[2]
        duration = max(1, round(case.count * rng.choice(DURATIONS)))
        rows.append(Offer(f"H{i+1:05d}", i, i+duration, label, weight, bw, role))
    return tuple(rows)


def bind(case, family, graph, offers):
    check(family in FAMILIES, "Only the two development families may receive traffic")
    check(graph.graph["topology_seed"] == case.topology_seed(family) and len(graph) == case.nodes,
          "Graph and case mismatch")
    rng = random.Random(case.endpoint_seed(family))
    regions = graph.graph["regions"]
    backbone = graph.graph["backbone_nodes"]
    demands = []
    for x in offers:
        if x.role == ROLES[0]:
            src, dst = rng.sample(rng.choice(regions), 2)
        elif x.role == ROLES[1]:
            src, dst = rng.choice(rng.choice(regions)), rng.choice(backbone)
        elif x.role == ROLES[2]:
            a, b = rng.sample(regions, 2)
            src, dst = rng.choice(a), rng.choice(b)
        else:
            raise ValueError("Invalid endpoint role")
        demands.append(Demand(x.request_id, x.arrival, x.expiry, src, dst,
                              x.bandwidth_mbps, x.service_class, x.priority_weight))
    demands = tuple(demands)
    check(len(demands) == case.count and recover_template(graph, demands) == offers,
          "Matched template check failed")
    return demands


def recover_template(graph, demands):
    """Derive roles from the realised endpoints instead of trusting a supplied tag."""
    result = []
    for d in demands:
        check(d.source != d.destination and d.source in graph and d.destination in graph,
              "Invalid service endpoints")
        a, b = graph.nodes[d.source], graph.nodes[d.destination]
        check(a["layer"] == "regional" and b["layer"] in ("regional", "backbone"),
              "Source or destination layer is invalid")
        if b["layer"] == "backbone":
            role = ROLES[1]
        else:
            role = ROLES[0] if a["region"] == b["region"] else ROLES[2]
        result.append(Offer(d.request_id, d.arrival, d.expiry, d.service_class,
                            d.priority_weight, d.bandwidth_mbps, role))
    return tuple(result)


def _mesh(case):
    """Structural preflight only. No mesh outcomes, model fitting or model scoring."""
    check(case.pair == 0, "Mesh topology is for preflight only")
    seed = case.topology_seed("mesh")
    rng = random.Random(seed)
    height, width = {60: (3, 4), 150: (4, 6), 250: (5, 8), 500: (8, 10)}[case.nodes]
    core = width * height
    g = nx.Graph()
    g.add_nodes_from(range(core), layer="backbone", region=-1, synthetic=True)

    def link(a, b, layer, capacity, length):
        check(a != b and not g.has_edge(a, b), "Duplicate mesh edge")
        g.add_edge(a, b, layer=layer, capacity_mbps=capacity,
                   length_km=round(length * rng.uniform(.85, 1.15), 7), synthetic=True)

    for u in range(core):
        r, c = divmod(u, width)
        if c + 1 < width:
            link(u, u+1, "backbone", 10_000, 10)
        if r + 1 < height:
            link(u, u+width, "backbone", 10_000, 10)
        if r + 1 < height and c + 1 < width and rng.random() < .20:
            link(u, u+width+1, "backbone_bypass", 10_000, 14)
    parts = round(case.nodes / 12)
    size, remainder = divmod(case.nodes - core, parts)
    regions = []
    cursor = core
    for rid in range(parts):
        group = tuple(range(cursor, cursor + size + int(rid < remainder)))
        cursor += len(group)
        regions.append(group)
        g.add_nodes_from(group, layer="regional", region=rid, synthetic=True)
        a = rid * core // parts
        b = rng.choice(sorted(v for v in g[a] if v < core))
        seq = [a, *rng.sample(group, len(group)), b]
        for u, v in zip(seq, seq[1:]):
            link(u, v, "regional_chain", 1_000, 4)
    for i, (u, v) in enumerate(sorted(g.edges()), 1):
        g[u][v]["physical_link_id"] = f"M{i:05d}"
    g.graph.update(name="PHASE5H_SYNTHETIC_MESH", node_count=case.nodes, topology_seed=seed,
                   synthetic=True, backbone_nodes=tuple(range(core)), regions=tuple(regions),
                   use_case="structural_preflight_only")
    return g


def graph_for(case, family):
    check(family in (*FAMILIES, "mesh"), "Unsupported family")
    g = _mesh(case) if family == "mesh" else existing_network(
        case.nodes, case.topology_seed(family), family)
    validate_network(g)
    return g


def inputs(case, family, offers):
    graph = graph_for(case, family)
    demands = bind(case, family, graph, offers)
    h = dict(topology_seed=case.topology_seed(family), template_seed=case.traffic_seed,
             endpoint_seed=case.endpoint_seed(family), edges=graph.number_of_edges(),
             template_sha256=digest([asdict(x) for x in recover_template(graph, demands)]),
             graph_sha256=fingerprint(graph), structural_sha256=fingerprint(graph, structural_only=True),
             request_sha256=stream_digest(demands))
    return graph, demands, h


def routes(graph, demands):
    inv = tuple(generate_pairs(graph, d.source, d.destination, K, LIMIT) for d in demands)
    for d, plans in zip(demands, inv, strict=True):
        check(len(plans) <= K and len({p.candidate_id for p in plans}) == len(plans),
              "Invalid candidate inventory")
        check(all(verify_pair(graph, d.source, d.destination, p) for p in plans),
              "A candidate has an invalid or overlapping working and protection path")
    return inv


def signatures(graph, demands, inv):
    return fingerprint(graph), stream_digest(demands), candidates_digest(inv)
