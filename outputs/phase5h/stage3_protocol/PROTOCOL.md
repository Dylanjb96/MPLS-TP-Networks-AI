# Phase 5H Stage 3 | Prospective matched-network evaluation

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
