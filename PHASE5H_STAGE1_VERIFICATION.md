# Phase 5H Stage 1 | Reference verification

**Development results only.** The reference tests used the supplied Phase 5F and 5G source files, Stage 3 freeze and released Stage 4 evaluator on Linux x86-64, CPython 3.12.16, NetworkX 3.5, NumPy 2.2.6 and PyTorch 2.7.1+cpu. The user's Windows 3.11.9 environment remains a separate reproducibility check. No earlier held-out result files are inputs to this pilot.

## Software checks

- 39 focused tests passed. They cover separate random-number sequences, generation at four sizes, endpoint recovery, candidate validity, source and model identity, paired contrasts, missing files, altered traces, changed configuration, protected-path replay, write protection and restart.
- 191 tests passed together in the supplied test bundle. This includes the 39 new tests and 152 earlier Phase 5F and 5G tests. Earlier project phases were outside this bundle.
- All preflight sizes passed. The reference fingerprint is `d857b2135f6047ec2bab6ad00680ec1b238562062f1f9909679840d1e6e75e8b`. This fingerprint covers the preflight inputs, sample inventories and mesh structure. The separate comparison command checks actual policy decisions.

| Nodes | Matched requests | Hierarchical links | Ladder links | Mesh links, structure only |
|---:|---:|---:|---:|---:|
| 60 | 240 | 76 | 71 | 72 |
| 150 | 600 | 187 | 175 | 178 |
| 250 | 1,000 | 311 | 291 | 307 |
| 500 | 2,000 | 613 | 583 | 622 |

## Pilot verification

| Nodes | Pairs | Matched streams | Graph cohorts | Runs | Decisions | Recorded capacity violations |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 2 | 6 | 12 | 48 | 11,520 | 0 |
| 500 | 1 | 3 | 6 | 24 | 48,000 | 0 |

All nine matched streams were checked again with the full candidate replay. At 500 nodes, the three streams were replayed in parallel using the same per-stream verification function as the replay command. Ordinary verification regenerated the reports and checked their hashes. A separate calculation read the raw saved decisions and reconstructed every weighted score, service count and paired difference. It checked the 7,440 template entries against all eight policy and family combinations per stream, covering 59,520 decisions. These decisions are repeated and dependent observations.

Each family received 1,382 CCTV requests, 1,059 signalling and control requests, 962 level crossing requests, 942 operational voice requests, 886 OCS control requests and 769 passenger information requests in the 500-node pilot. Their total is 6,000. The graphs and endpoints are distinct.

## Descriptive results

Entries are equal-weight means of per-stream weighted admission percentages. Gaps use the unrounded scores. Three streams are used for each topology pair.

| Size and family | GNN-PPO | MLP-PPO | Minimax | Greedy | GNN minus MLP, pp |
|---|---:|---:|---:|---:|---:|
| 60 hierarchical | 94.444% | 94.935% | 95.395% | 94.935% | −0.491 |
| 60 ladder | 89.829% | 90.979% | 90.391% | 90.979% | −1.149 |
| 500 hierarchical | 91.569% | 89.140% | 91.207% | 89.150% | +2.429 |
| 500 ladder | 86.656% | 87.330% | 87.676% | 87.330% | −0.674 |

| Size | Topology pair | Hierarchical gap, pp | Ladder gap, pp | Ladder minus hierarchical gap, pp |
|---|---:|---:|---:|---:|
| 60 | 1 | +0.276 | +0.039 | −0.237 |
| 60 | 2 | −1.259 | −2.338 | −1.079 |
| 500 | 1 | +2.429 | −0.674 | −3.104 |

At 500 nodes, the relative ordering changed even under the shared service template. Only one large pair was evaluated. Its three streams cannot support an estimate of between-pair variation, a generalisation claim or a significance test. These results validate a comparison procedure. Both sizes remain development-only. Reserve new graphs and requests for any later confirmatory study.

## Reproducibility

The reference folder contains both plans, completion receipts, 9 compressed pair records and 6 CSV files. Each plan records the frozen manifest identity, evaluated checkpoint identities, dependencies, software and running configuration. Each completion file contains the plan, pair and table digests. Source and completion integrity checks are designed to detect unintended drift.

`compare_phase5h_stage1.py` verifies both result trees before comparing the same plans apart from environment metadata. It tests the shared templates, graph and route inventory fingerprints, endpoints, candidate counts, admissions, chosen route indices and identifiers, feasible counts, greedy indices, overrides, state digests and terminal oracle digests. The comparison excludes elapsed time and floating-point model probabilities. Preserve evidence if the first divergent decision is reported.
