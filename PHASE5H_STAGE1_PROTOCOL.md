# Phase 5H Stage 1 | Matched traffic across network families

**Status** Development protocol and pilot record, version PHASE5H_STAGE1_DEV_V1. The pilot outcomes have been seen. This document does not register a confirmatory experiment.

## Question and scope

When two network families receive the same sequence of service requirements, how does the weighted admission difference between the frozen GNN-PPO and MLP-PPO policies change from a hierarchical network to a corridor ladder?

Earlier evaluation matched each policy's inputs within a network. Drawing endpoints from a graph-dependent population could change the random draws that defined later requests across networks. This pilot draws the entire sequence of traffic attributes before mapping any endpoints. The comparison controls the offered template. Distances, actual endpoints, route diversity, regional sizes, capacities and bottlenecks can still differ. The pilot cannot isolate a single causal feature of network geometry.

## Development design

- Preflight uses pair 0 at 60, 150, 250 and 500 nodes. The mesh with regional chains has structural checks only. It receives no traffic or scores. Any later unseen-family evaluation needs fresh graphs.
- Two 60-node pairs and one 500-node pair each receive three dedicated streams. A pair contains one independently generated graph of each family. A graph stays fixed across its three streams. Sizes are reported separately.
- There are four dynamic requests per node. Request i arrives at tick i, starting at zero. Holding time is selected uniformly from 15%, 35%, 60%, 100% and 150% of the request count, rounded to the nearest tick with a one-tick minimum. Expired services are released before the next decision. Time is synthetic.
- The six service classes retain the original traffic assumptions. A bandwidth is drawn uniformly from the options in its row. All priorities and bandwidths are simulation parameters.

| Service | Draw probability | Priority weight | Possible Mbps |
|---|---:|---:|---|
| Signalling and control | 19% | 5 | 5, 10, 20 |
| Operational voice | 16% | 5 | 2, 5, 10 |
| Level crossing | 16% | 5 | 5, 10, 20 |
| OCS control | 14% | 3 | 10, 25, 50 |
| CCTV video | 23% | 2 | 50, 100, 200 |
| Passenger information | 12% | 1 | 25, 50, 100 |

A single sequence fixes every request ID, arrival, expiry, service class, priority, bandwidth and endpoint role. Role probabilities are 42% within a region, 34% from a region to the backbone and 24% between different regions. Actual endpoint IDs are drawn separately in each graph. Reconstructing the role from the realised endpoints must recover the same template for both graphs. Within each graph and stream every policy sees identical ordered demands and candidate routes. Its subsequent reservations depend on its own earlier choices.

## Data separation

For size index j in the ordered list (60, 150, 250, 500), starting at zero, define b = 100j + pair. Only development pairs 1 to 20 and stream indices s = 0, 1, 2 are available to the pilot. The launcher fixes the small designs above. Family index f is 0 for hierarchy and 1 for ladder. Mesh index 2 is available for topology preflight alone.

| Generator | Seed |
|---|---|
| Network | 5,810,000 + 3b + f |
| Shared traffic template | 5,820,000 + 3b + s |
| Actual endpoints | 5,830,000 + 6b + 2s + f |

These development ranges are separate from the Phase 5F and 5G final seeds. The add-on has no command to train, tune, select, or evaluate a new held-out set. It uses the original Phase 5G freeze and code. Earlier evaluation output folders are unnecessary. All pilot IDs, including any extra development pairs, remain ineligible for later independent confirmation.

## Routing and capacity assumptions

At most 40 working paths are considered. For a working path the search removes its physical links before seeking a backup. Keep at most six distinct protected pairs. The symmetric capacity model retains 10% headroom. It checks the intact network and each single physical-link failure. A service whose working path encounters the failed link uses its backup in that scenario. Other services retain their working paths. Requests are admitted whenever a feasible candidate exists.

| Policy | Decision |
|---|---|
| GNN-PPO | Frozen Phase 5G graph model, seed 27, episode 48. |
| MLP-PPO | Frozen Phase 5G feed-forward model, seed 17, episode 24. |
| Scenario minimax | Enumerates feasible candidates for this request. Minimises peak utilisation, then incremental squared utilisation, then footprint and path ordering. |
| Greedy | Uses the first feasible candidate in the common ordering. |

The full freeze is checked, including the archived artifacts. The older C policy loads through the original dispatcher but does not enter the four-policy comparison. The optimisation benchmark uses present information and optimises one decision within a bounded candidate set. No policy has access to future requests. No new learning algorithm or ablation runs in Stage 1.

## Measurements

For each policy, family, pair and stream, weighted admission A = sum of priorities of admitted requests divided by sum of priorities offered. Ordinary admission gives equal weight to all requests. Within-class rates divide admitted class counts by offered class counts. A class's weighted contribution is 100 times admitted class weight divided by total offered weight across classes. Contributions sum to 100A.

For one family and stream, compute 100 × (A_GNN − A_MLP) in percentage points. For each topology pair, average these gaps over its three streams separately by family. Subtract the hierarchical mean gap from the ladder mean gap. A negative value means that the graph model fares relatively worse on the ladder. It need not lose to MLP on both families. The table also gives within-family GNN differences against minimax and greedy. Preserve the topology pair as the unit for any later uncertainty analysis. Request or stream counts cannot substitute for independent pairs.

Candidate generation time is shared and repeated as a field for each policy in a cohort. Count it once per cohort. Timing on a shared CPU is descriptive. These measurements do not measure switch-over latency.

## Checks and boundaries

The pilot checks the frozen source and checkpoint hashes, template equality, common within-graph inputs, protected paths and decision consistency. The existing capacity oracle checks every selected candidate and every rejection. A failure stops the run, so a completed zero-violation count is a conditional consistency result. Normal verification reconstructs graphs, requests and all reports, then checks them against the saved files and hashes. Full replay also regenerates all candidate inventories, re-evaluates feasibility of every candidate, checks feasible counts, first feasible and selected routes, and matches the terminal reservation digest. It does not retrain a policy. The reference comparison checks decisions and states across runs, ignoring runtime and neural probability differences.

The model studies synthetic protected provisioning. It does not reproduce an operator network, model dual failures or shared physical risks beyond a single link, integrate with TXCare, verify a vendor algorithm, demonstrate protection switching, or establish operational safety. Record engineer and supervisor feedback separately before making railway-specific claims.

## Before any later confirmatory study

Choose the primary comparison, precision target, topology-pair count, interval procedure and secondary comparison rules in writing. An initial design of 20 new 500-node pairs with three streams and four policies would entail 480 policy runs. The current single large pair cannot estimate between-pair variation. Assess precision on separate development pairs before fixing that count. If training changes are proposed, reserve disjoint training and validation data and keep variation across training seeds visible. Freeze all choices and reserve genuinely new evaluation graphs, templates and endpoint draws before looking at outcomes. Preserve the original Phase 5F and Phase 5G results.
