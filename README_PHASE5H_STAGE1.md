# Phase 5H Stage 1 on Windows

Run this development pilot in the existing MPLS-AI project. It checks whether the relative performance of the two frozen PPO policies changes between hierarchical and ladder networks when both receive the same sequence of service requirements. The pilot also compares online minimax and greedy routing. Nothing in this stage fits a model or runs a final test.

## 1. Put the files beside the Phase 5G scripts

Extract the contents of Phase5H_Stage1_AddOn.zip into your project root. If Windows creates a wrapper folder, move its contents up one level. Merge the tests directory and keep all your existing tests. No Phase 5F or Phase 5G file should need replacing.

Open Command Prompt. Use the same Python environment as Phase 5G. Run these commands one line at a time.

```bat
cd /d "C:\Users\Dylan B\Desktop\MPLS AI\MPLS-AI"
dir start_phase5h_stage1.py run_phase5g_stage4.py
dir outputs\phase5g\stage3_FROZEN\freeze_manifest.json
```

All three files should exist. Keep the complete Phase 5F and 5G sources, original Stage 3 protocol, frozen folder and models in place. The scripts use the existing Python, PyTorch, NumPy, NetworkX and pytest installation. Inference uses the CPU. The Phase 5G archives and exploratory reports are unnecessary.

## 2. Run the entire stage

```bat
python start_phase5h_stage1.py
```

The launcher runs 39 focused tests and a preflight at 60, 150, 250 and 500 nodes. It runs the small pilot first, replays all of its candidate checks and compares its decisions to the packaged reference. It then runs the 500-node pilot, verifies the evidence and compares all 48,000 decisions. The default uses two worker processes. Each PAIR_OK line appears after both families and all four policies finish for one stream. The large pilot can be quiet for several minutes.

| Pilot | Topology pairs | Streams per pair | Graph and stream combinations | Policy runs | Decisions |
|---|---:|---:|---:|---:|---:|
| 60 nodes | 2 | 3 | 12 | 48 | 11,520 |
| 500 nodes | 1 | 3 | 6 | 24 | 48,000 |

Look for these lines. Verification should report zero violations for each size.

```text
PHASE5H_REFERENCE_MATCH nodes=60 decisions=11520 role=DEV_ONLY
PHASE5H_REFERENCE_MATCH nodes=500 decisions=48000 role=DEV_ONLY
PHASE5H_STAGE1_COMPLETE role=DEV_ONLY runs=72 decisions=59520 reference_matches=2 replay_500=False
```

The last flag means the launcher used normal verification for the large run. Normal evaluation already checks each choice and rejection using a separate reservation implementation. For a full local feasibility replay, run the launcher with the option below. This also works after completion and reuses both saved pilots.

```bat
python start_phase5h_stage1.py --replay-500
```

For a lower memory footprint add `--workers 1`. To finish only the small pilot first, add `--small-only`. Running the standard command later will check the small results and continue. You can also run your wider project test suite with `python -m pytest -q`. The available source bundle here contained a subset of your earlier project tests.

## 3. Check and keep the evidence

Open the new output directory.

```bat
explorer outputs\phase5h
```

Both stage1_dev_60 and stage1_dev_500 contain the following.

| File | What to look for |
|---|---|
| paired_differences.csv | One row per topology pair. The last column gives the change in the GNN minus MLP gap from hierarchy to ladder, in percentage points. |
| policy_runs.csv | Per-policy admission, offered and accepted priority weights, counts, timing, input fingerprints and checks. Weighted admission here is a fraction. |
| service_rates.csv | Offered and admitted requests, admission percentage within each service and its contribution to total weighted admission. |
| plan.json and completion.json | Study settings, software, consulted source identities, record counts and checksums. |
| pairs folder | Compressed demand templates, mapped endpoints, decisions and reservation summaries. Leave these files intact. |

The separate phase5h_stage1_reference folder contains the supplied Linux pilot results. Keep that folder in the project root for comparison. The launcher writes your Windows results only to outputs\phase5h. Inspect CSV files without saving edits over the originals. Save any working copies elsewhere.

For review, paste the last two PHASE5H_STAGE1_VERIFY_OK lines, both PHASE5H_REFERENCE_MATCH lines and the final PHASE5H_STAGE1_COMPLETE line. If you want to share a table, the 500-node paired_differences.csv is sufficient to start. No archive of earlier phases is needed.

## If something stops

- **Interrupted run.** Wait for the old process to exit, then run the same launcher again. A matching partial pilot resumes from completed stream files. A completed pilot is verified in place. Memory-constrained machines can resume with one worker.
- **Missing module or frozen file.** Confirm the root directory and Python environment. Check the original Phase 5G installation. Preserve the frozen folder.
- **Prior source mismatch or freeze mismatch.** Keep the message and the named paths. Check the original source bytes, including line endings, against your frozen project. Do not edit checksums or regenerate the freeze to clear the error.
- **Different plan, damaged report or reference mismatch.** Preserve both folders. Share the first specific mismatch and the output of the version command below. Different Torch builds can warrant investigation of a decision difference. A mismatch alone does not determine the reason.

```bat
python -c "import sys, networkx, numpy, torch; print(sys.version, networkx.__version__, numpy.__version__, torch.__version__)"
```

## Manual commands for troubleshooting

The launcher already runs these steps. Use individual commands only if you prefer manual execution. Start a pilot only when its output folder is absent. Add `--resume` to a pilot command for an interrupted run with the same design and software. Use verify on completed folders.

```bat
python -m pytest -q tests\test_phase5h_stage1.py
python run_phase5h_stage1.py preflight
python run_phase5h_stage1.py pilot --nodes 60 --pairs 2 --streams 3 --workers 2
python run_phase5h_stage1.py verify --nodes 60 --replay
python compare_phase5h_stage1.py --nodes 60
python run_phase5h_stage1.py pilot --nodes 500 --pairs 1 --streams 3 --workers 2
python run_phase5h_stage1.py verify --nodes 500
python compare_phase5h_stage1.py --nodes 500
```

The optional detailed replay of the larger pilot is `python run_phase5h_stage1.py verify --nodes 500 --replay`. Review PHASE5H_STAGE1_PROTOCOL.md for the design and PHASE5H_STAGE1_VERIFICATION.md for the reference observations. Keep both pilots in the development set permanently.
