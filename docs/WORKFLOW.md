# Experiment workflow

This guide covers data preparation, training, evaluation, diagnostics, and result export. See [Implementation details](IMPLEMENTATION.md) for supported functionality and configuration.

Run the commands from the project directory. In PowerShell, select the GPU environment with `$py = '.\.venv-gpu\Scripts\python.exe'` and set `train.device` to `cuda` in the training configuration. For the CPU environment, use `.\.venv\Scripts\python.exe` and set `train.device` to `cpu`. On Linux, replace `& $py` with the environment's `python` executable. Relative paths below use forward slashes, which also work in PowerShell.

## 1. Prepare the manifest and static graphs

`prepare` accepts a CSV or JSONL manifest with one APK per row. A JSONL record has the following form:

```json
{"path":"apks/app.apk","sha256":"REPLACE_WITH_64_HEX_SHA256","package":"REPLACE_WITH_PACKAGE_NAME","certificate":"REPLACE_WITH_CERTIFICATE_FINGERPRINT","timestamp":"2025-01-01T00:00:00Z","family":"REPLACE_WITH_AVCLASS2_FAMILY_OR_EMPTY_FOR_BENIGN","positive_retained_engines":8,"vt_snapshot":"REPLACE_WITH_FROZEN_SNAPSHOT_ID_OR_DATE","source":"AndroZoo"}
```

This is a **format example, not a usable input record**. Supply the actual metadata for each APK. Following the manuscript's collection rule, use the DEX timestamp when applicable and first-seen time as the fallback; an archive extraction time is not a sample timestamp. Certificate fingerprints and family assignments must come from the corresponding analysis. Resolve uncertain labels before creating splits.

The sensitive-API file contains one complete Dalvik method signature per line, for example:

```text
Landroid/telephony/SmsManager;->sendTextMessage(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Landroid/app/PendingIntent;Landroid/app/PendingIntent;)V
```

This signature illustrates the format, not a complete research taxonomy. Prepare and freeze the source/sink list used in the experiment.

```powershell
& $py -m sadg prepare manifest.jsonl sensitive_apis.txt data/graphs --apktool 'C:/tools/apktool.jar' --workers 2
& $py -m sadg cache-tokens data/graphs data/cached
```

Preparation verifies APK byte hashes, excludes ambiguous cases using the configured VT labeling rules, deduplicates by SHA and package/certificate identity, and records exclusions. Extraction failures do not produce placeholder graphs for training. Use `--resume` with unchanged inputs and configuration after an interruption. Preprocessing performs static extraction; it does not install or execute APKs.

For an existing Smali directory:

```powershell
& $py -m sadg extract-smali decoded_apk data/graphs/graphs/one.json --apk-id 'REPLACE_WITH_APK_SHA256' --label 1 --sensitive-apis sensitive_apis.txt --metadata metadata.json
& $py -m sadg index data/graphs
```

An external static analyzer may instead export graph JSON in the format specified in [DATA.md](DATA.md). Sensitive seeds, call counts, and stable function IDs must be extracted from the program, not generated from its label.

## 2. Freeze the evaluation splits

```powershell
& $py -m sadg splits data/cached splits
```

This command creates ten random folds, one chronological split, one family-disjoint split, eight rolling-origin windows, and ten repeated family partitions. Insufficient data, single-class partitions, and missing required family or time metadata cause explicit errors. To generate one split:

```powershell
& $py -m sadg split data/cached splits/chronological.json --protocol chronological --train-fraction .7 --validation-fraction .1 --test-fraction .2
```

Chronological split fractions default to 70/10/20. Define and freeze them before inspecting test predictions. A manually prepared split JSON may be supplied instead; the training code still validates identities and checks for leakage. In the random protocol, validation uses 10% of the development set; the chronological fraction arguments do not change this rule.

## 3. Train SADG and feature baselines

```powershell
& $py -m sadg train data/cached splits/random_00.json runs/sadg_r00 --config configs/paper.json
& $py -m sadg baseline data/cached splits/random_00.json runs/lr_r00 --method api-lr
& $py -m sadg baseline data/cached splits/random_00.json runs/xgb_r00 --method opcode-xgb
```

Each candidate beta receives a separate training run. The candidate and checkpoint are selected using validation macro-F1 before test predictions are generated. Checkpoints store model tensors, configuration, and selection metadata. Each candidate directory contains `history.csv` and `history.jsonl` with training losses, validation scores, epoch timing, and CUDA allocated/reserved memory peaks. The top-level `summary.json` contains `selected_candidate_resources`. Test accuracy must not replace validation performance for model selection.

## 4. Run method comparisons, ablations, and budget experiments

```powershell
& $py -m sadg plan data/cached plans/controls.json --splits splits/random_00.json --variants sadg function-only gat-on-fcg edge-weighted-gcn --config configs/paper.json
& $py -m sadg run-plan plans/controls.json runs/controls
```

`plan` writes a run plan without training; `run-plan` executes it. The latter's `--resume` option skips completed tasks only when their configurations match exactly. It does not restore optimizer state from a partially completed fit; such tasks require a new output directory.

For **matched mechanism comparisons**, first train the complete model on the intended split, then reuse its selected beta and other settings:

```powershell
& $py -m sadg plan data/cached plans/mechanisms.json --splits runs/sadg_r00/split.json --reference-checkpoint runs/sadg_r00/best.pt --seeds 42 --variants normalization-only amplitude-only permuted-gate-input instruction-bag without-cfg without-fcg
& $py -m sadg run-plan plans/mechanisms.json runs/mechanisms
```

The dataset index, split, seed, and budget must match the reference checkpoint. Controls replay the same sampled graphs only when prior, anchor, and neighbor settings are unchanged. The `uniform-anchors`, `permuted-anchors`, and `uniform-sampling` controls intentionally change sampling.

For the **sampling-efficiency comparison**, use the full model's selected beta and retrain both methods under the same measurement policy:

```powershell
& $py -m sadg plan data/cached plans/efficiency.json --splits runs/sadg_r00/split.json --reference-checkpoint runs/sadg_r00/best.pt --seeds 42 --variants sadg uniform-sampling
& $py -m sadg run-plan plans/efficiency.json runs/efficiency
```

Use the reference checkpoint's actual seed in place of `42`; the node budget and other settings are inherited. Both tasks start new training runs at the fixed beta, rather than continuing from the reference weights or comparing against an earlier run's timing. `uniform-sampling` sets `anchor_mode='uniform'` and `neighbor_mode='uniform'`; `uniform-anchors` retains the configured neighbor mode, normally edge-weighted. SANR readout weights and gate inputs remain unchanged.

Read each task's selected candidate `history.csv`/`history.jsonl` and top-level `summary.json` → `selected_candidate_resources`. Do not sum different beta candidates when reporting per-model resource cost. Keep hardware, data, split, seed, budget, and measurement scope matched. See [Evaluation](EVALUATION.md#timing-and-memory-scope) for peak allocated/reserved bytes, GB/GiB conversions, CPU nulls, and cache/validation exclusions.

Other supported variants are `no-readout-prior`, `no-edge-gate`, `uniform-edge-input`, `pwr-only`, `distance-only`, `two-hop-prior`, `mean-cfg-readout`, `norm-only-gcn`, and `fixed-beta`.

```powershell
& $py -m sadg plan data/cached plans/budgets.json --splits splits/random_00.json --variants sadg --budgets 256 384 512 768 1024 1280 1536 1792 2048 --config configs/paper.json
& $py -m sadg run-plan plans/budgets.json runs/budgets
```

Each budget is trained separately; testing still uses the complete recovered graph. Pass all ten split paths to `--splits` for a ten-fold comparison. For repeated distribution-shift evaluations, use the eight rolling windows or ten family partitions with three prespecified training seeds, for example `--seeds 42 43 44`. Use the same seed identities for every method within each partition.

## 5. Evaluate predictions and external methods

The five independent paper-specific baselines can generate predictions with `baseline --method appdna|cordroid|androanalyzer|iscmvd|ace --inputs inputs.json --config method.json`. Their raw APK/resource requirements, adaptations and repeat-plan options are in [EXTERNAL_BASELINES.md](EXTERNAL_BASELINES.md). Method-specific configurations are separate from SADG's `model`/`train` settings. These commands are instructions for later execution; the source-editing task performed no project runs.

```powershell
& $py -m sadg evaluate external/validation.jsonl external/test.jsonl external/metrics.json --dataset data/cached --split splits/random_00.json
```

Prediction rows have the form `{"apk_id":"...","label":1,"logit":0.43,"synthetic":false}`; the values here illustrate the schema. Every method must provide its own model outputs for the same identities, labels, and split. Validation and test identities must be disjoint. Supplying both `--dataset` and `--split` verifies that identities and labels match the specified partition. Renaming SADG predictions does not create results for an external method. See [EXTERNAL_BASELINES.md](EXTERNAL_BASELINES.md) for implementation and import requirements.

```powershell
& $py -m sadg collect runs/controls results/runs.csv
& $py -m sadg bootstrap results/temporal_only.csv results/paired_interval.json --method-a sadg --method-b AndroAnalyzer --seeds 3
```

`collect` gathers completed `run-plan` tasks. The bootstrap command above assumes a separately prepared `temporal_only.csv` containing actual matched results for both named methods; the preceding control plan does not generate AndroAnalyzer predictions. Required columns are `method`, `partition`, `seed`, and `macro_f1`, with optional `protocol`. Analyze protocols and budgets separately. Average the three matched seeds within each partition before resampling partitions. For random folds, `sadg.statistics.fold_summary` computes the equal-weight mean and sample standard deviation of per-fold scores; a metric computed from pooled predictions is a different quantity.

## 6. Measure coverage, masking effects, and timing

```powershell
& $py -m sadg coverage data/cached results/coverage --config runs/sadg_r00/candidate_00/config.json --split splits/random_00.json
& $py -m sadg mask data/cached runs/sadg_r00/best.pt results/mask --split splits/random_00.json --repeats 20 --device cuda
& $py -m sadg profile data/cached runs/sadg_r00/best.pt results/profile --split splits/random_00.json --device cuda
```

Coverage must use the **selected candidate's configuration**. Replace the illustrative `candidate_00` path according to `selection.json`. With `--split`, coverage is measured on training IDs, while masking and profiling use test IDs. This anchor-mechanism diagnostic fixes edge-weighted neighbor expansion for all anchor controls; it is separate from the `uniform-sampling` efficiency comparison. Per-APK and per-draw records are retained, together with comparisons stratified by the realized node count. APKs without nodes at directed distance two or three are not assigned zero coverage for that stratum.

Masking reports signed probability decreases without clipping; random controls are averaged over repeats within each APK. `profile` measures stages from an already extracted graph, not the complete APK recovery pipeline. Set `--device cpu` to run masking and profiling on a CPU.

For **serial raw-APK-to-decision timing**, supply a CSV/JSONL manifest using the same `path`/`sha256` convention as preparation and an explicit binary `label`. The minimal JSONL format is:

```json
{"path":"apks/app.apk","sha256":"REPLACE_WITH_64_HEX_SHA256","label":1}
```

Replace the illustrative hash and path with real inputs. Relative APK paths resolve from the manifest directory; other metadata are optional. If `apk_id` is supplied, it must equal the lowercase SHA-256. The test IDs in an optional `--split` file must use these lowercase hashes. Supply the same frozen sensitive-API list used in training and retain its hash with the experiment records.

```powershell
& $py -m sadg profile-apks profiling_manifest.jsonl runs/sadg_r00/best.pt sensitive_apis.txt results/apk_timing --split splits/random_00.json --device cuda --repeats 3 --warmup 1 --apktool 'C:/tools/apktool.jar' --timeout 600
```

Choose a new output directory. Devices are `cpu` (default), `cuda`, or `auto`; repeats default to 3, warmup to 1, and apktool timeout to 600 seconds. Warmup uses the first APK that completes it and is excluded. The model is loaded before timing; each attempt re-extracts its APK without caching function vectors. The timeout covers only apktool, and OS caches are not cleared.

`timing.csv` contains successful attempts; `timing_attempts.jsonl` and `warmup_attempts.jsonl` retain failures. `timing_scope.json` records boundaries and provenance, and `timing_summary.json` reports counts and successful-attempt means. Parsing, encoding, and FCG/readout times sum to `serial_apk_total_seconds`; the last stage includes CPU score transfer and the threshold decision. Failures are excluded from averages, not replaced by zero latency. See [Evaluation](EVALUATION.md#timing-and-memory-scope) for the complete stage definitions.

## 7. Evaluate code transformations

Generate and validate transformed APKs in a separate isolated environment, then extract their graphs. A `pairs.jsonl` record has the following structure:

```json
{"pair_id":"stable-original-id","condition":"dead-code","intensity":0.1,"label":1,"clean_graph":"clean/a.json","modified_graph":"changed/a.json","valid":true,"checks":{"build":true,"sign":true,"install":true,"behavior":true},"function_mapping":{"Lapp/A;->f()V":"Lapp/A;->f()V"}}
```

The record is a format example; the checks and mappings must reflect actual validation. Retain failed attempts with `valid:false` so valid-transformation yield can be computed. `valid:true` represents researcher-supplied checks; this evaluator does not independently establish behavioral equivalence. Unknown function mappings are not treated as zero Jaccard overlap.

```powershell
& $py -m sadg audit pairs.jsonl runs/sadg_r00/best.pt results/audit --common-cohort --device cuda
```

Use `--common-cohort` for intensity curves so every condition and intensity uses the same valid APK cohort. Otherwise, changes in cohort membership can be mistaken for a transformation effect. Separate yield audits may omit this option, but each clean baseline is still recomputed on exactly its corresponding paired cohort. Use `--device cpu` when CUDA is unavailable.

## 8. Export figures and tables

```powershell
& $py -m sadg plot results/mask/masking_summary.csv results/masking --x fraction --y probability_decrease --series method
& $py -m sadg table results/runs.csv results/comparison.tex
```

Plotting uses the supplied records without adding unmeasured experimental points. Synthetic records retain a visible watermark. Use `--facet protocol` for protocol panels, and aggregate repeated observations at the correct experimental unit before plotting. Check labels, units, and the statistical meaning of error bars before using an export in a manuscript.
