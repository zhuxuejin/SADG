# Evaluation and figure export

Metrics are computed from the supplied validation and test predictions. Records marked `synthetic=true` are for software checks and are not research results.

## Prediction interface and separation of validation and test data

```python
from sadg.metrics import evaluate_predictions

validation_rows = [
    {"apk_id": "validation-apk-1", "label": 0, "logit": -1.2, "synthetic": True},
    {"apk_id": "validation-apk-2", "label": 1, "logit": 0.8, "synthetic": True},
]
test_rows = [
    {"apk_id": "test-apk-1", "label": 0, "logit": -0.5, "synthetic": True},
    {"apk_id": "test-apk-2", "label": 1, "logit": 1.1, "synthetic": True},
]
result = evaluate_predictions(validation_rows, test_rows)
```

These values illustrate the interface only. For an experiment, load the model's actual prediction files. APK identities must be unique within each file and disjoint between validation and test. Labels are 0 for benign and 1 for malicious; `logit` is the model output before the sigmoid. The result contains the selected threshold, temperature, test metrics, low-FPR operating points, and sample identities for auditing.

Proportion metrics use the 0–1 scale; MCC uses −1–1. Export functions do not implicitly multiply values by 100. Differences retain the same scale and must be multiplied by 100 explicitly when expressed in percentage points.

## Metric definitions

- `select_threshold(y, scores)` maximizes binary macro-F1 on validation data. It considers every realizable decision boundary between distinct probabilities, including the all-benign decision. Sorting takes O(n log n). Tied probabilities move across the threshold together; an APK is classified as malicious when `score >= threshold`. Tied optima are resolved by choosing the threshold closest to 0.5, then the higher threshold.
- `compute_metrics(y, scores, threshold)` returns accuracy, macro precision/recall/F1, MCC, AUROC, average precision (AP, stored as `auprc`), and the complete confusion matrix. Macro averages always include both classes. Undefined per-class precision/recall/F1 values are set to zero; MCC is zero when its denominator is zero. For a single-class test set, AUROC and AP are returned as `null` with an explanation.
- `fit_temperature(y, logits)` minimizes binary cross-entropy NLL on validation data only. The positive temperature is restricted to [0.01, 100] for numerical stability. The fitted temperature is used for test calibration metrics. Threshold selection and operating points use the original sigmoid probabilities, so calibrated and uncalibrated probability scales are not mixed.
- `expected_calibration_error(y, probabilities, bins=15)` sorts samples by malicious-class probability and divides them into up to 15 bins of approximately equal size. With fewer than 15 samples, each sample forms a bin. Within each bin, it compares the mean malicious probability with the malicious-label frequency and weights the difference by the bin's sample fraction. Tied probabilities retain input order and can span bins; use a fixed APK order. This is positive-class probability ECE, not predicted-class confidence ECE.
- `threshold_at_fpr(y, scores, target)` selects the most permissive threshold whose empirical validation FPR does not exceed the target. The allowed false-positive count is `floor(target * n_benign)`. A tied-score group is excluded in full if accepting it would exceed that count; the routine does not interpolate ROC points. With fewer than 1,000 benign validation samples, a 0.1% target permits no false positives. Report the resulting test FPR and TPR rather than substituting the validation target. The threshold is undefined when validation contains no benign samples.

`evaluate_predictions` confines these selection steps to validation data and then computes test metrics. It also reports actual test FPR/TPR for validation targets of 0.1% and 1%. Samples used for training or checkpoint selection must not appear in the test predictions.

## Statistics across folds and partitions

```python
from sadg.statistics import fold_summary, paired_bootstrap

# Per-fold scores from one random protocol; equal weights and sample SD (ddof=1).
summary = fold_summary(fold_macro_f1_values)

# Each measured row contains method, partition, seed, and macro_f1.
comparison = paired_bootstrap(
    measured_rows, method_a="SADG", method_b="AndroAnalyzer",
    metric="macro_f1", expected_seeds=[42, 43, 44],
    replicates=10000, seed=42,
)
```

The variables in this example must contain measured results, and method names must match their row values exactly. The routine first averages training seeds within each partition, then resamples the common partition identities as pairs. Training seeds are not treated as independent test populations. The default is 10,000 resamples with a percentile 95% confidence interval.

Both methods must have exactly the same partitions and seed identities, with the same seed set in every partition. Missing, duplicate, or mismatched entries raise errors rather than being silently discarded. At least two partitions are required to estimate between-partition uncertainty. Analyze chronological and family-disjoint protocols separately; mixed values in a supplied `protocol` field are rejected. For random ten-fold evaluation, report the sample standard deviation of one score per fold, not a single score calculated from pooled predictions.

The default `expected_seeds=3` checks the number of seeds. Passing a sequence additionally checks their exact identities. The data-management workflow must verify that each common partition contains the same APKs for both methods; a matching partition name alone does not establish sample identity.

## Line plots, bar charts, and tables

`sadg.reporting.plot_csv` exports a CSV of measured values to PNG, vector PDF, and a `.provenance.json` file containing the input SHA256. It supports `kind='line'/'bar'`, `x` and `y` columns, `series` groups, `facet` panels, and an `error` column. The supplied error values determine whether bars represent SD, SE, or confidence intervals; state that meaning in the figure caption.

Line plots connect only the supplied points, without smoothing or adding intermediate experimental observations. Duplicate x values within a series and panel raise an error; aggregate repeated experiments explicitly before plotting. Bars for nonnegative quantities start at zero.

```python
from sadg.reporting import plot_csv, export_table

export_table(measured_rows, "results/ablation.csv")
plot_csv("results/budget.csv", "results/budget", x="budget", y="macro_f1",
         series="method", facet="protocol", error="std",
         x_label="Training node budget", y_label="Macro-F1")
export_table(measured_rows, "results/table.tex", columns=["method", "macro_f1"])
```

LaTeX export produces a `booktabs` table fragment and does not insert it into a manuscript. If any input row is marked `synthetic=true`, plots receive a visible watermark, LaTeX includes a notice, and CSV/JSON retain the flag. Software-check outputs must not be relabeled as research results; those require actual data, training, and evaluation under the stated protocol.

## Baseline and diagnostic conventions

### Feature baselines

`API-BoW + LR` counts call targets outside the APK's set of recovered function bodies: external or bodyless APIs at the graph-recovery boundary. Calls to recovered internal methods are not API vocabulary items. Third-party references without recovered bodies may still enter the vocabulary. Keep this boundary consistent with the selected extractor. Opcode-XGB n-grams do not cross basic-block or function boundaries.

Vocabulary fitting uses training data only; hyperparameters and thresholds are selected on validation data. Baseline probabilities are stored as logits and recovered through a float64 sigmoid so threshold selection and final evaluation use the same numerical scale.

### Function-content masking

`mask_graph` uses the complete graph and its original prior. Rankings are computed once before masking; function representations and predictions are recomputed for each mask. Mask fractions use the ceiling of the corresponding function count, so methods need not mask equal numbers of instructions. Outputs retain signed probability decreases and actual instruction counts. An explicitly empty APK list raises an error rather than selecting all samples.

### Paired code transformations

A `pair_id` must refer to the same original graph path and label under all conditions. An original graph cannot be counted repeatedly under different identities. With a common cohort, every condition must record the same attempted identities, including failed transformations as `valid=false`; omitting failures prevents correct yield calculation. The `build/sign/install/behavior` checks are supplied by the researcher's isolated validation process. This evaluator neither executes APKs nor independently verifies those checks.

Function mappings must be one-to-one and refer to functions present in the corresponding graphs. If a function in the original graph's top 10% has no mapping, that pair's Jaccard value is `null` with an explanation. Unknown mappings are not interpreted as complete instability. Summaries retain `n_jaccard_evaluable` and per-pair mapping coverage. Functions introduced by the transformation can enter the transformed top-10% set and therefore affect overlap for evaluable pairs.

### Timing and memory scope

**Training resources.** Each candidate directory contains `history.csv` and `history.jsonl`. Per-epoch `train_seconds` includes graph/prior loading, sampling, encoding, forward/backward passes, gradient clipping, and optimizer steps. It excludes preprocessing, validation, checkpoint writing, and epoch-start cache clearing. Before every CUDA epoch, previous batch outputs and gradients are released, the device is synchronized, inactive allocator cache is cleared, and peaks are reset. Live model and optimizer allocations remain. Measurement ends before validation.

| Per-epoch field | Meaning |
| --- | --- |
| `cuda_peak_allocated_bytes` | Peak live allocations tracked by the PyTorch CUDA allocator, including model, optimizer, gradients, and batch intermediates |
| `cuda_peak_reserved_bytes` | Peak allocator-reserved memory, including cache and fragmentation |
| `cuda_peak_allocated_gb` / `cuda_peak_reserved_gb` | Corresponding bytes divided by 1,000,000,000 |
| `cuda_peak_allocated_gib` / `cuda_peak_reserved_gib` | Corresponding bytes divided by 1,073,741,824 |

These are process allocator measurements, not whole-device `nvidia-smi` usage. CPU CUDA-memory values are `null` in JSONL/JSON and blank in CSV; host memory is not measured. Specify allocated versus reserved and GB versus GiB when reporting a peak.

Use the validation-selected candidate's history, identified by `selection.json`, and the top-level `summary.json` field `selected_candidate_resources`. Its `mean_epoch_train_seconds`, `total_train_seconds`, and `max_cuda_peak_allocated_bytes` / `max_cuda_peak_reserved_bytes` summarize all completed training epochs of that candidate, not just its best-checkpoint epoch or the sum of beta-search candidates. Converted `_gb`/`_gib` fields, `epochs_completed`, and measurement scope accompany the summary. For the sampling-efficiency comparison, fix the full model's selected beta with `--reference-checkpoint`, use the same hardware, dataset, partition, seed, budget, and training settings, and retrain both `sadg` and `uniform-sampling`. The latter changes anchor and neighbor draws; `uniform-anchors` changes anchors only.

**Cached-graph profiling.** `profile` starts from extracted graphs. Its first stage, `cached_graph_load_and_prior_seconds`, measures loading, tokenization where needed, and priors, excluding APK disassembly. Warmup is excluded and GPU boundaries are synchronized.

**Raw-APK profiling.** `profile-apks` starts from a CSV/JSONL manifest with `path`, `sha256`, and `label` (0 or 1). Other metadata are optional; relative paths resolve from the manifest directory. APK IDs are lowercase SHA-256 strings. If supplied, `--split` selects its `test` IDs, which must use those hashes. Use the experiment's frozen sensitive-API list: its hash is recorded, but the checkpoint does not bind a training taxonomy, so `taxonomy_matches_training_verified` is false.

Every attempt performs fresh static extraction and full-graph inference without cached function vectors. With defaults `--repeats 3 --warmup 1`, the first APK that completes warmup supplies the excluded warmup; failures are recorded separately. Model, manifest, and taxonomy loading are outside the measured stages. GPU boundaries are synchronized, and each successful row satisfies:

`parsing_seconds + encoding_seconds + fcg_readout_seconds = serial_apk_total_seconds`

- `parsing_seconds`: APK hash verification, disassembly, CFG/FCG construction, graph validation/JSON I/O, fixed tokenization, and prior computation; extractor-internal temporary cleanup is included.
- `encoding_seconds`: instruction tensor transfer and trainable IE-CFG function encoding.
- `fcg_readout_seconds`: edge/prior tensor transfer, FCG propagation, readout, classifier, CPU score transfer, and threshold decision.

Logging and the outer profiling temporary-directory setup/cleanup are excluded. OS file caches are not cleared, so fresh extraction does not imply cold disk-cache timing. `--timeout` applies only to the apktool subprocess, not parsing or model inference. Profiling statically decodes APKs and does not install or execute them.

Outputs are `timing.csv` (successful attempts, created when any succeed), `timing_attempts.jsonl` (all measured attempts), `warmup_attempts.jsonl`, `timing_scope.json`, and `timing_summary.json`. Failed attempts retain stage/error information and do not enter mean timing values; summaries also report attempted, failed, and not-attempted counts. Compare matched APK cohorts and report failures alongside latency. See [Workflow](WORKFLOW.md#6-measure-coverage-masking-effects-and-timing) for commands.
