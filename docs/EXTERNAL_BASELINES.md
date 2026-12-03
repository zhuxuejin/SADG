# External Baselines: Implementations and Inputs

The package includes independent, paper-specific implementations of AppDNA,
CorDroid, AndroAnalyzer, ISCMVD and ACE. Each has its own representation, model
and training procedure under `sadg/external/`. Shared code handles APK identity,
fixed partitions, evaluation, provenance and training resources. The names below
refer to the identified publications; they do not imply author-released code or
reproduced paper scores. This update was checked statically without importing or
running the project, tests, models, APK analysis or experiments.

## Coverage and required resources

| CLI method | Implemented pipeline | Resource or interpretation boundary |
| --- | --- | --- |
| `appdna` | Complete API call graph, ordered traversal and package-group BKDR hashes, vector cutting, autoencoder, then SVM | The TETC journal version, DOI [10.1109/TETC.2020.3026335](https://doi.org/10.1109/TETC.2020.3026335). Androguard xrefs and a declared synthetic root replace Soot/FlowDroid extraction; complete lifecycle/callback equivalence is not claimed. Pooling/width interpretation and unspecified training settings are recorded. |
| `cordroid` | Contextual function embeddings and sensitive-FCG GCN; 256x256 opcode Markov matrix and EfficientNet-B2; separate branch training, label smoothing and probability fusion | DOI [10.1109/TIFS.2023.3302509](https://doi.org/10.1109/TIFS.2023.3302509). Requires an explicitly supplied crypto-filtered sensitive-API taxonomy. The paper reports 420 APIs without listing them. Caller-context SGNS, pruning rules and GCN settings instantiate details that the paper leaves unspecified. |
| `androanalyzer` | Genuine DAD ASTs, train-fitted Doc2Vec AST2Vec, sensitive ancestor FCG, structural features and GCN/SAGPool | DOI [10.1109/TIFS.2024.3468891](https://doi.org/10.1109/TIFS.2024.3468891). The cited public CamoDroid resource contains 400 names; the default 630-vector reserves one unused sensitive slot for the reported 401st entry. This affects sensitive-graph selection, not just padding. An exact 401-name override can be required. |
| `iscmvd` | Opcode semantic expansion, CodeBERT-initialized OpBERT/MLM, whitening, local LSTM aggregation, global Chebyshev filtering, KDE-updated fusion and attention pooling | DOI [10.1109/TIFS.2025.3539937](https://doi.org/10.1109/TIFS.2025.3539937). The original uses Windows/x86 executables and family classification. This implementation adapts opcode semantics, integrated CFG construction and targets to Android/Dalvik binary detection. It requires raw blocks, audited call sites and a local CodeBERT snapshot. |
| `ace` | `classes.dex` image, contractive convolutional autoencoder, supervised pair objective and classifier with the hierarchical loss | DOI [10.1109/JIOT.2025.3553865](https://doi.org/10.1109/JIOT.2025.3553865). Requires malware-family labels in the training metadata. Padding, activations, SSIM conventions, absent pair groups and other structural/loss ambiguities are explicitly resolved in configuration/provenance. |

Detailed settings and implementation choices:
[AppDNA/CorDroid](external_appdna_cordroid.md),
[AndroAnalyzer](external_androanalyzer.md),
[ISCMVD](external_iscmvd.md), and [ACE](external_ace.md). ACE records its choices in `method.json` and
`provenance.json`. Its default exact Jacobian Frobenius penalty uses disjoint
receptive-field groups for the fixed encoder; selectable Hutchinson mode is an
estimator. Report the selected mode.

API-BoW + LR and Opcode-XGB remain available as `api-lr` and `opcode-xgb` through
`sadg/baselines.py`; SADG's neural controls remain in `sadg/experiments.py`.
APK transformation generation is not included.

## Dependencies

The base package supplies PyTorch, NumPy, SciPy and scikit-learn. The `external`
extra adds `androguard==4.1.3`, `networkx==3.4.2`, `gensim==4.4.0`,
`torchvision>=0.18`, and `transformers>=4.40,<5`. Use compatible PyTorch and
Torchvision CPU/CUDA builds. No model weights or raw APKs are bundled.
ISCMVD loads CodeBERT from local assets without downloading a checkpoint during
training; CorDroid initializes EfficientNet-B2 without pretrained weights.

For a future execution environment, after installing the intended PyTorch build:

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
& $py -m pip install -e '.[external]'
```

This is a usage example, not an installation or execution performed during this
edit. None of the static extractors execute APKs.

## Inputs and direct runs

All methods use the same prepared dataset index and frozen split for APK
identities and labels. AppDNA, CorDroid, AndroAnalyzer and ACE extract their
representations from raw APKs. ISCMVD consumes the dataset's raw Dalvik blocks
and call-site audit; missing audit information is an error. Its integrated graph
conservatively handles untyped normal/exceptional edges and has incomplete
cross-block return links, as documented in the method guide.

`--inputs` accepts a JSON object saved to a file. **Every string value in that
file is treated as a path**, resolved relative to the inputs file; use it only
for resource paths. A shared specification for the five methods can contain:

```json
{
  "apk_manifest": "raw_apks.jsonl",
  "sensitive_api_path": "resources/cordroid_sensitive_apis.json",
  "codebert_dir": "models/codebert-base"
}
```

Optional resource keys include AndroAnalyzer's `taxonomy_path` and ISCMVD's
`opcode_map`. Omit unused optional keys. The CorDroid taxonomy contains full
Dalvik signatures with encryption/decryption APIs already excluded; its default
420-entry count check does not certify equivalence to the authors' unpublished
list. ISCMVD's local directory must include its tokenizer, configuration and
pretrained weights. ACE's malware-family labels belong in the dataset index,
not the inputs path specification.

Each raw manifest JSONL row has this structure (replace the illustrative hash
and path with the actual APK identity):

```json
{"apk_id":"<dataset APK ID>","sha256":"<64 lowercase hexadecimal characters>","label":1,"apk_path":"apks/example.apk"}
```

`apk_id`, SHA-256 and integer label must match the dataset index. APK paths are
resolved relative to the raw manifest; `path` is accepted as an alias for
`apk_path`. The loader verifies the APK bytes against SHA-256. Extraction
failures are recorded and stop the run, preserving the fixed evaluation cohort.

The direct CLI entry point is:

`deterministic=true` in the common neural trainer requests deterministic PyTorch algorithms with warnings where an operation has no deterministic implementation. This is a best-effort setting, not a bitwise reproducibility guarantee. The earlier verified dependency lists do not certify a runtime environment for these new optional components.

```powershell
& $py -m sadg baseline data\cached splits\random_00.json runs\appdna_42 --method appdna --seed 42 --config appdna.json --inputs external_inputs.json
```

Use lowercase identifiers from the coverage table. `--config` contains one
method's configuration object, generally `representation`, `model`, and
`training`; AppDNA additionally supports `autoencoder` and `svm`. Omitting a
section retains that implementation's recorded defaults. AppDNA errors on an
encoded vector longer than its input width unless a wider input or explicit
truncation is configured. No oversized APK is silently omitted.

For example, an AppDNA configuration can contain:

```json
{
  "representation": {"input_dim": 5000, "overflow": "error"},
  "training": {"device": "auto", "epochs": 50, "lr": 0.001},
  "svm": {"candidates": [{"C": 1.0, "kernel": "rbf", "gamma": "scale"}]}
}
```

Vocabulary/embedding fitting uses training APKs only. Checkpoint, candidate,
threshold and temperature decisions use validation data. Test content is first
requested after model selection. The common evaluator writes predictions,
metrics, split identities and provenance; each method also saves its own model
and representation artifacts. Successful direct CLI runs write
`run_complete.json`, so they can be collected along with planned runs.

## Repeated plans and collection

`--external-configs` is a JSON **mapping from method name to a configuration
object**, not to a configuration filename. For example:

```json
{
  "appdna": {"training": {"device": "auto", "epochs": 50}},
  "cordroid": {"training": {"device": "auto", "label_smoothing": 0.1}},
  "androanalyzer": {},
  "iscmvd": {},
  "ace": {}
}
```

The following examples write a plan, later execute it, and collect completed
runs. Supply real resource files and review each method's settings beforehand.

```powershell
& $py -m sadg plan data\cached external_plan.json --splits splits\random_00.json splits\temporal_00.json --variants appdna cordroid androanalyzer iscmvd ace --seeds 42 43 44 --external-configs external_configs.json --external-inputs external_inputs.json
& $py -m sadg run-plan external_plan.json runs\external
& $py -m sadg collect runs\external tables\external_metrics.csv
```

`plan` itself starts no training. Each external task stores
`config.train = {"seed": ..., "budget": null}`, with method settings under
`config.external`. The null budget indicates that SADG's node-sampling budget
does not apply. Plans containing external methods reject `--budgets` and
`--reference-checkpoint`; use a separate SADG control plan for those options.
`--config` on `plan` remains the SADG configuration, while
`--external-configs` supplies the five methods' settings.

`run-plan --resume` skips only completed tasks whose saved configuration matches;
it does not resume interrupted fitting. `collect` recognizes both completed
plan tasks and direct external CLI runs. Method identifiers in collected rows
remain lowercase, including `androanalyzer`. Use the same seed identities and
partitions across compared methods, and average seeds within partitions before
paired bootstrap analysis.

## Resource scopes and imported predictions

Training resource outputs are **not a uniform end-to-end latency measurement**.
AppDNA reports autoencoder training separately from extraction and SVM fitting.
CorDroid separately reports context-embedding, GCN and EfficientNet training.
AndroAnalyzer separates train representation preparation from classifier epochs.
ISCMVD separates OpBERT pretraining, feature preparation and graph classification.
ACE's training includes its hierarchical loss and Jacobian computation; its
feature-loading scope is recorded with the run. Read each output's scope before
comparing times.

CUDA peaks are PyTorch process allocator allocated/reserved bytes, with explicit
GB/GiB conversions. CPU CUDA fields are null. Epoch measurement clears inactive
CUDA cache before timing and measures training before validation; the figures
are not whole-device `nvidia-smi` memory. Source changes and static checks alone
do not establish numerical parity, runtime behavior or detection performance.

Predictions from a separately maintained implementation can still be evaluated:

```powershell
& $py -m sadg evaluate external\validation_predictions.jsonl external\test_predictions.jsonl external\metrics.json --dataset data\cached --split splits\random_00.json
```

Each row needs the exact `apk_id`, integer binary `label`, finite malware
`logit`, and accurate `synthetic` marker. For two-class logits use
`z_malware - z_benign`; probability-only outputs require documented endpoint
clipping and a consistent logit/sigmoid conversion. A family-only classifier's
sum over malware-family probabilities is not a valid benign/malicious score.
The evaluator validates cohort identities, labels, overlap and score validity;
it cannot authenticate the producing architecture. Retain the source revision,
environment, resource hashes, configuration and feature-failure records for
every comparison.
