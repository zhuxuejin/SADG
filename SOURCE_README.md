# SADG: Android Malware Detection

This repository implements SADG, combining instruction-enhanced function control-flow graphs with sensitivity-guided learning on an application function-call graph. It includes static graph extraction, model training, evaluation, controlled comparisons, and diagnostic tools.

See [Implementation details](docs/IMPLEMENTATION.md) for model settings, static extraction, paired controls, and timing definitions.

## Contents

| Component | Available functionality |
| --- | --- |
| Input processing | APK/Smali extraction, function CFGs, hierarchy- and local-type-based FCGs with supported framework dispatch, sensitive-API seeds, token caching, and duplicate checks |
| SADG model | SANR priors and sampling, IE-CFG encoding, EaGAT propagation, prior-aware readout, and joint losses |
| Training | AdamW, gradient clipping, early stopping, validation-based model and threshold selection, and full-graph evaluation |
| Evaluation | Random, chronological, and family-disjoint partitions; repeated shift partitions; paired bootstrap; calibration and operating points |
| Comparisons | API-BoW + LR, Opcode-XGB, controlled neural variants, five independent paper-specific baseline implementations, and prediction import |
| Diagnostics | Sampling coverage, function-content masking, stage timing, and evaluation of externally validated transformed pairs |
| Outputs | Predictions and metrics, model checkpoints, CSV/JSON records, and PDF/PNG/LaTeX exports |

AppDNA, CorDroid, AndroAnalyzer, ISCMVD, and ACE have separate feature pipelines, models, and training entry points. Their published-method coverage, required resources and explicit implementation choices are described in [External baselines](docs/EXTERNAL_BASELINES.md). These additions were edited and checked statically; no baseline training, tests, APK analysis or reproduced numerical results are claimed by this update. APK transformation generation remains outside this package; see [Evaluation](docs/EVALUATION.md).

Call resolution records the invocation site and the rule for each recovered target. Its framework support is an explicit, finite set of scheduling rules; it does not implement complete Android lifecycle or reflection analysis. The [extraction scope and version-migration instructions](docs/DATA.md#static-extraction) describe the supported behavior and how to rebuild earlier graphs, token caches, and models.

## Installation

Run commands from the repository root. The package requires Python 3.10–3.12. APK extraction also requires Java and a separately supplied apktool executable or JAR; these are not bundled. Record the versions used for each experiment.

### Windows with an NVIDIA GPU

Use 64-bit Python 3.12 and an NVIDIA driver compatible with CUDA 12.8:

```powershell
.\setup_gpu.ps1 -Python 'C:\path\to\python.exe'
$py = '.\.venv-gpu\Scripts\python.exe'
& $py -X utf8 -m sadg --help
& $py -X utf8 -m pytest -q
```

The setup script creates `.venv-gpu`, installs the CUDA PyTorch wheel from the official source with SHA256 verification, installs the listed dependencies, and checks a CUDA computation. It does not install or change the GPU driver. The dependency list is [requirements-verified-gpu.txt](requirements-verified-gpu.txt).

To require GPU training, copy `configs/paper.json` to a separate configuration and set `train.device` to `"cuda"`. Training will then fail explicitly if CUDA is unavailable. The default `"auto"` selects CUDA when available and otherwise uses CPU. APK extraction and the feature-based baselines run on CPU.

### CPU and other platforms

On Windows, run `setup_cpu.ps1 -Python 'C:\path\to\python.exe'` and use `.venv\Scripts\python.exe`. This convenience script installs a current CPU PyTorch build; [requirements-verified-cpu.txt](requirements-verified-cpu.txt) records a separate pinned Windows dependency set.

On Linux, create and activate a virtual environment with a supported Python version, install a PyTorch build appropriate for the intended CPU or CUDA device, and install the package:

```bash
python -m pip install -e '.[test,xgb,apk-smoke]'
python -m sadg --help
python -m pytest -q
```

The Windows dependency lists are not platform-independent environment locks. The `xgb` extra enables Opcode-XGB; `apk-smoke` installs the optional certificate-parsing dependency.

The five paper-specific baselines use the optional `external` extra, which adds Androguard, NetworkX, Gensim, Torchvision and Transformers. The installation command below is for a future execution environment; use mutually compatible PyTorch/Torchvision builds for the selected CPU or CUDA device:

```powershell
& $py -m pip install -e '.[external]'
```

## Check the pipeline

The following command uses synthetic fixtures and runs a small CPU training and evaluation workflow. Choose a new output directory for each run:

```powershell
& $py -m sadg smoke runs\synthetic_check
```

For the Windows CPU environment, `run_smoke.ps1` provides the same check with a fresh output directory. Synthetic outputs are labelled and do not represent manuscript results. This check tests software execution, not detection performance on real APKs.

## Prepare data and train

Supply APKs and a manifest containing their hashes, labels and label provenance, application identity metadata, timestamps, and malware family tags. The `prepare` command uses a frozen VirusTotal snapshot supplied in the manifest; it does not query VirusTotal or infer labels from directory names. Also supply a fixed sensitive-API list. See [Data format and preparation](docs/DATA.md) for the required fields and graph import format.

The following PowerShell commands illustrate the workflow. Replace the input paths and use a configuration with `train.device="cuda"` when GPU training is required:

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
& $py -m sadg prepare manifest.jsonl sensitive_apis.txt data\graphs --apktool 'C:\tools\apktool.jar'
& $py -m sadg cache-tokens data\graphs data\cached
& $py -m sadg splits data\cached splits
& $py -m sadg train data\cached splits\random_00.json runs\random_00 --config configs\paper.json
```

`splits` generates all supported partition families and therefore requires sufficient timestamp and family metadata. Use `split` when only one protocol is needed.

Training saves the selected checkpoint, configuration and selection records, validation/test predictions, metrics, split identities, and input provenance. Each candidate's `history.csv` and `history.jsonl` record epoch timing and CUDA allocated/reserved memory peaks; the top-level `summary.json` exposes `selected_candidate_resources` for the validation-selected candidate. CPU CUDA-memory fields are null.

For the efficiency comparison, `uniform-sampling` uses uniform anchors and uniform neighbors; `uniform-anchors` changes anchors only. Use a shared `--reference-checkpoint` to fix beta, data, seed, budget, and other settings, then retrain both `sadg` and `uniform-sampling` under the same measurement procedure. The [Workflow guide](docs/WORKFLOW.md#4-run-method-comparisons-ablations-and-budget-experiments) provides the plan commands.

`profile` measures already extracted graphs. `profile-apks` measures serial raw-APK parsing, encoding, and full-graph decision stages, with fresh static extraction for each attempt and no cached function vectors. See [timing definitions](docs/EVALUATION.md#timing-and-memory-scope) and the [profiling workflow](docs/WORKFLOW.md#6-measure-coverage-masking-effects-and-timing) for inputs, outputs, and measurement boundaries.

## Paper-specific baselines

Use lowercase identifiers `appdna`, `cordroid`, `androanalyzer`, `iscmvd`, and `ace` with `baseline --method`. A direct CLI run, for example, is:

```powershell
& $py -m sadg baseline data\cached splits\random_00.json runs\appdna_42 --method appdna --seed 42 --config appdna.json --inputs external_inputs.json
```

`--config` contains that method's settings; `--inputs` contains paths to its input resources. AppDNA, CorDroid, AndroAnalyzer and ACE read matched raw APKs through a manifest. CorDroid needs a supplied crypto-filtered sensitive-API taxonomy (the paper's 420 entries are not enumerated). AndroAnalyzer bundles the cited public 400-name list with an explicit reserved slot for the paper's reported 401st entry. ISCMVD uses audited Dalvik graph caches and a local CodeBERT snapshot; it is an Android adaptation of a Windows/x86 method. ACE needs malware-family metadata for its training-pair objective. These distinctions and configuration examples are detailed in [External baselines](docs/EXTERNAL_BASELINES.md).

Repeated comparisons use `plan --external-configs` and `--external-inputs`, then `run-plan`. External tasks have `budget: null`; plans containing them do not accept SADG's `--budgets` or `--reference-checkpoint`. Both direct CLI and planned runs write `run_complete.json` for `collect`. Resource outputs describe each implementation's measured training stages, not a uniform end-to-end APK latency.

## Documentation

- [Implementation details and scope](docs/IMPLEMENTATION.md)
- [Data formats, extraction, deduplication, and partitions](docs/DATA.md)
- [Model equations and implementation details](docs/MODEL.md)
- [Evaluation, statistics, and output formats](docs/EVALUATION.md)
- [Commands for training, comparisons, and diagnostics](docs/WORKFLOW.md)
- [External baseline implementation status and integration](docs/EXTERNAL_BASELINES.md)

## Source distribution

To create a source-only archive, choose a destination that does not already exist:

```powershell
& $py -m tools.package_source --output ..\SADG_source_submission.zip
```

The archive contains source files, tests, configurations, English documentation, and the license. It excludes APKs, model weights, historical experiment outputs, local environments, caches, and internal task notes. Experiment records should be maintained separately from this source archive.

## License

The source code and accompanying documentation are distributed under the [MIT License](LICENSE). Third-party dependencies, datasets, and externally obtained implementations retain their own licenses and access terms.
