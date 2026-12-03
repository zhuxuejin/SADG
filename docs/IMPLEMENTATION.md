# SADG Implementation and Configuration

This document describes the SADG implementation, its default configuration, static-extraction capabilities, and experimental interfaces. Detailed model operations, data formats, and evaluation procedures are documented in [Model](MODEL.md), [Data](DATA.md), and [Evaluation](EVALUATION.md).

## Default model and training configuration

- FCG edges run from caller to callee. SANR propagates on reversed edges using unclipped `log(1 + call_count)` weights; EaGAT aggregates incoming neighbors in the original direction.
- Edge-count calibration uses the nearest-rank 95th percentile within each APK. Priors are computed on the complete APK graph and remain fixed after sampling.
- Training samples 32 weighted anchors without replacement, expands incoming neighbors over three hops with fanouts of 10/5/5, and retains all induced edges within a default budget of 1,024 functions.
- The default modes are `anchor_mode='sanr'` and `neighbor_mode='edge'`. `uniform-sampling` makes both draws uniform; `uniform-anchors` changes only anchors. Neither control changes the full-APK priors or the calibrated edge strengths used by the model.
- The encoder uses 128-dimensional instruction embeddings, a bidirectional GRU with 128 hidden units per direction, two CFG layers, three FCG layers, and four full 256-dimensional attention heads whose outputs are averaged.
- Gates affect both attention normalization and message amplitude. Prior-guided readout uses a fixed delta of 6.
- The objective combines class-weighted binary cross-entropy, within-batch positive-negative ranking, and a normalized readout-entropy reward. The ranking and entropy coefficients are 0.1 and 0.01.
- Training uses AdamW, at most 100 epochs, early-stopping patience of 10, gradient clipping at 5, and batch size 8. The validation set selects beta, the checkpoint, and the decision threshold.
- Evaluation encodes the complete recovered graph. Content masking zeros the selected functions' non-padding embeddings before the BiGRU while preserving sequence positions and graph structure.
- Evaluation includes AP, AUROC, MCC, macro-averaged metrics, temperature calibration, and ECE with 15 equal-frequency bins. Operating-point thresholds are selected on the validation set.

## Implementation settings

| Component | Setting or behavior |
| --- | --- |
| Sensitive API list | The researcher supplies a frozen list, whose hash is recorded. A small demonstration list is not treated as the full SuSi taxonomy. |
| Static analyzer | Recovered class-hierarchy dispatch, method-local flow-insensitive type/alias sets, and a versioned finite framework-rule set. Supported calls and unresolved cases are documented in [Data](DATA.md#static-extraction). |
| Feature hashing and embedding composition | Deterministic hashing with 32,768 buckets by default; opcode and type-feature embeddings are averaged to represent each instruction. |
| GRU state at long-block chunk boundaries | Contiguous chunks are encoded with reset states; attention subsequently normalizes over all instruction positions in the complete block. |
| Activations, initialization, and edge ordering | Explicit activations, PyTorch default initialization, and stable ordering; see [Model](MODEL.md). |
| 99th-percentile chunk length | The linear percentile of training-block lengths is rounded upward and capped at 256. |
| Ties in threshold selection | Choose the threshold closest to 0.5, then the higher threshold. Predict malware when `probability >= threshold`. |
| Temperature range | Minimize validation NLL over `T` in `[0.01, 100]`. |
| Temporal splits | Chronological splits default to 70/10/20; rolling windows have separate documented defaults. Save the partition boundaries and APK identities with each experiment. |
| Family splits | Allocate families using explicit seeds and record APK identities. |
| GCN and fixed two-hop controls | Configurable control implementations are described in [Model](MODEL.md). |
| Opcode-XGB and API-LR search spaces | Fit vocabularies on training data and select settings on validation data. Search spaces are recorded in the source and run artifacts. |

## Static extraction capabilities

The built-in extractor processes apktool output or existing Smali. It recovers basic blocks, branch and jump edges, switch edges, conservative exception edges, and invocation sites. Static/direct/super resolution and virtual/interface target expansion use recovered class relationships and local receiver information. Supported framework rules connect specific scheduling sites to compatible recovered `Runnable`, `Callable`, or `Thread` implementations. External calls retain their instruction semantics, but APIs without recovered bodies are not added as FCG nodes.

The resolver uses a finite framework-rule set and method-local type analysis. It does not perform full Android lifecycle, reflection, JNI, or dynamic-loading recovery. Per-site target/rule records make the edge counts inspectable; a source function plus executable-instruction ordinal identifies each site, rather than a DEX byte offset. See [Data](DATA.md#static-extraction) for precise support and [version migration](DATA.md#version-migration) before reusing graphs, tokens, or checkpoints across versions. Graphs from another validated analysis tool can be imported through the common JSON schema.

## Materials and components outside this package

- Independent feature, model, loss and training modules for AppDNA, CorDroid, AndroAnalyzer, ISCMVD and ACE are included under `sadg/external/`. Required resources, published-method ambiguities and Android adaptations are explicitly documented in [External Baselines](EXTERNAL_BASELINES.md). Their addition was checked statically only; it does not establish numerical agreement with the manuscript.
- APK transformation generation, repackaging, signing, installation, and behavioral equivalence checks are not automated here. The `audit` command consumes existing validation records and does not execute APKs.
- Keep prediction files, model checkpoints, partition identities, random seeds, tool versions, and resource measurements as experiment records separate from the source distribution.
- Synthetic fixtures serve software testing only and are labelled separately from real-APK experiment outputs.

## Conditions for paired controls

A standard `plan` selects beta independently for each method. Use `--reference-checkpoint` with the same dataset index, partition, training seed, and node budget to freeze the selected reference beta and other settings. Sampling is determined by `(seed, epoch, APK ID)`, independently of model parameters and batch order. Variants with identical prior, anchor, and neighbor settings receive identical induced graphs at shared epochs. Each partition and seed requires its own reference model.

Changing anchors, neighbor probabilities, or the prior intentionally changes sampling. Such variants do not replay identical sampled graphs. For a fair efficiency comparison, create a reference-based plan containing `sadg` and `uniform-sampling` and retrain both under the same timing and memory policy. Early stopping can produce different training lengths; summaries state the number of completed epochs. See [Workflow](WORKFLOW.md#4-run-method-comparisons-ablations-and-budget-experiments).

## Timing definitions

Fixed feature and prior preparation is separate from epoch training. Each candidate records `history.csv`/`history.jsonl`; the selected candidate's resource summary is copied to `summary.json` under `selected_candidate_resources`. CUDA allocated and reserved peaks use PyTorch's process allocator statistics, with raw bytes and explicit GB/GiB conversions. They exclude validation and are null on CPU. Inactive CUDA cache is cleared and peaks reset before each epoch, outside the training timer; live model and optimizer state remain allocated. These measurements are not whole-device `nvidia-smi` memory usage.

The `profile` command measures loading of extracted graphs, encoding, and graph inference; `cached_graph_load_and_prior_seconds` excludes raw APK extraction. Use `profile-apks` for synchronized serial APK parsing, function encoding, and FCG/readout/decision timing. It reloads and extracts each APK for every attempt without caching function vectors. Model loading and warmup are excluded; OS file caches are not cleared. The `prepare` command records static extraction separately, and its parallel throughput is not serial APK-to-decision latency. See [Evaluation](EVALUATION.md#timing-and-memory-scope) for fields and exclusions.
