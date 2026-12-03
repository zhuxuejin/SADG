# Data, Static Extraction, and Evaluation Splits

Experiments use APKs, extracted graphs, split manifests, and trained weights supplied through the data and training workflow. Generated toy graphs are for software verification only and retain `synthetic: true` in both their index entries and graph metadata. They are not research results.

## Graph schema

A dataset consists of an `index.jsonl` file and one JSON graph file per APK. `GraphDataset` reads the index at initialization and loads individual graphs on access. It does not keep the entire APK dataset or learned function representations in memory.

The following example illustrates the schema. Placeholder metadata must be replaced with actual values before constructing evaluation splits.

```json
{
  "schema_version": 1,
  "apk_id": "stable-application-id",
  "label": 1,
  "metadata": {
    "sha256": "<actual 64-character hexadecimal APK SHA-256>",
    "package": "org.example.app",
    "certificate": "<actual signing-certificate fingerprint>",
    "timestamp": "2024-03-01T00:00:00+00:00",
    "timestamp_source": "dex-date-or-first-seen",
    "family": "<actual normalized AVClass2 family name>",
    "synthetic": false
  },
  "functions": [
    {
      "function_id": "Lorg/example/app/Main;->run()V",
      "blocks": [["const/4 v0, 0x1", "return-void"]],
      "register_aliases": {"p0": "v1"},
      "edges": [],
      "sensitive": false
    }
  ],
  "calls": []
}
```

The APK `sha256` identifies the original APK bytes. The separate `graph_sha256` field verifies the contents of the JSON graph file. `build_index(dataset_dir, graph_paths, feature_buckets=32768)` validates graphs and writes relative paths and content hashes to the index. Regenerate the index after changing graph contents so that input changes remain detectable during training.

The `functions` list contains functions with nonempty bodies, including recovered application and third-party library code. Each entry in `blocks` is a basic block containing an ordered instruction sequence. CFG `edges` are pairs of `[source_block_index, target_block_index]` within that function. Each FCG entry in `calls` has the form `{"source": "function-id", "target": "function-id", "count": 2}` and points from caller to callee. Each source-target pair may occur only once; `count` must be a positive integer counting distinct call sites. Targets without a recovered body, including external APIs and abstract or native methods, are not FCG nodes. External API calls remain in the caller's instruction sequence. Function IDs must be unique and all edge endpoints valid. Duplicate edges, mixed instruction encodings, empty functions, and invalid counts are rejected.

An optional function-level `register_aliases` map records parameter-register aliases, such as `{"p0": "v1"}` for an instance method with one local register. The extractor derives this map from `.locals` or `.registers`, the method signature, and the static/instance flag; `long` and `double` parameters consume two register slots. Raw instructions are preserved. Tokenization uses the aliases to identify the same physical register before first-use renaming and to expand ranges crossing the `v`/`p` boundary. Imported maps must use distinct `pN` keys and `vN` values with one consistent nonnegative offset. When register-layout directives are absent, the extractor does not invent an alias map; a mixed `v`/`p` range without a resolvable layout is rejected.

Graphs may also store encoded instructions, replacing each instruction string with a nonempty list of integer feature IDs. Such files must include `tokenization.feature_buckets`, matching the model configuration, and `tokenization.version`, matching the current tokenizer. ID 0 is reserved for padding; actual feature IDs must lie in `[1, feature_buckets)`. An optional `raw_blocks` field retains the corresponding raw instructions for API/Opcode baselines and interpretation.

```python
from sadg.data import cache_tokenized_dataset, GraphDataset, fit_chunk_length

cache_tokenized_dataset("data/raw_graphs", "data/token_cache", feature_buckets=32768)
dataset = GraphDataset("data/token_cache", feature_buckets=32768)
# split is the previously loaded, frozen train/validation/test manifest.
chunk_length = fit_chunk_length(dataset, split["train"], cap=256)
```

The cache stores fixed hashed features. Embeddings and function representations remain trainable. The chunk length is the ceiling of the linearly interpolated 99th percentile of training-set basic-block lengths, capped at 256. Validation and test data must not be used to fit the chunk length.

Both cached-graph metadata and index entries contain `token_cache_feature_buckets` and `tokenization_version`. The loader checks their consistency, supported version, bucket count, and whether a graph marked as cached actually contains integer features. Changing metadata alone cannot convert raw instruction strings into a valid token cache. The standard training entry point preprocesses uncached inputs once before epoch timing. For reuse across training jobs, create a separate token cache and supply its directory to each job.

## Instruction representation

The tokenizer version is `sadg-typed-smali-v2`. Instruction features include the opcode, registers renamed in order of first use within a function, integer sign and binary magnitude buckets, string character bigrams, primitive and object types, array ranks, API package families, and method/field categories. Register ranges include every occupied slot, and physical parameter aliases are resolved before first-use renaming. Branch labels are represented as a target category, without treating their names as registers, numbers, or types. API names under recognized platform prefixes are retained; application-defined class and member names are removed. For strings longer than 128 characters, bigram extraction uses the first and last 64 characters. BLAKE2b maps features deterministically into fixed buckets. The model averages feature embeddings within each instruction and preserves instruction order and basic-block boundaries for subsequent encoding. No vocabulary is fitted on validation or test data.

See [tokenize.py](../sadg/tokenize.py) for the complete feature definitions, including string-length limits, hashing, and recognized platform prefixes, and [MODEL.md](MODEL.md) for their use by the model.

## Static extraction

`load_sensitive_apis(path)` reads a text or JSON list of full Dalvik signatures, for example `Landroid/telephony/TelephonyManager;->getDeviceId()Ljava/lang/String;`. Supply the SuSi-derived taxonomy used for the study and freeze it before model selection. A small illustrative list is not a substitute for that taxonomy. Extraction outputs record its SHA-256.

```python
import json
from pathlib import Path
from sadg.extract import load_sensitive_apis, extract_smali, extract_apk

taxonomy = load_sensitive_apis("my_frozen_sensitive_apis.txt")
# actual_metadata contains the verified metadata for this APK.
obj = extract_smali("decoded_apk", apk_id="actual-id", label=1,
                    sensitive_apis=taxonomy, metadata=actual_metadata)
Path("sample.json").write_text(json.dumps(obj), encoding="utf-8")

# An installed apktool executable or JAR can also be used.
# Extraction decodes and statically reads the APK; it does not install or execute it.
graph = extract_apk("sample.apk", "sample.json", label=1,
                    sensitive_apis=taxonomy, apktool="apktool", metadata=actual_metadata)
```

The extractor supports conditional and unconditional branches, fall-through, packed/sparse switches, and try/catch/catchall regions. Data payloads and debug directives are excluded from model instructions. Exception edges conservatively connect each protected basic block to its handler; this is not an opcode- or type-sensitive exception analysis. Unresolved branches raise errors rather than yielding a silently incomplete CFG.

The extractor version is `sadg-smali-hierarchy-v2`, with call-resolution profile `cha-local-types-framework-v1`. Static, direct, super, virtual, and interface invokes, including their `/range` forms, use recovered class declarations, inheritance, and interface relationships. Virtual/interface receivers use method-local reference-type sets from parameters, allocations, casts, fields, array elements, returns, and object moves; the class hierarchy supplies candidates when local receiver information is absent or includes an unknown reference assignment. These sets are flow-insensitive: branch alternatives and register reuse are merged rather than treated as a unique runtime object. They can therefore include targets that are not exercised in a particular execution.

Supported framework scheduling rules are:

| Invocation | Potential recovered callback |
| --- | --- |
| `Thread.start()` | A subclass's `run()`, or the `Runnable.run()` associated with a `Thread(Runnable, ...)` construction in the same method |
| `Executor.execute(Runnable)` | `Runnable.run()` |
| `ExecutorService.submit(Runnable)`, `submit(Runnable, Object)`, or `submit(Callable)` | `Runnable.run()` or `Callable.call()` |
| `Handler.post`, `postDelayed(Runnable, long)`, both `postAtTime` overloads, or `postAtFrontOfQueue` | `Runnable.run()` |
| `View.post` or `postDelayed(Runnable, long)` | `Runnable.run()` |
| `Activity.runOnUiThread(Runnable)` | `Runnable.run()` |

Each framework edge is tied to a particular invocation and compatible receiver/argument types. The resolver does not connect every method named `run`, and it does not assume that an application override of `post`, `execute`, or `start` has framework scheduling behavior. A supported `invoke-super` into the external framework can introduce that behavior. The full signatures and rules are defined in [callgraph.py](../sadg/callgraph.py).

Extracted graphs retain top-level `call_sites` evidence: `source`, `site_id`, `instruction_index`, `opcode`, `declared_target`, argument `registers`, `resolutions` containing a target and rule, `external_targets`, and `unresolved_reasons`. A site's identity is the source function plus its zero-based ordinal among executable instructions. This ordinal is not a DEX byte offset: instructions have different encoded sizes, and Smali processing excludes payload/debug directives. Multiple analysis rules resolving the same site to the same target count once. Two distinct sites resolving to that target contribute two to the FCG edge count. When call-site evidence is supplied, graph validation checks its agreement with the aggregated `calls` counts; caching preserves this evidence. External or bodyless targets remain audit records and instruction features, not FCG nodes. Sensitive-API seeds are determined by resolvable targets in the supplied frozen taxonomy.

**Extraction scope:** the resolver implements a finite set of potential dispatches, not a complete Android lifecycle, interprocedural points-to, reflection, JNI, or dynamic-loading analysis. It does not recover cross-method `Thread` constructor/object associations. Unsupported invoke kinds, including custom and polymorphic invokes, retain explicit unresolved records. Graphs from another validated static-analysis pipeline can be imported through the common schema. Freeze the extractor version and call-resolution profile before comparing protocols or methods.

The hierarchy contains recovered classes and the explicitly listed external Thread/Executor relationships in `callgraph.py`; it does not load the complete Android SDK boot classpath. Inherited API aliases whose external superclass chain is absent may remain unresolved rather than being matched by a method name alone. Unknown callback argument types are recorded instead of being linked globally to every method named `run` or `call`.

In APK mode, the APK hash is computed from the original file and the package name is read from the decoded manifest. Certificate, timestamp, family, and frozen VirusTotal label metadata must still be supplied. Record extraction failures and apply exclusions consistently during preprocessing; do not decide exclusions from prediction outcomes.

Batch `prepare` applies the frozen VirusTotal labeling and application deduplication rules before extracting retained samples. Its outputs include the input manifest hash, taxonomy hash, exclusion reasons, per-APK extraction status, and a summary. Only validated graphs enter the final index. Intermediate files are written to `_pending` and published to `graphs` after parsing and validation, so partial failures do not become training samples.

`--resume` requires the same manifest, taxonomy, configuration, extractor version, and call-resolution profile. Before reuse, it verifies the current APK bytes, saved graph hashes, and metadata. Corrupt cached graphs are re-extracted; graphs that fail re-extraction are excluded from the current index. A missing or changed source APK cannot be accepted as the original input through resume.

## Version migration

Keep existing graphs and checkpoints as records of their original implementation. To use the current call resolver, rerun `prepare` on the original APK inputs into a **new output directory**, with the frozen manifest and taxonomy; do not resume a directory produced by the former direct-call-only extractor. If only old extracted graphs remain, tokenizing them again updates instruction features but cannot recover missing invocation targets or register-layout information.

Build a new v2 token cache from validated raw graph instructions, preserving `register_aliases` where available. Earlier encoded caches are rejected; recover the original raw graph files, or explicitly reconstruct raw graphs from retained `raw_blocks` and valid provenance before caching them. An encoded cache without raw instructions cannot be converted by editing its version field.

Checkpoints record the tokenizer version. Weights trained with v1 features or without a verifiable version are not accepted by the current loader. Retrain with the current graph extraction and tokenization, or use the original matching software to evaluate an archived model. Changing a cache or checkpoint label to v2 does not convert its features or learned weights.

## Labels, deduplication, and protocols

`label_from_vt(n)` interprets the number of positive retained engines in an already frozen snapshot: 0 or 1 means benign, at least 5 means malware, and 2–4 means exclusion. It does not query VirusTotal or generate AVClass2 family labels. Preserve the snapshot date, retained engine set, and family-labeling tool version for auditability.

`deduplicate_entries(entries)` returns `(retained, exclusions)`. It retains one representative for each SHA-256 or `(package, certificate)` cluster, choosing the earliest entry after sorting by timestamp, SHA-256, and APK ID. No files are deleted. Conflicting labels within a duplicate hash or application cluster raise an error and require resolution. `make_split` requires prior deduplication and rejects entries without valid hash, package, or certificate metadata.

- `make_split(entries, protocol="random", seed=42, fold=0, folds=10)` uses stratified outer ten-fold testing and holds out a stratified 10% of the development set for validation, as described in the manuscript. Each class needs at least `folds` samples and enough additional support for the validation split.
- `protocol="chronological"` defaults to 70/10/20 partitions in strict time order. Entries sharing a timestamp stay together. The fractions can be configured. Save the actual study boundaries and frozen split JSON for a formal evaluation.
- `protocol="family-disjoint"` assigns approximately 20% of malware families to testing and 10% to validation. Distinct benign application clusters are allocated independently. Every malware sample must have a known normalized family label; an unknown label is not treated as a shared or separate family.
- `repeated_family_splits(..., allocations=10)` generates ten family allocations to be frozen before evaluation.
- `rolling_origin_splits(..., windows=8)` creates eight ordered, nonoverlapping test windows with expanding training histories and preceding validation windows. By default, initial training uses approximately 40% of unique timestamp groups and validation approximately 10%; the remaining groups are divided into eight test windows.

Every train, validation, and test subset must contain both classes, and the three subsets must be disjoint. Family-based validation checks malware-family overlap; temporal validation checks strict chronological order. Insufficient data or infeasible windows raise errors rather than silently changing the protocol. `validate_split` also checks externally specified frozen splits. For rolling evaluation, `require_all=False` permits future samples to remain unused in an earlier window. Model selection uses only training and validation data. Freeze test windows and family allocations before examining test predictions.

See [Implementation details](IMPLEMENTATION.md) for configuration and supported functionality, and [EVALUATION.md](EVALUATION.md) for metric and reporting conventions.
