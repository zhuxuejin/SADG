# AppDNA and CorDroid

These are independent, paper-guided implementations of the supplied journal
articles. They extract their own representations from raw APKs and share only
identity/split validation and reporting with SADG. No original-paper scores or
runtime verification are implied by the implementation.

Both modules provide `train(dataset_path, split_path, output, config=None,
inputs=None, seed=42)`. `dataset_path` is the existing graph dataset used to fix
APK identities, labels and splits. Its graph embeddings are not baseline inputs.
The input specification supplies `apk_manifest`, with raw APK paths, SHA-256 and
labels matching those identities. `common.Experiment` verifies the APK bytes.
The shared Androguard extractor reads DEX instructions and call-site xrefs; it
does not execute the APK. Failed extraction aborts and records
`feature_failures.jsonl`, preserving the fixed evaluation cohort.

## AppDNA: TETC journal version

Source: [AppDNA: Profiling App Behavior via Deep-Learning Function Call Graphs](https://doi.org/10.1109/TETC.2020.3026335),
IEEE TETC 10(1), pp. 414-427. This is the journal version, not INFOCOM 2018.

Implemented stages:

1. Construct a complete directed method-call graph including external API nodes.
2. Break DFS back edges and propagate descendant API call counts. Order sibling
   user functions by Algorithm 1's descending weighted lexicographic API rank.
3. Group descendant API signatures by package, hash their sorted concatenations
   with BKDR, and concatenate hashes in the ordered DFS traversal. Counts affect
   priority, not hash strings. The default uses 32-bit unsigned overflow, seed
   131, whole Dalvik signatures, and a fixed division by `2**32 - 1`.
4. Apply Section IV-B's shared-node vector cutting, zero padding, then a
   two-FC/two-max-pool autoencoder. Minimize reconstruction MSE with Adam/ReLU.
5. Train an SVM on the frozen 64-dimensional encoder representation. Scaling and
   SVM probability calibration fit training data only. Validation reconstruction
   loss chooses the autoencoder checkpoint; validation macro-F1 selects the SVM
   candidate. Test APKs are first read after both choices are fixed.

The supplied text states four encoding widths `5000, 1024, 256, 64`, two FC and
two pooling stages, and four decoder FC layers, without giving pooling windows
or assigning every width unambiguously to a layer. This implementation explicitly
uses `input -> FC5000 -> adaptive-max-pool1024 -> FC256 -> pool64`, followed by
`64 -> FC256 -> FC1024 -> FC5000 -> FCinput`. This is a documented interpretation,
not a verified author configuration. Dropout, weight decay, epochs, learning
rate, SVM kernel and SVM C are also configurable choices not specified in the
article.

The original extraction uses Soot/FlowDroid and a lifecycle-aware DummyMain.
Here Androguard xrefs are used; a synthetic root covers manifest-component
methods, zero-indegree methods, and remaining disconnected components. It does
not claim FlowDroid callback coverage. Internal/external classification, lexical
cycle breaking, count multiplication along call paths, ties, and cross-kind
child order are explicit extraction/encoding choices. The model includes API
node hashes (Sections III-E/F); this can be disabled explicitly. MCA, an optional
alternative in Section IV-A, is not selected by this implementation.

Example configuration (all settings may be recorded even when left at defaults):

```json
{
  "representation": {
    "input_dim": 5000, "overflow": "error", "traversal": "dfs",
    "vector_cutting": true, "hash_bits": 32, "hash_seed": 131,
    "include_system_nodes": true, "max_visits": 1000000
  },
  "autoencoder": {
    "fc_widths": [5000, 256], "pool_widths": [1024, 64],
    "decoder_widths": [256, 1024, 5000], "dropout": 0.2
  },
  "training": {
    "epochs": 50, "patience": 8, "batch_size": 32,
    "lr": 0.001, "weight_decay": 0.00001, "device": "auto"
  },
  "svm": {"candidates": [{"C": 1.0, "kernel": "rbf", "gamma": "scale"}]}
}
```

Vectors exceeding `input_dim` fail by default. Explicitly raise `input_dim`, or
choose `overflow: "truncate"`; the latter records the number of discarded values
per APK in `encoding_diagnostics.json`. No oversized APK is silently dropped.
Checkpoints are `model.pt` and `svm.joblib`; the encoder's training history and
resources are `autoencoder_history.jsonl` and `autoencoder_resources.json`.
The resource scope excludes graph extraction/encoding and SVM fitting/calibration.

## CorDroid: complementary features

Source: [Obfuscation-Resilient Android Malware Analysis Based on Complementary Features](https://doi.org/10.1109/TIFS.2023.3302509),
IEEE TIFS 18, pp. 5056-5068, Sections IV and V.

Implemented stages:

1. Read the explicitly supplied sensitive-API taxonomy. The paper selects 420
   APIs after excluding encryption/decryption functions, but does not enumerate
   them. No substitute list is presented as the original one.
2. Fit contextual function embeddings on training call graphs only, then freeze
   them. This implementation uses bidirectional caller/callee skip-gram with
   negative sampling (SGNS). The paper describes a Fun2vec-inspired context
   method without specifying the corpus/window/objective/hyperparameters; SGNS
   here is an explicit implementation choice. Unseen functions receive a fixed
   zero embedding, with per-APK counts recorded.
3. Retain sensitive functions and their caller ancestors, attach the embeddings,
   and train a GCN followed by mean pooling and a classifier. `ancestors` and
   `incident` are selectable pruning rules: the paper does not specify the
   precise rule for removing unrelated functions. The default GCN symmetrizes
   edges and adds one self-loop per node. Depth, widths, pooling and direction
   handling are explicit choices. Empty sensitive graphs remain in the cohort.
4. Construct the exact 256-by-256 opcode Markov feature of Equation (1): use
   actual Dalvik opcode bytes, remove `nop`, count adjacent pairs, and normalize
   each row. Empty rows are zero. The stream follows DEX/class/method/instruction
   order, including transitions across method boundaries; instruction payloads
   are excluded by the extractor. No operands, hash buckets or SADG features
   replace opcode bytes.
5. Train EfficientNet-B2 on one-channel OMM images at their native 256-by-256
   size, without pretrained weights or an automatic weight download. The paper
   identifies B2 but does not specify input-channel/pretraining conventions.
6. Train the GCN and B2 separately. Algorithm 1's label distribution is implemented
   directly: true class `1-epsilon`, each other class `epsilon/(K-1)`. This differs
   from PyTorch's built-in label-smoothing convention. The two selected models'
   probabilities receive equal weight by default. Test extraction begins only
   after both branch checkpoints are selected by validation macro-F1.

The `inputs` object needs `sensitive_api_path` in addition to `apk_manifest`.
The taxonomy is UTF-8 text with one full Dalvik signature per line (`#` comments
allowed), or JSON `{"apis": ["Landroid/Foo;->bar()V"], "source": "..."}`.
The illustrative signature is a schema example, not a real 420-API taxonomy.
Supply the final crypto-filtered list. The default count check is 420; for an
intentional alternative, set `expected_sensitive_count` to its size or `null`.
The resource's SHA-256, count and source are recorded. Matching the count does
not verify equivalence to the authors' list.

```json
{
  "representation": {
    "expected_sensitive_count": 420, "sfcg_policy": "ancestors",
    "embedding_dim": 64, "context_epochs": 5,
    "context_batch_size": 2048, "negative_samples": 5,
    "context_learning_rate": 0.001
  },
  "model": {
    "gcn_hidden_dims": [128, 64], "gcn_dropout": 0.2,
    "gcn_symmetrize": true, "omm_dropout": 0.3,
    "fusion_weights": [0.5, 0.5]
  },
  "training": {
    "epochs": 50, "patience": 8, "batch_size": 16,
    "lr": 0.001, "weight_decay": 0.0,
    "label_smoothing": 0.1, "device": "auto"
  }
}
```

`training.gcn` and `training.omm` can override branch training settings.
`context_embeddings.pt` stores the train-fitted vocabulary and vectors;
`model.pt` stores both classifiers, their configurations and fusion weights.
`context_history.jsonl`, `gcn_history.jsonl` and `omm_history.jsonl` have separate
resource summaries, preventing representation pretraining from being silently
combined with branch training. The context corpus streams APKs instead of storing
all dataset call pairs in RAM. Context timing includes cached-FCG loading and
per-APK pair construction; it excludes initial APK extraction/vocabulary fitting.
Each branch's timing includes its feature loading, forward/backward
and optimizer, excluding validation and the other training stages.

Both methods use the package's training resource helper: allocated/reserved CUDA
peaks are process allocator statistics in bytes (with explicit GB/GiB conversions),
not whole-card `nvidia-smi` memory. CPU memory fields are null. Every stage's
scope is stored with its history/resource output. Static checks do not establish
runtime, numerical parity with author software, or reproduced benchmark scores.
