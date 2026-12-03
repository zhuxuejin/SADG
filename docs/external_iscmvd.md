# ISCMVD: Android/Dalvik adaptation

Source: Jiaxin Mi, Qi Li, Zewei Han, Weilue Liao, and Junsong Fu,
*Graph Learning on Instruction Stream-Augmented CFG for Malware Variant
Detection*, IEEE TIFS 20, 3015-3030, 2025.
[Publisher](https://doi.org/10.1109/TIFS.2025.3539937).

Implementation: `sadg.external.iscmvd`, identifier
`iscmvd-dalvik-adaptation-v2`. This is a paper-based Android adaptation, not
the authors' code or a replication of their Windows results. The original
paper uses `.exe` malware, IDA Pro, x86 opcode streams and malware-family
classification. This implementation uses audited Dalvik basic blocks and
binary benign/malicious targets. It implements an independent representation
pipeline; it does not use SADG embeddings, hashes, pruning, gating or sampler.

## What follows the paper

| Paper location | Mechanism | Implementation |
|---|---|---|
| III-B, Table I, pp. 3018-3020 | Semantically translate opcode streams; select opcodes covering 99.3% of occurrences | Training-corpus frequency vocabulary and explicit Dalvik semantic expansion |
| III-B2(b-c), Eqs. (1)-(3) | 768-dimensional CodeBERT initialization, 12 attention layers, CLS sequence encoding, MLM with SGD | Local CodeBERT base, trainable opcode embeddings and 12-layer encoder, sinusoidal positions, masked-opcode cross entropy |
| III-B2(b) | For selected masked positions, 80% MASK / 10% random / 10% unchanged | `masked_tokens`; CLS, padding and MASK are never prediction targets |
| III-B2(d), Algorithm 1, Eqs. (4)-(5) | Center and whiten the CLS sequence encodings | Per-APK SVD whitening, including a rank-deficiency guard |
| III-C1, Algorithm 2, Eqs. (6)-(7) | Sample neighbors and aggregate their sequence using LSTM, concatenate self, linear/nonlinear update | Five local layers with up to ten neighbors per node |
| III-C2, Algorithm 3, Eqs. (8)-(12) | Chebyshev spectral filtering over the graph | Polynomial recurrence on the full normalized Laplacian; degree five |
| III-D1, Eq. (13) | Weighted local/global sum | `lambda_L * local + (1-lambda_L) * global` |
| III-D1, Eqs. (14)-(16) | GCN attention score, top-ratio nodes, score-weighted node features | Normalized adjacency with self-loops, tanh attention, top 50% |
| III-D1, Eqs. (17)-(18) | Batch class-conditioned Gaussian KDE updates mixture | `after_batch` after the training optimizer step; frozen during validation/test |
| III-D2, Eqs. (19)-(21) | Three MLP layers and classification loss | Two hidden ReLU layers and two-class cross entropy |
| IV-A3, IV-H | KL=5, S=10, KG=5, hidden=128, batch=16, Adam lr=.003, dropout=.2, pool=.5 | Defaults match these reported settings |

## Explicit adaptations and unspecified details

The following choices are not claimed as recovered author settings. They are
serialized in configuration and provenance where applicable.

1. **Platform and CFG.** Input graph caches must contain `raw_blocks` and a
   complete `call_sites` audit. The adapter splits a basic block after each
   invoke and adds audited internal calls to callee entries. **The current
   input schema merges normal and exceptional CFG edges without edge kinds.**
   It is not possible to recover exact normal continuations from these edges.
   To avoid losing a possible early exception, each original block out-edge
   is conservatively copied to all split segments of that original block.
   This also over-approximates normal flow by permitting premature branches;
   it must not be interpreted as a precise exception-sensitive ICFG.

   Callee return edges are added **only** to sequential continuation segments
   generated inside the same original block. An original untyped out-edge
   is never used as evidence of a normal return destination. For an invoke
   at the end of an original block, no return destination is guessed: the
   call edge and original bypass out-edges remain, but callee-to-caller
   return links are incomplete. In particular a catch handler does not
   acquire a false direct callee-return edge. Handler names or a leading
   `move-exception` instruction are not treated as complete edge typing.

   This is a conservative, context-insensitive integrated basic-block graph,
   not an FCG. Unresolved/external calls remain in the opcode sequence;
   nonexistent bodies are not fabricated. `icfg_flow_audit` in each feature
   artifact records the policy, split/expanded-edge counts, definite return
   edge count, and resolved calls lacking a definite continuation. Exact
   cross-block returns would require a future schema and extractor extension
   preserving edge kinds; that unsupported capability is not claimed here.
   A missing call-site audit is an error, not a cue to invent locations from
   aggregate FCG counts.
2. **Dalvik semantics.** The x86 map in Table I is replaced with explicitly
   named Dalvik operations (`invoke`, field/array load/store, type conversion,
   arithmetic, jumps, monitors, and so on). A JSON `opcode_map` can override
   descriptions. Unrecognized opcodes are expanded from their written name
   and recorded; rare/unseen vocabulary items use UNK. Registers, operands
   and literal values are not inserted into opcode-only features.
3. **CodeBERT initialization.** A local `microsoft/codebert-base` snapshot
   supplies its RoBERTa encoder weights and the CLS embedding of each
   translated opcode phrase. The paper states CodeBERT-generated initial
   embeddings and OpBERT fine-tuning, without giving its model artifact or
   exact subtoken reduction/weight transfer procedure. This implementation
   explicitly transfers the 12 encoder layers and replaces the input token
   table and learned position embeddings with opcode embeddings plus
   sinusoidal positions. No checkpoint or tokenizer downloads occur during
   training. Architecture mismatches are rejected.
4. **MLM schedule.** The paper names SGD but does not report the MLM epoch
   count, learning rate, batch size, mask-selection fraction, optimizer
   momentum or maximum sequence length. Defaults are five epochs, lr .001,
   batch 16, 15% positions, zero momentum, and 256 tokens including CLS.
   Each nonempty window has at least one prediction target. Long blocks are
   divided into contiguous windows without discarding instructions; final
   block vectors are length-weighted means of their window CLS vectors.
   These are exposed choices, not paper-tuned hyperparameters.
5. **Whitening.** Algorithm 1 places whitening inside its per-variant loop.
   The implementation follows this literal scope rather than fitting a
   whitening transform on the evaluation corpus. It retains at most 128
   nondegenerate singular directions, uses population covariance, and pads
   absent directions with zeros. The paper does not specify the truncation
   dimension or rank-deficiency treatment. A one-node or constant-feature
   graph yields a zero centered representation; it does not receive a
   fabricated substitute vector. Per-graph principal directions can differ
   between APKs, a consequence of this interpretation that should be
   considered when interpreting results.
6. **Spectral graph.** The integrated CFG remains directed in its construction
   audit, while local/spectral/pooling computations use a symmetrized simple
   graph to obtain a real symmetric normalized Laplacian. The actual largest
   eigenvalue is computed with a deterministic-start sparse eigensolver (or
   a direct two-node calculation). Disconnected nodes are retained. No
   sampled subgraph replaces the global branch. The paper does not specify
   directed-Laplacian handling. Equation (12) contains an extra leading U
   despite applying the polynomial to L itself; implementation uses the
   standard vertex-domain polynomial form equivalent to Eq. (8), without
   multiplying node coordinates by an unrelated eigenbasis. Equation (10)
   ends at KG-1 whereas Eq. (12) ends at KG: this implementation explicitly
   includes orders 0 through 5.
   Each polynomial coefficient is a scalar as in Eq. (9)'s KG-parameter
   filter, rather than an independent generic GCN layer. A linear channel
   projection is used only if configured whitening and hidden widths differ;
   the default 128-to-128 branch has no such projection.
7. **Local ordering and readout.** LSTM requires an ordering the paper does
   not define. Stored neighbor indices are sorted; training samples without
   replacement when degree exceeds ten, while evaluation uses the first
   ten sorted neighbors. Low-degree nodes are not duplicated to ten;
   isolated nodes have zero neighbor aggregate. The paper gives a retained
   node matrix but does not specify the fixed-length reduction before MLP.
   Here the score-weighted retained nodes are summarized by concatenated
   mean and maximum; hidden MLP widths are 128 and 64. Tied attention scores
   resolve by node index. These choices are disclosed implementation details.
8. **KDE update.** The paper omits bandwidth, update rate and initial mixture;
   defaults are h=1, alpha=.1, lambda_L=.5. We use the radial Gaussian kernel
   and h denominator printed in Eq. (18), include the self-term, and use
   log-sum-exp for stable densities. C is the binary class in this adapted
   task. Eq. (17) can leave [0,1]; the default `clamp_mixture=true` bounds
   lambda_L to keep lambda_G nonnegative. Disable it only as a separately
   reported equation-literal configuration. Neither validation nor test
   labels update these buffers. The selected checkpoint includes the
   selected mixture state.
9. **Classification protocol.** The original paper uses family targets and
   an 8:2 train/test protocol. Here classifier early stopping, validation
   threshold selection and final test evaluation use the supplied frozen
   SADG experiment split. The classifier uses softmax cross entropy as
   described below Eq. (21); the isolated Sigmoid spelling in Eq. (19) is
   not interpreted as independent one-vs-rest loss. Default training is up
   to 100 epochs, patience 10, no weight decay, gradient clip 1. These
   stopping/schedule values are explicit task choices.

## Inputs and configuration

The standard external-baseline entry point calls:

```python
train(dataset_path, split_path, output, config=None, inputs=None, seed=42)
```

`inputs` may be a dictionary or a JSON file. Required local asset:

```json
{
  "codebert_dir": "D:/models/codebert-base",
  "opcode_map": "D:/optional/dalvik_opcode_semantics.json"
}
```

Omit `opcode_map` to use the built-in Dalvik expansion. All strings in an
inputs JSON file are resolved relative to that file by the common loader.
The CodeBERT directory must contain model configuration, tokenizer assets,
and pretrained weights. `transformers` is an additional dependency; the
implementation explicitly requests eager attention and local-only loading.
It does not train a random language model if the assets are missing.

Configuration uses three sections; omitted entries retain the defaults:

```json
{
  "representation": {
    "mlm_epochs": 5,
    "mlm_lr": 0.001,
    "mlm_batch_size": 16,
    "max_sequence_length": 256,
    "mask_fraction": 0.15,
    "opcode_coverage": 0.993,
    "whitening_dim": 128,
    "whitening_epsilon": 1e-8,
    "gradient_clip": 1.0
  },
  "model": {
    "local_depth": 5,
    "neighbors": 10,
    "chebyshev_order": 5,
    "hidden_dim": 128,
    "pooling_ratio": 0.5,
    "dropout": 0.2,
    "kde_bandwidth": 1.0,
    "kde_alpha": 0.1,
    "initial_local_weight": 0.5,
    "clamp_mixture": true
  },
  "training": {
    "epochs": 100,
    "patience": 10,
    "batch_size": 16,
    "lr": 0.003,
    "weight_decay": 0.0,
    "device": "auto",
    "threads": 4,
    "deterministic": true,
    "gradient_clip": 1.0
  }
}
```

## Fitting boundaries and artifacts

- Only `groups['train']` is traversed when counting opcodes, generating the
  corpus, or optimizing OpBERT. CodeBERT is an external fixed initialization;
  the run records SHA-256 hashes of its local assets.
- The fitted OpBERT model, vocabulary and configuration are saved to
  `iscmvd_representation/opbert.pt`. Its corpus, configuration, train IDs,
  mapping, counts, history and resource summary are saved alongside it.
  `load_opbert_artifact` restores this model from its saved configuration and
  weights without requiring the original CodeBERT directory for inference.
- Training node features are built before classifier epoch measurement.
  Validation features are produced by frozen transforms when requested.
  Test graph content is first requested after selection by `fit_neural`.
- Cache reuse is restricted to files created within this run. Metadata or
  filenames from an older representation are not accepted as proof of cache
  compatibility. Cached tensors are loaded with `weights_only=True`.
- OpBERT MLM epoch time and CUDA allocator peaks are recorded separately
  from graph-classifier training. CPU CUDA peaks remain null. Train feature
  preparation time is a separate field. Neither classifier-only time nor
  cached-graph time represents end-to-end APK analysis latency.
- Standard outputs, validation thresholds, test predictions, source hashes
  and classifier epoch/peak records come from the shared evaluator. The
  `method.json`/provenance record identifies the platform adaptation and
  all explicit options.

## Verification status

The implementation and its regression tests were written and inspected
statically. Project modules, models, tests and experiments were not executed
or imported during this edit, as requested. Numerical correctness, CUDA
behavior, runtime and detection quality still require execution in an
authorized experimental run; no reproduced score is claimed here.
