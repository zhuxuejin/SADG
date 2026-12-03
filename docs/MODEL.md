# SADG Model Implementation

The SADG model combines instruction-enhanced function CFG encoding with sensitivity-guided learning over the application FCG. The core model uses PyTorch without PyTorch Geometric or compiled graph-operator extensions. Demonstration data are marked as synthetic and are kept distinct from real-APK experiments.

## Mapping from the manuscript to the implementation

| Operation in the manuscript | Implementation |
|---|---|
| Recovered function CFGs and FCG targets, including supported framework dispatch | `sadg.extract`, `sadg.callgraph.resolve_calls`; per-invocation target/rule evidence accompanies aggregated call counts |
| Typed instruction features and first-use register renaming | `sadg.tokenize.tokenize_blocks`; parameter aliases are resolved before renaming, while raw instructions and block boundaries are retained |
| APK-local nearest-rank 95th-percentile call-count calibration | `sadg.graph.calibrate_edges` |
| Reverse weighted random walk, reverse multi-source BFS distance, SANR standardization, and softmax | `sadg.graph.compute_prior` |
| Anchor sampling without replacement, incoming-neighbor expansion, and induced-edge retention | `sadg.graph.sample_nodes`, `sadg.graph.induced_edges` |
| Instruction BiGRU, attention over all chunks of a basic block, CFG predecessor-mean propagation, and function attention | `sadg.model.FunctionEncoder` |
| Independent EaGAT heads at each layer, with gating in both attention normalization and message amplitude | `sadg.model.EdgeAttentionHead`, `sadg.model.FCGAttentionLayer` |
| Direct indexing of full-APK prior weights on sampled subgraphs and application readout | `sadg.model.SADG.forward_from_features` |
| Class-weighted BCE, ranking over positive-negative APK pairs within a batch, and a readout-entropy reward | `sadg.losses.sadg_loss` |

FCG edges always point from caller to callee. SANR propagates priority in the reverse direction, whereas EaGAT passes caller messages to callees. These directions differ by design. A node with no callers has a self-loop in the reverse random walk. CFG and EaGAT message passing do not add self-loop edges; the identity residuals and learned self-projections specified by the equations are retained.

An FCG edge count is the number of distinct invocation sites resolving to its target, not the number of analysis rules that discovered that target. Hierarchy/local-type resolution can yield several potential callees for one site. The finite framework-dispatch rules and unresolved cases are specified in [DATA.md](DATA.md#static-extraction); a graph edge expresses a statically recovered possibility rather than a measured runtime call frequency.

`Prior.pi`, `Prior.w`, and `Prior.e` are computed on the complete APK graph. They are not renormalized after sampling, and all induced edges are retained. Readout softmax is normalized over the active nodes of the current forward pass. Validation and testing activate all functions by default.

Training uses `sample_nodes(..., anchor_mode='sanr', neighbor_mode='edge')` by default. `neighbor_mode='uniform'` gives each eligible incoming caller equal draw probability without changing `Prior.e`, the gate inputs, or the readout prior. The `uniform-sampling` variant sets both modes to `uniform`; `uniform-anchors` changes only the anchor mode and retains the configured neighbor mode (normally `edge`). Missing `neighbor_mode` fields in earlier configurations default to `edge`.

Each attention head independently applies its projection, attention, gate, and LayerNorm. Head outputs are averaged, not concatenated. The default FCG encoder has three layers with four heads per layer and 256 dimensions per head. With a single incoming neighbor, normalized attention equals 1, but the outer gate can still change message amplitude; this case is covered by the tests.

## Implementation details

The following details specify instruction encoding, graph computation, and controlled variants.

1. **Instruction feature combination.** Each instruction's hashed opcode and typed-operand features are embedded separately and averaged into one instruction vector. Instruction order is retained. The v2 tokenizer includes every register slot in range operands and uses method-layout aliases to identify `pN`/`vN` references to the same physical register. See [DATA.md](DATA.md) for tokenization and hashing.
2. **Contiguous chunking.** Long basic blocks are divided into contiguous chunks. The bidirectional GRU runs independently on each chunk, resetting both directional hidden states at chunk boundaries. All real instruction outputs are then reassembled, and attention is computed jointly over the entire basic block. Chunks are not independently pooled and then averaged. Padding positions are excluded from pooling.
3. **Initialization and activations.** Layers use PyTorch's default initialization. Gate intercepts and unconstrained slope parameters are initialized to zero. Attention uses LeakyReLU with a negative slope of 0.2; the classifier's hidden layer uses ReLU. Propagation projections omit biases where the matrix equations do not specify them. The graph input projection and MLP retain biases.
4. **Sampling order.** Candidate callers are sorted by node ID. Anchor draw order and the output order of subsequent draws determine processing order within each BFS level. The same RNG state produces the same node set. Sampling stops at the total node budget, which also limits the number of anchors.
5. **Two-hop prior control.** An indicator of directed distance to a seed of at most two hops replaces the combined prior signal; standardization and softmax remain unchanged. The implementation retains the complete graph and is not a hard-pruning method.
6. **Constant gate-input control.** All gate-input strengths are set to 1 while retaining the same learnable gate function. Anchors, neighborhood expansion, and the cached original strengths are unchanged.
7. **GCN control.** Edge weights use APK-local calibrated strengths and are normalized by the geometric mean of the caller's weighted out-degree and the callee's weighted in-degree. Learned self-projections and identity residuals are retained. This is a specified control model, not a substitute implementation of an external published method.
8. **Instruction-bag control.** Features are first averaged within each instruction, then instruction vectors are averaged within each basic block and linearly projected to the function-feature dimension. The full model uses the BiGRU encoder.

See [graph.py](../sadg/graph.py), [model.py](../sadg/model.py), and [losses.py](../sadg/losses.py) for the implementation, and [IMPLEMENTATION.md](IMPLEMENTATION.md) for configuration and component scope.

## Diagnostic and control interfaces

`model(graph, active=None, prior=None, mask_functions=None)` returns the APK's `logit`, `probability`, `omega`, `active` indices, stable `function_ids`, and the diagnostic outputs `node_states` and `graph_vector`.

`mask_functions` uses node indices from the original complete graph. It zeros the selected functions' nonpadding instruction embeddings before the GRU while preserving instruction positions, CFG and FCG structure, seed flags, and the full-graph prior. GRU biases and contextual propagation can still yield nonzero representations. This operation masks content rather than deleting nodes. Obtain rankings from the untransformed input, then reuse those fixed rankings for repeated masking calls.

The encoding and graph stages can be timed separately:

```python
features = model.encode_functions(graph, active)
result = model.forward_from_features(graph, features, active=active, prior=prior)
```

The model does not cache trainable function representations; training re-encodes instructions at each forward pass. Callers may cache static structure, tokens, `Prior` objects, and sampled node sets. Dropout in function encoding and graph propagation remains active in training mode. Use `eval()` for consistency checks and evaluation timing, and synchronize the device at GPU timing boundaries.

Checkpoint loading verifies the recorded tokenizer version. Use checkpoints with the feature representation and implementation version they were trained with; relabelling metadata does not establish compatibility. Extraction changes require updated graphs and priors. Follow the [migration procedure](DATA.md#version-migration) before comparing or continuing experiments across versions.

The standard `train_selected` workflow checks token-cache metadata. Raw instruction inputs are converted once to fixed hashed features under `preprocessed_tokens` in the run directory. Before epoch timing, each candidate model writes the complete priors for training APKs to `cached_priors/*.npz`; training reads them on demand rather than keeping all priors in memory. Epoch timing includes graph and prior-file reads, sampling, trainable encoding, forward/backward passes, gradient clipping, and parameter updates. It excludes preprocessing, validation, checkpoint writing, and epoch-start inactive CUDA-cache clearing. If the lower-level `train_one` interface receives uncached data, its provenance records that token conversion was not excluded from epoch timing. Candidate histories and `selected_candidate_resources` record timing and allocator peaks; see [Evaluation](EVALUATION.md#timing-and-memory-scope) for exact units and aggregation.

For `gate_mode='permuted'`, a fixed seed derived from the APK ID and ordered stable function IDs determines a permutation of the complete graph's edge-strength vector. Active-subgraph edges then select their values from that permuted vector. The permutation does not change SANR, neighbor sampling, or the original strength cache. Different subgraphs of the same complete graph use the same full-graph permutation. Paired sampling controls must replay the same active node sets.

For paired controls, first train and select the full model, then generate a plan with `create_plan(..., reference_checkpoint=...)`. This mode fixes the selected reference beta and training configuration and requires matching split, dataset-index SHA-256, training seed, and node budget. The sampling RNG for each APK and epoch depends only on the training seed, epoch, and APK ID. Controls that retain the prior, anchor, and neighbor settings can replay the same nodes and induced edges without saving sample lists. Changes to any of these settings, including `uniform-sampling`, intentionally change sampling. For efficiency comparisons, the plan retrains both `sadg` and `uniform-sampling` with the reference settings; it does not continue training from the reference weights.

`cfg_mode='nodewise'` and `fcg_mode='nodewise'` retain propagation depth and self-projections but disable adjacency messages in the respective graph. `fcg_mode='none'` skips FCG propagation entirely. A function-only control should also disable the readout prior so that it does not implicitly incorporate FCG information.

## Numerical and boundary checks

The unit tests cover analytic reverse-random-walk solutions on chains and weighted stars; missing seeds, unreachable nodes, and singleton graphs; edge-weight percentiles; sampling budgets and induced edges; attention across chunks; gradients under masking before the GRU; gate monotonicity and single-neighbor amplitude gating; forward and backward passes; parameter save/load; consistency between complete and staged forward interfaces; control variants; and loss boundary cases.

These checks cover mathematical constraints and software execution behavior. Detection metrics, runtimes, and ablation comparisons are reported from the corresponding experiment records. See [EVALUATION.md](EVALUATION.md) for metric definitions and reporting procedures.
