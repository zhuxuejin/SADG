# AndroAnalyzer

This implementation follows Gong et al., *Sensitive Behavioral Chain-Focused
Android Malware Detection Fused With AST Semantics*, TIFS 2024,
[DOI 10.1109/TIFS.2024.3468891](https://doi.org/10.1109/TIFS.2024.3468891).
The [author-hosted paper](https://zhangmx1997.github.io/papers/tifs24_android_malware.pdf)
describes SFCG in Algorithm 1 and Sections III-B through III-D, and training
parameters in Section IV, RQ2. No author implementation of AndroAnalyzer was
identified during source verification. This package implements those operations
independently and records the choices the paper leaves unspecified.

## Inputs and execution path

The external baseline entry point calls
`sadg.external.androanalyzer.train(dataset_path, split_path, output,
config=None, inputs=None, seed=42)`.
The dataset index and fixed split are the same identity/label references used by
the other methods. `inputs` is a JSON object or its file path:

```json
{
  "apk_manifest": "raw_apks.jsonl"
}
```

Each raw manifest row must include the dataset `apk_id`, `sha256`, integer
`label`, and APK `path` (or `apk_path`), relative to the manifest when not
absolute. The common experiment wrapper and extractor verify APK hashes.
`taxonomy_path` optionally points to a JSON list of 401 distinct dotted
`class.method` names, or an object containing that list under `apis`.

1. Androguard 4.1.x statically analyses the APK's real DEX files. The complete
   directed call graph includes internal methods, bodyless declarations and
   external APIs; call-site counts and ordered opcode bytes are also retained
   for the other baseline adapters. APKs are never executed.
2. Sensitive API nodes and all incoming caller ancestors form SFCG. With no
   sensitive API present, the complete graph is retained. No fixed hop limit or
   sampling is used. Parallel calls become one edge for this method.
3. DAD `DvMethod.process(doAST=True)` reconstructs the actual method AST for each
   retained internal method. Its six fields are `body`, `comments`, `flags`,
   `params`, `ret`, and `triple`. The original AST text is retained as well as
   its JSON form, preserving tuple/list distinctions during tokenization.
   An extraction failure stops the run and is recorded; it is never replaced
   with a Smali-token tree, zero embedding, or a smaller evaluation cohort.
4. A streaming Doc2Vec corpus contains only retained internal methods from the
   training APK identities. Vocabulary building and Doc2Vec fitting never see
   validation or test methods. The resulting representation is frozen before
   per-method vector inference for any partition. Training APKs/features are
   prepared before classifier timing. Validation transforms are lazy; the raw
   test APKs and their features are first requested only after checkpoint
   selection by the common trainer.
5. Each graph receives the node features and topology metrics described below.
   Independent GCN/SAGPool layers produce two class logits. The common trainer
   uses cross-entropy and selects checkpoints/decision thresholds from the
   validation partition, then evaluates the fixed test cohort.

## The 401-versus-400 resource discrepancy

The paper states that its CamoDroid list has 401 APIs. The actual public
[`dangerousJavaAPIs` array](https://github.com/farnoodfaghihi/CamoDroid/blob/94b7d74a09919b5fd5d2c44fb0a8f2c4dc2fb7ed/CamoDroid.js)
contains **400 distinct names**. The bundled JSON preserves that source order,
commit, file SHA-256 and MIT attribution. It does not invent the absent name or
substitute SADG's sensitive taxonomy.

The default node vector remains 630-dimensional: 400 populated sensitive-API
slots, one explicitly reserved unused sensitive slot, and the final unknown-API
slot. The absent API can consequently be treated as unknown and fail to seed
SFCG; this is a real resource difference from the paper, not merely a padding
detail. Supplying the exact 401-name list fills all sensitive slots.
Set `representation.require_401_apis` to `true` to reject the bundled 400-name
resource until that list is available. A 401-item override is recorded as an
input, not automatically certified as the paper's exact original list.

## Features, architecture and settings

Node feature offsets are:

| Slice | Content |
| --- | --- |
| 0 | Internal 0 / external 1 |
| 1:18 | 17 Dalvik access-flag bits; all zero for external methods |
| 18:218 | 200-dimensional Doc2Vec AST vector; zero for external APIs |
| 218:620 | 401 sensitive API slots plus unknown; zero for internal methods |
| 620:630 | Ten graph structural metrics |

The ten metrics are degree, in-degree, out-degree, Katz, closeness,
betweenness, and harmonic centrality, clustering, square clustering, and
PageRank. They are computed on SFCG, with an undirected projection for square
clustering. Betweenness is exact. Metric convergence failures propagate instead
of producing fabricated zero features.

The model uses three consecutive GCN layers (256 hidden units), concatenates
their node states, applies one GCN-scored SAGPool operation, concatenates mean
and max readout, then uses an MLP with widths 1536 -> 256 -> 128 -> 2.
This is the paper's global pooling layout, not the three successive poolings
and summed readouts in the current master network of the
[SAGPool reference repository](https://github.com/inyeoplee77/SAGPool).
No SADG encoder or sensitivity gate is reused.

Defaults specified by the AndroAnalyzer paper: AST vectors 200, Doc2Vec training
50 epochs / 8 workers, classifier hidden width 256, batch size 32, Adam learning
rate 0.001 for binary classification, and a 300-epoch budget. The common
validation selection protocol replaces selection on test results. Default
patience is 300, allowing the entire stated budget.

Defaults the paper does not specify are deliberately exposed and recorded:

```json
{
  "representation": {
    "require_401_apis": false,
    "doc2vec": {
      "vector_size": 200, "epochs": 50, "workers": 8,
      "dm": 1, "window": 5, "min_count": 5,
      "negative": 5, "hs": 0, "sample": 0.001,
      "alpha": 0.025, "min_alpha": 0.0001,
      "infer_epochs": 50
    },
    "structural": {
      "katz_alpha": null, "katz_max_iter": 10000, "katz_tol": 0.000001,
      "pagerank_alpha": 0.85, "pagerank_max_iter": 1000,
      "pagerank_tol": 0.000001
    }
  },
  "model": {"hidden_dim": 256, "pooling_ratio": 0.5, "dropout": 0.5},
  "training": {"epochs": 300, "patience": 300, "batch_size": 32, "lr": 0.001}
}
```

`katz_alpha: null` chooses `0.9 / (maximum in-degree + 1)` per graph, a
conservative bound for convergent Katz iteration; the actual value is recorded.
All other structural metrics use the stated directed NetworkX definitions.
Method flags use a documented multi-hot order of 17 Dalvik bit masks, because
methods can have multiple access flags and the paper does not publish a slot
mapping. AST tokenization separates brackets and removes separator quotes and
commas; other lexical punctuation remains. MLP widths, pooling ratio, dropout,
the detailed Doc2Vec settings and these structural conventions are implementation
choices, not claimed recovered author settings.

Doc2Vec uses a stable hash function and explicit seed. Its 8-worker training
can still vary with thread scheduling; set `workers` to 1 when deterministic
representation fitting is required. This changes a published runtime setting
and is captured in the representation metadata.

## Artifacts and static verification

The run writes the raw AST/FCG records, append-only extraction/feature status, train-fitted
`ast2vec.model`, per-APK feature caches, feature identity/hashes, taxonomy and
representation settings, and the common training/evaluation artifacts. Per-APK
feature metadata records the ordered function identities and actual structural
parameters. Training representation preparation time is recorded separately from
classifier epochs, and does not stand for end-to-end held-out APK latency.
The common epoch and GPU-peak measurements cover cached training-feature I/O,
tensor transfers, GCN/SAGPool/MLP forward/backward and Adam. They exclude DAD,
NetworkX and Doc2Vec preparation, as well as validation/test transforms.
Doc2Vec runs on CPU; its resident CPU representation is not a GPU training peak.
`androanalyzer_representation.json` and `method.json` identify the resource
difference and unspecified choices. These files should accompany comparisons.

The source was edited and statically inspected. No APK analysis, project
import, training, benchmark or test execution was performed during this task.
The supplied tests are for a subsequent explicitly authorized execution step;
they include fake Androguard/DAD objects and do not need a real APK or device.
