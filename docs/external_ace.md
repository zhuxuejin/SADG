# ACE implementation mapping

Reference: Huang et al., *ACE: A Static Android Malware Detection Method Based on Supervised Contrastive Learning*, IEEE IoTJ 2025, DOI 10.1109/JIOT.2025.3553865, Figs. 3–4 and Eqs. (2)–(8). This package supplies an independent implementation in `sadg/external/ace.py`.

## Implemented path

The raw APK is verified against the common manifest SHA-256. ZIP extraction reads `classes.dex` as bytes without executing or disassembling it. Bytes are zero-padded to a square and resized by bilinear interpolation to 512×512, retaining the 0–255 scale. Secondary DEX files are not concatenated: Figure 4 specifies `classes.dex`.

The encoder has 16/16-channel 3×3 convolutions and 2×2 max pooling. Its 127×127×16 output goes to both a two-layer transposed-convolution decoder and a contrastive encoder (16/32/64/8 channels). The latter produces 27×27×8, followed by four fully connected layers with 1024/512/128/2 outputs. The model returns logits; binary probability is the softmax-equivalent sigmoid of their difference.

The loss includes per-image squared reconstruction Frobenius error, 0.1 times the encoder Jacobian squared Frobenius norm, the SSIM-difference objective, and BCE. It does not substitute a generic SupCon objective. SSIM uses the paper's K1=0.01 and K2=0.2. Training defaults include AdamW, batch 128, learning rate 0.0008 and exponential decay 0.95.

Training malware entries must have nonempty `family` strings. Pair groups are benign–benign, same-family malware–malware, and benign–malware. Test family labels are never used for inference.

## Explicit implementation choices and ambiguities

- Figure 3 omits padding, decoder kernel sizes and activations. The implemented encoder padding is `(1,0)`; contrastive padding `(0,1,0,0)`; decoder kernels are 4 with stride 2 and padding `(0,1)`. These give the stated spatial dimensions. Hidden activations are ReLU, with sigmoid at the contrastive output so SSIM has a fixed dynamic range of 1.
- Equation (2) calls reconstruction “MSE” but expands it as a squared Frobenius sum per image. The implementation follows the expanded equation, not a mean over pixels.
- SSIM moments are population moments over all channels/pixels. No image-window parameters are specified in ACE. The printed SSIM expression can be negative despite the paper's `[0,1]` statement; it is not silently clamped.
- Only distinct unordered pairs are used. The paper's `N(N+1)/2` count and claim that three relations cover all pairs are inconsistent with distinct pairs and malware from different families. Such different-family pairs are omitted rather than mislabeled benign/malware.
- Missing pair groups make their mean undefined. `missing_pair_policy="skip"` averages only available positive-group terms when a negative group exists; if none exist the contrastive term is zero. Set `"error"` to reject such batches. This policy is recorded, not attributed to the paper.
- Epoch limit, patience, weight decay, gradient clipping and learning-rate decay cadence are configurable training choices; no author values are asserted where the paper gives none.

## Jacobian calculation

Default `jacobian_mode="exact"` computes the Frobenius norm by grouping encoder output sites with disjoint receptive fields. The fixed encoder has receptive field 10 and stride 4, so a 3×3 spatial coloring makes same-channel supports disjoint. The sum of squared input gradients over these groups equals the full Jacobian norm. Each group's parameter gradient is accumulated separately to limit second-order graph retention. The resulting loss has the exact value and first-order parameter derivative; it is not intended for higher-order meta-optimization. This relies on the fixed local encoder without cross-example layers.

An explicit `"hutchinson"` mode with `jacobian_probes` provides a stochastic unbiased norm estimator. It is an approximation option and is recorded as such; it is not silently substituted for the exact default. Exact Jacobian training may be expensive. No execution or performance measurement was performed while adding this code.

## Inputs and use

Provide `inputs.apk_manifest` as described in [EXTERNAL_BASELINES.md](EXTERNAL_BASELINES.md). The common dataset index supplies labels, split identities and training family labels. Config sections are `representation`, `model`, `training`; `representation.max_dex_bytes` limits uncompressed primary DEX size and defaults to 512 MiB. `model` accepts `jacobian_mode`, `jacobian_probes`, `contractive_weight`, and `missing_pair_policy`.

Output includes image caches, model weights/configuration, validation/test predictions, validation selection, resource measurements and provenance. Source edits were statically inspected only; no result is copied from the manuscript.

Training DEX images are prepared before classifier epoch timing and their preparation time is recorded separately. Validation/test extraction and transforms occur on demand outside training phases. These classifier resource records are not a uniform raw-APK end-to-end comparison with the other methods.
