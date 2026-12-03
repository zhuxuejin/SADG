"""ACE DEX-image model and hierarchical objective (JIOT 2025, Figs. 3-4/Eqs. 2-8).

Padding, activation, missing-pair and Jacobian implementation choices are
explicit; this is an independent implementation, not the authors' repository.
"""
from pathlib import Path
import math
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import Experiment, fit_neural, load_spec
from ..io import write_json


def dex_image(apk_path, *, max_dex_bytes=536870912):
    """Figure 4 uses classes.dex only. No disassembly or APK execution."""
    if type(max_dex_bytes) is not int or max_dex_bytes < 1:
        raise ValueError("max_dex_bytes must be a positive integer")
    with zipfile.ZipFile(apk_path) as archive:
        members = [member for member in archive.infolist() if member.filename == "classes.dex"]
        if len(members) != 1 or not 0 < members[0].file_size <= max_dex_bytes:
            raise ValueError("ACE requires exactly one nonempty classes.dex within the configured size limit")
        raw = archive.read(members[0])
    if not raw.startswith(b"dex\n"):
        raise ValueError("classes.dex does not have a standard DEX magic header")
    side = math.isqrt(len(raw))
    side += side * side < len(raw)
    data = np.zeros(side * side, dtype=np.float32)
    data[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    tensor = torch.from_numpy(data).reshape(1, 1, side, side)
    # Keep the paper's byte scale; normalization is not specified in the paper.
    return F.interpolate(tensor, size=(512, 512), mode="bilinear", align_corners=False)[0]


def ssim_matrix(images, dynamic_range=1.):
    """Equation 4, global population moments; K1=.01, K2=.2 (as printed)."""
    if not math.isfinite(dynamic_range) or dynamic_range <= 0:
        raise ValueError("SSIM dynamic_range must be positive")
    flat = images.flatten(1)
    means = flat.mean(1)
    centered = flat - means[:, None]
    covariance = centered @ centered.T / flat.shape[1]
    variance = covariance.diag().clamp_min(0)
    c1, c2 = (.01 * dynamic_range) ** 2, (.2 * dynamic_range) ** 2
    return ((2 * means[:, None] * means[None, :] + c1) * (2 * covariance + c2) /
            ((means[:, None].square() + means[None, :].square() + c1) *
             (variance[:, None] + variance[None, :] + c2)))


def contrastive_loss(images, labels, families, *, missing_pair_policy="skip"):
    """Eq. 6: benign/benign, same-family malware, benign/malware pairs.

    Self-pairs and different-family malware pairs are excluded. The prose's
    claim that the three groups exhaust all pairs is not mathematically true.
    """
    if missing_pair_policy not in {"skip", "error"}:
        raise ValueError("missing_pair_policy must be skip or error")
    n = len(labels)
    if len(families) != n:
        raise ValueError("One family label per APK is required")
    similar = ssim_matrix(images)
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=labels.device), diagonal=1)
    benign = labels == 0
    malware = labels == 1
    same = torch.tensor([[a == b for b in families] for a in families], device=labels.device)
    masks = [upper & benign[:, None] & benign[None, :],
             upper & malware[:, None] & malware[None, :] & same,
             upper & (labels[:, None] != labels[None, :])]
    counts = [int(mask.sum()) for mask in masks]
    if missing_pair_policy == "error" and not all(counts):
        raise ValueError(f"ACE batch lacks one of its three pair groups: {counts}")
    # An absent group has no mean; do not substitute a fake zero similarity.
    if not counts[2]:
        return images.sum() * 0., counts
    negative = similar[masks[2]].mean()
    terms = [1. - F.relu(similar[mask].mean() - negative)
             for mask, count in zip(masks[:2], counts[:2]) if count]
    return (torch.stack(terms).mean() if terms else images.sum() * 0.), counts


class ACE(nn.Module):
    def __init__(self, *, jacobian_mode="exact", jacobian_probes=1,
                 contractive_weight=.1, missing_pair_policy="skip"):
        super().__init__()
        if jacobian_mode not in {"exact", "hutchinson"}:
            raise ValueError("jacobian_mode must be exact or hutchinson")
        if type(jacobian_probes) is not int or jacobian_probes < 1:
            raise ValueError("jacobian_probes must be positive")
        if not math.isfinite(contractive_weight) or contractive_weight < 0:
            raise ValueError("contractive_weight must be nonnegative")
        if missing_pair_policy not in {"skip", "error"}:
            raise ValueError("missing_pair_policy must be skip or error")
        self.jacobian_mode, self.jacobian_probes = jacobian_mode, jacobian_probes
        self.contractive_weight, self.missing_pair_policy = contractive_weight, missing_pair_policy
        # Padding is not specified. These explicit choices reproduce Fig. 3's
        # 512 -> 127 -> 27 spatial sizes without interpolating latent features.
        self.encoder = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                     nn.Conv2d(16, 16, 3), nn.ReLU(), nn.MaxPool2d(2))
        self.decoder = nn.Sequential(nn.ConvTranspose2d(16, 16, 4, stride=2), nn.ReLU(),
                                     nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1))
        self.contrastive = nn.Sequential(nn.Conv2d(16, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
                                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                         nn.Conv2d(32, 64, 3), nn.ReLU(),
                                         nn.Conv2d(64, 8, 3), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(8 * 27 * 27, 1024), nn.ReLU(),
                                        nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 128), nn.ReLU(),
                                        nn.Linear(128, 2))

    def forward(self, batch):
        device = next(self.parameters()).device
        x = torch.stack([sample["image"] for sample in batch]).to(device)
        if x.shape[1:] != (1, 512, 512):
            raise ValueError("ACE needs 1x512x512 DEX images")
        if self.training:
            x.requires_grad_(True)
        latent = self.encoder(x)
        encoded = self.contrastive(latent)
        result = {"logits": self.classifier(encoded)}
        if self.training:
            result.update({"input": x, "latent": latent, "encoded": encoded,
                           "reconstruction": self.decoder(latent),
                           "families": [sample["family"] for sample in batch]})
        return result

    def jacobian_penalty(self, x, latent):
        """Exact Frobenius norm using disjoint receptive-field color classes.

        The fixed encoder has receptive field 10 and stride 4. Outputs spaced
        three sites apart have disjoint input supports. For each channel and
        (row mod 3, col mod 3), the squared norm of the gradient of their SUM
        equals the sum of squared individual Jacobian rows; no cross terms.

        Accumulate exact first-order parameter gradients one color at a time
        to avoid keeping 144 second-order graphs. The returned surrogate has
        the exact value and parameter gradient, but not higher derivatives.
        Hutchinson is an explicitly selected unbiased estimator, not default.
        """
        parameters = tuple(self.encoder.parameters())
        gradients = [torch.zeros_like(p) for p in parameters]
        total = x.new_zeros(())
        if self.jacobian_mode == "exact":
            selectors = ((channel, row, col) for channel in range(latent.shape[1])
                         for row in range(3) for col in range(3))
        else:
            selectors = (None for _ in range(self.jacobian_probes))
        for selector in selectors:
            if selector is None:
                signs = torch.empty_like(latent).bernoulli_(.5).mul_(2).sub_(1)
                scalar = (latent * signs).sum()
                divisor = len(x) * self.jacobian_probes
            else:
                channel, row, col = selector
                scalar = latent[:, channel, row::3, col::3].sum()
                divisor = len(x)
            derivative = torch.autograd.grad(scalar, x, create_graph=True, retain_graph=True)[0]
            term = derivative.square().sum() / divisor
            pieces = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
            with torch.no_grad():
                total += term.detach()
                for accumulator, piece in zip(gradients, pieces):
                    if piece is not None:
                        accumulator.add_(piece)
            del derivative, term, pieces
        return total + sum(((p - p.detach()) * g).sum() for p, g in zip(parameters, gradients))


def hierarchical_loss(model, result, labels):
    # Eq. 2/8 specifies per-image squared Frobenius sums, averaged over APKs.
    reconstruction = (result["input"] - result["reconstruction"]).flatten(1).square().sum(1).mean()
    contraction = model.jacobian_penalty(result["input"], result["latent"])
    contrastive, counts = contrastive_loss(result["encoded"], labels, result["families"],
                                           missing_pair_policy=model.missing_pair_policy)
    result["pair_counts"] = counts
    binary = result["logits"][:, 1] - result["logits"][:, 0]
    classification = F.binary_cross_entropy_with_logits(binary, labels.float())
    return reconstruction + model.contractive_weight * contraction + contrastive + classification


def train(dataset_path, split_path, output, config=None, inputs=None, seed=42):
    config = load_spec(config)
    if set(config) - {"representation", "model", "training"}:
        raise ValueError("ACE config sections: representation, model, training")
    context = Experiment(dataset_path, split_path, output, seed, inputs)
    model_options = dict(config.get("model", {}))
    representation = {"max_dex_bytes": 536870912, **config.get("representation", {})}
    if set(representation) != {"max_dex_bytes"}:
        raise ValueError("Unknown ACE representation option")
    # Family labels are required only in training; held-out family information
    # must not be consulted by feature extraction or inference.
    for entry in context.entries("train"):
        family = entry.get("family")
        if entry["label"] == 1 and (not isinstance(family, str) or not family.strip()):
            raise ValueError(f"ACE training needs a malware family label: {entry['apk_id']}")
    cache = context.output / "dex_images"
    cache.mkdir()
    train_ids = set(context.split["train"])

    def load_example(index):
        entry = context.dataset.entries[index]
        # Index, not an untrusted APK ID, is used as a cache filename.
        path = cache / f"{index:08d}.npy"
        if path.exists():
            image = torch.from_numpy(np.load(path, allow_pickle=False))
        else:
            image = dex_image(context.load_apk(entry["apk_id"]), **representation)
            np.save(path, image.numpy(), allow_pickle=False)
        family = (entry["family"].strip()
                  if entry["apk_id"] in train_ids and entry["label"] == 1 else "")
        return {"image": image, "family": family}

    model = ACE(**model_options)
    preparation_started = time.perf_counter()
    for index in context.groups["train"]:
        context.load(load_example, index, "train")
    preparation_seconds = time.perf_counter() - preparation_started
    training = {"batch_size": 128, "lr": .0008, "optimizer": "adamw", "scheduler_gamma": .95,
                **config.get("training", {})}
    metadata = {"method": "ACE", "doi": "10.1109/JIOT.2025.3553865", "config": config,
                "representation": representation, "jacobian_mode": model.jacobian_mode,
                "contractive_weight": model.contractive_weight,
                "training_image_preparation_seconds": preparation_seconds,
                "resource_scope": "Training images prepared before epoch timing; validation/test transforms occur only on demand outside training phases",
                "implementation_choices": ["classes.dex only (Figure 4), raw byte scale",
                    "explicit padding and transposed-convolution kernels recover stated spatial sizes",
                    "ReLU hidden layers; sigmoid contrastive output with SSIM L=1",
                    "global SSIM population moments over all channels/pixels; K2=0.2",
                    "distinct pairs only; different-family malware pairs excluded",
                    f"absent batch pair groups: {model.missing_pair_policy}",
                    "reconstruction reduced as Eq.2 squared Frobenius sum per APK",
                    "epochs/patience/weight decay use recorded configurable settings"]}
    write_json(context.output / "config.json", config)
    return fit_neural(context, model, load_example, training, hierarchical_loss, metadata)
