"""Class-balanced BCE, APK-pair ranking, and readout entropy reward."""
import math
import torch
import torch.nn.functional as F


def sadg_loss(outputs, labels, class_weights, rank_weight=.1, entropy_weight=.01):
    if not outputs:
        raise ValueError("Cannot evaluate an empty minibatch")
    logits = torch.stack([out["logit"].reshape(()) for out in outputs])
    labels = labels.to(device=logits.device).reshape(-1)
    if len(labels) != len(outputs) or not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Provide one binary APK label per output")
    weights = torch.as_tensor(class_weights, device=logits.device, dtype=logits.dtype)
    if weights.shape != (2,) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Class weights must be two positive finite numbers")
    bce = (F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype), reduction="none")
           * weights[labels.long()]).mean()
    positive, negative = logits[labels == 1], logits[labels == 0]
    ranking = (F.softplus(negative[None, :] - positive[:, None]).mean()
               if positive.numel() and negative.numel() else logits.sum() * 0.)
    entropies = []
    for out in outputs:
        omega = out["omega"]
        if omega.numel() <= 1:
            entropies.append(omega.sum() * 0.)
        else:
            # clamp protects log(0) without clipping the actual attention weights.
            entropies.append(-(omega * omega.clamp_min(torch.finfo(omega.dtype).tiny).log()).sum()
                             / math.log(omega.numel()))
    entropy = torch.stack(entropies).mean()
    return {"loss": bce + rank_weight * ranking - entropy_weight * entropy,
            "bce": bce, "ranking": ranking, "entropy": entropy}
