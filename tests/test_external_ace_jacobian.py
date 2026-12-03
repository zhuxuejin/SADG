"""Mathematical cross-checks written during static review; not executed here."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sadg.external import ace


def test_colored_jacobian_matches_full_norm_and_encoder_parameter_gradients():
    torch.manual_seed(19)
    model = ace.ACE(jacobian_mode="exact")
    # Same two-convolution/two-pool receptive field and stride, with two
    # channels to make the independent full-Jacobian oracle economical.
    model.encoder = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(2, 2, 3), nn.ReLU(), nn.MaxPool2d(2)).double()
    x = torch.randn(2, 1, 30, 30, dtype=torch.float64, requires_grad=True)
    # 30 -> 15 -> 13 -> 6: each mod-3 class contains four output positions,
    # testing the disjoint-support sum rather than one-position selectors.
    parameters = tuple(model.encoder.parameters())
    full = torch.autograd.functional.jacobian(lambda value: model.encoder(value), x, create_graph=True)
    expected = full.square().sum() / len(x)
    expected_grad = torch.autograd.grad(expected, parameters, allow_unused=True)
    latent = model.encoder(x)
    actual = model.jacobian_penalty(x, latent)
    actual_grad = torch.autograd.grad(actual, parameters, allow_unused=True)
    torch.testing.assert_close(actual, expected.detach(), atol=1e-9, rtol=1e-8)
    for parameter, observed, reference in zip(parameters, actual_grad, expected_grad):
        observed = torch.zeros_like(parameter) if observed is None else observed
        reference = torch.zeros_like(parameter) if reference is None else reference
        torch.testing.assert_close(observed, reference, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("missing", [None, "", "   ", 123])
def test_training_rejects_missing_or_nonstring_malware_family(monkeypatch, tmp_path, missing):
    context = SimpleNamespace(entries=lambda role: [{"apk_id": "malware", "label": 1, "family": missing}])
    monkeypatch.setattr(ace, "Experiment", lambda *args, **kwargs: context)
    with pytest.raises(ValueError, match="needs a malware family label"):
        ace.train("unused-dataset", "unused-split", tmp_path)


def test_ssim_loss_matches_eq6_when_all_three_groups_exist():
    images = torch.tensor([[[[0., 1.], [0.25, .75]]], [[[.1, .9], [.2, .8]]],
                           [[[.9, .1], [.7, .3]]], [[[1., 0.], [.75, .25]]]], requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1])
    families = ["", "", "family-a", "family-a"]
    similarity = ace.ssim_matrix(images)
    negative = similarity[:2, 2:].mean()
    expected = 1 - (torch.relu(similarity[0, 1] - negative)
                    + torch.relu(similarity[2, 3] - negative)) / 2
    actual, counts = ace.contrastive_loss(images, labels, families)
    assert counts == [1, 1, 4]
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(torch.autograd.grad(actual, images)[0]).all()


def test_ace_does_not_treat_cross_family_malware_as_positive_pairs():
    images = torch.zeros(4, 1, 2, 2)
    labels = torch.tensor([0, 0, 1, 1])
    _, counts = ace.contrastive_loss(images, labels, ["", "", "one", "two"])
    assert counts == [1, 0, 4]
    with pytest.raises(ValueError, match="lacks one"):
        ace.contrastive_loss(images, labels, ["", "", "one", "two"], missing_pair_policy="error")
