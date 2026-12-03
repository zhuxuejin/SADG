"""ACE mathematical/representation regression checks; not executed during editing."""
from types import SimpleNamespace
import zipfile

import pytest
import torch
from torch import nn

from sadg.external.ace import ACE, contrastive_loss, dex_image, ssim_matrix


def test_exact_coloring_matches_full_jacobian_value_and_parameter_gradient():
    # Same RF=10/stride=4 geometry as ACE, with tiny channels/input so an
    # independent full Jacobian is feasible. Compare gradients, not just values.
    torch.manual_seed(7)
    encoder = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.Sigmoid(), nn.MaxPool2d(2),
                            nn.Conv2d(2, 1, 3), nn.Sigmoid(), nn.MaxPool2d(2)).double()
    x = torch.randn(2, 1, 14, 14, dtype=torch.float64, requires_grad=True)
    holder = SimpleNamespace(encoder=encoder, jacobian_mode="exact", jacobian_probes=1)
    colored = ACE.jacobian_penalty(holder, x, encoder(x))
    parameters = tuple(encoder.parameters())
    actual_grad = torch.autograd.grad(colored, parameters, allow_unused=True)
    full = torch.autograd.functional.jacobian(encoder, x, create_graph=True)
    expected = full.square().sum() / len(x)
    expected_grad = torch.autograd.grad(expected, parameters, allow_unused=True)
    torch.testing.assert_close(colored.detach(), expected.detach(), rtol=1e-8, atol=1e-10)
    for actual, wanted in zip(actual_grad, expected_grad):
        if wanted is None:
            assert actual is None or torch.count_nonzero(actual) == 0
        else:
            torch.testing.assert_close(actual, wanted, rtol=1e-7, atol=1e-9)


def test_dex_image_reads_primary_dex_without_disassembly(tmp_path):
    apk = tmp_path / "fixture.apk"
    with zipfile.ZipFile(apk, "w") as archive:
        archive.writestr("classes.dex", b"dex\n035\0" + bytes(range(256)))
        archive.writestr("classes2.dex", b"secondary content is not concatenated")
    result = dex_image(apk)
    assert result.shape == (1, 512, 512)
    assert torch.isfinite(result).all() and result.max() <= 255
    with pytest.raises(ValueError, match="size limit"):
        dex_image(apk, max_dex_bytes=4)


def test_ssim_and_relationship_masks_exclude_other_malware_families():
    images = torch.ones(5, 1, 3, 3)
    labels = torch.tensor([0, 0, 1, 1, 1])
    loss, counts = contrastive_loss(images, labels, ["", "", "a", "a", "b"])
    assert counts == [1, 1, 6]
    torch.testing.assert_close(ssim_matrix(images), torch.ones(5, 5))
    assert loss.item() == 1.


def test_missing_groups_are_not_fabricated():
    images = torch.ones(2, 1, 3, 3, requires_grad=True)
    labels = torch.tensor([1, 1])
    value, counts = contrastive_loss(images, labels, ["a", "b"])
    assert counts == [0, 0, 0] and value.item() == 0
    with pytest.raises(ValueError, match="lacks"):
        contrastive_loss(images, labels, ["a", "b"], missing_pair_policy="error")
