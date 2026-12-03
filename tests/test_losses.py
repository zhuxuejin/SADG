import math
import pytest
import torch
from sadg.losses import sadg_loss


def test_weighted_bce_pair_ranking_and_normalized_entropy():
    positive = torch.tensor(2., requires_grad=True)
    negative = torch.tensor(-1., requires_grad=True)
    outputs = [{"logit": positive, "omega": torch.tensor([.5, .5])},
               {"logit": negative, "omega": torch.tensor([1.])}]
    loss = sadg_loss(outputs, torch.tensor([1, 0]), torch.tensor([1.5, .75]))
    expected_bce = (.75 * math.log1p(math.exp(-2)) + 1.5 * math.log1p(math.exp(-1))) / 2
    assert loss["bce"].item() == pytest.approx(expected_bce)
    assert loss["ranking"].item() == pytest.approx(math.log1p(math.exp(-3)))
    assert loss["entropy"].item() == pytest.approx(.5)
    loss["loss"].backward()
    assert positive.grad < 0 and negative.grad > 0


def test_one_class_and_zero_weight_entries_finite():
    output = {"logit": torch.tensor(1., requires_grad=True), "omega": torch.tensor([0., 1.])}
    loss = sadg_loss([output], torch.tensor([1]), torch.ones(2))
    assert loss["ranking"].item() == 0.
    assert loss["entropy"].item() == 0.
    loss["loss"].backward()
    assert torch.isfinite(output["logit"].grad)
