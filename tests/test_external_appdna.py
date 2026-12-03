"""AppDNA semantic regression tests. Written for later execution; not run here."""
from collections import Counter

import numpy as np
import pytest
import torch

from sadg.external.appdna import (
    AppDNAAutoencoder, bkdr_hash, encode_graph, fixed_vector,
    ordered_user_functions, system_function_counts,
)


def record(methods, calls):
    return {"methods": [{"id": name, "external": external} for name, external in methods],
            "calls": [{"source": source, "target": target, "count": count} for source, target, count in calls],
            "component_classes": {}}


def test_bkdr_uses_unsigned_fixed_width_and_signature_not_counter():
    assert bkdr_hash("ab") == 12805
    assert bkdr_hash("ab", bits=8) == 12805 % 256
    with pytest.raises(ValueError):
        bkdr_hash("ab", bits=0)


def test_priority_is_descending_weighted_api_rank():
    counts = {"one": Counter({"api/a": 20}), "two": Counter({"api/z": 1}), "three": Counter({"api/z": 2})}
    assert ordered_user_functions(["one", "two", "three"], counts) == ["three", "two", "one"]


def test_descendant_counts_multiply_call_sites_and_break_cycles():
    graph = record([("A", False), ("B", False), ("Z", True)],
                   [("A", "B", 2), ("B", "A", 1), ("B", "Z", 3)])
    _, _, _, counts, dropped = system_function_counts(graph)
    assert counts["A"]["Z"] == 6
    assert counts["B"]["Z"] == 3
    assert dropped == [("B", "A")]


def test_user_renaming_keeps_behavior_hashes():
    api = "Ljava/lang/System;->currentTimeMillis()J"
    first = record([("Lapp/A;->go()V", False), (api, True)], [("Lapp/A;->go()V", api, 2)])
    second = record([("Lobf/Z;->x()V", False), (api, True)], [("Lobf/Z;->x()V", api, 2)])
    left, _ = encode_graph(first)
    right, _ = encode_graph(second)
    np.testing.assert_array_equal(left, right)
    assert len(left) == 2  # One package-group hash, plus the API node's hash.


def test_further_cutting_encodes_shared_nodes_once():
    api = "Ljava/lang/System;->currentTimeMillis()J"
    graph = record([("A", False), ("B", False), ("C", False), (api, True)],
                   [("A", "B", 1), ("A", "C", 1), ("B", api, 1), ("C", api, 1)])
    cut, cut_info = encode_graph(graph, {"vector_cutting": True})
    repeated, repeated_info = encode_graph(graph, {"vector_cutting": False})
    assert len(repeated) == len(cut) + 1
    assert repeated_info["visited_nodes"] == cut_info["visited_nodes"] + 1


def test_overflow_never_silently_changes_fixed_cohort():
    values = np.asarray([.2, .3, .4], dtype=np.float32)
    with pytest.raises(ValueError, match="exceeds"):
        fixed_vector(values, 2)
    np.testing.assert_array_equal(fixed_vector(values, 2, "truncate"), values[:2])
    np.testing.assert_allclose(fixed_vector(values, 4), [.2, .3, .4, 0.])


def test_autoencoder_has_two_pool_stages_and_reconstruction_shape():
    model = AppDNAAutoencoder(input_dim=9, fc_widths=(8, 4), pool_widths=(4, 2),
                             decoder_widths=(4, 5, 8), dropout=0.)
    values = torch.rand(3, 9)
    assert model.encode(values).shape == (3, 2)
    reconstruction = model(values)
    assert reconstruction.shape == values.shape
    reconstruction.square().mean().backward()
    assert model.fc1.weight.grad is not None

