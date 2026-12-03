import copy
import hashlib
import json

import numpy as np
import pytest

from sadg.data import GraphDataset, cache_tokenized_dataset, fit_chunk_length, graph_from_dict, load_graph, save_graph
from sadg.synthetic import write_synthetic_dataset
from sadg.tokenize import instruction_features, tokenize_blocks
from sadg.tokenize import TOKENIZER_VERSION


def raw_graph():
    return {"apk_id": "unit", "label": 1, "metadata": {}, "functions": [
        {"function_id": "La;->a()V", "blocks": [["const/4 v0, 1", "return-void"]], "edges": [], "sensitive": True}],
        "calls": []}


def test_graph_validation_rejects_bad_edges_and_counts():
    value = raw_graph()
    value["calls"] = [{"source": "La;->a()V", "target": "La;->a()V", "count": 0}]
    with pytest.raises(ValueError, match="positive integer"):
        graph_from_dict(value)
    value = raw_graph()
    value["functions"][0]["edges"] = [[0, 1]]
    with pytest.raises(ValueError, match="endpoint"):
        graph_from_dict(value)
    value = raw_graph()
    value["functions"][0]["blocks"] = [[]]
    with pytest.raises(ValueError, match="empty function"):
        graph_from_dict(value)


def test_round_trip_and_empty_shape(tmp_path):
    graph = graph_from_dict(raw_graph(), 128)
    assert graph.edges.shape == (0, 2)
    assert graph.functions[0].edges.shape == (0, 2)
    output = tmp_path / "g.json"
    save_graph(graph, output, 128)
    restored = load_graph(output, 128)
    assert restored.functions[0].blocks == graph.functions[0].blocks
    assert restored.functions[0].raw_blocks == graph.functions[0].raw_blocks


def test_tokenization_register_and_application_identifier_invariance():
    first = tokenize_blocks([["move v0, p1", "invoke-static {v0}, La/foo/Name;->special(I)V"]], 256)
    second = tokenize_blocks([["move v18, p9", "invoke-static {v18}, Lz/bar/Other;->renamed(I)V"]], 256)
    assert first == second
    assert all(0 < item < 256 for block in first for instruction in block for item in instruction)
    assert "str2:a#" in instruction_features('const-string v0, "a#b" # trailing comment')


def test_dataset_is_lazy_and_checks_provenance(tmp_path):
    write_synthetic_dataset(tmp_path, count=40)
    dataset = GraphDataset(tmp_path)
    assert len(dataset) == 40
    assert all(entry["synthetic"] is True for entry in dataset.entries)
    assert len(dataset[0].functions) >= 3
    assert fit_chunk_length(dataset, [dataset.entries[0]["apk_id"]]) >= 1
    target = tmp_path / dataset.entries[0]["path"]
    target.write_text(target.read_text() + " ")
    # Index metadata construction does not parse or retain complete graphs.
    dataset2 = GraphDataset(tmp_path)
    with pytest.raises(ValueError, match="content SHA-256"):
        dataset2[0]


def test_preencoded_requires_exact_bucket_contract():
    value = raw_graph()
    value["functions"][0]["blocks"] = [[[1, 2]]]
    with pytest.raises(ValueError, match="feature_buckets"):
        graph_from_dict(value, 128)
    value["tokenization"] = {"feature_buckets": 128, "version": TOKENIZER_VERSION}
    assert graph_from_dict(value, 128).functions[0].blocks == [[[1, 2]]]


def test_cache_keeps_features_and_raw_baseline_inputs(tmp_path):
    source, output = tmp_path / "source", tmp_path / "cache"
    write_synthetic_dataset(source, count=4)
    cache_tokenized_dataset(source, output, feature_buckets=128)
    raw, cached = GraphDataset(source, 128)[0], GraphDataset(output, 128)[0]
    assert raw.functions[0].blocks == cached.functions[0].blocks
    assert raw.functions[0].raw_blocks == cached.functions[0].raw_blocks
    assert cached.metadata["synthetic"] is True
    assert cached.metadata["token_cache_feature_buckets"] == 128
    assert GraphDataset(output, 128).entries[0]["tokenization_version"] == TOKENIZER_VERSION
    with pytest.raises(ValueError, match="feature_buckets"):
        GraphDataset(output, 256)[0]


def test_cache_marker_cannot_mislabel_raw_instructions():
    value = raw_graph()
    value["metadata"].update({"token_cache_feature_buckets": 128, "tokenization_version": TOKENIZER_VERSION})
    value["tokenization"] = {"feature_buckets": 128, "version": TOKENIZER_VERSION}
    with pytest.raises(ValueError, match="contains raw"):
        graph_from_dict(value, 128)


def test_raw_export_of_cache_strips_encoded_markers(tmp_path):
    source, output = tmp_path / "source", tmp_path / "cache"
    write_synthetic_dataset(source, count=4)
    cache_tokenized_dataset(source, output, 128)
    graph = GraphDataset(output, 128)[0]
    save_graph(graph, tmp_path / "raw.json", 128)
    raw = json.loads((tmp_path / "raw.json").read_text())
    assert "token_cache_feature_buckets" not in raw["metadata"]
    assert "graph_sha256" not in raw["metadata"]
    assert isinstance(raw["functions"][0]["blocks"][0][0], str)
