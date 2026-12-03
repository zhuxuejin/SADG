"""Call-site evidence must survive storage and explain aggregate FCG counts."""
import copy
import json

import pytest

from sadg.data import build_index, cache_tokenized_dataset, GraphDataset, graph_from_dict, load_graph, save_graph
from sadg.tokenize import TOKENIZER_VERSION


def audited_graph():
    source, target = "Lapp/A;->start()V", "Lapp/B;->run()V"
    sites = [{"source": source, "site_id": f"{source}@instruction:{i}",
              "instruction_index": i, "opcode": "invoke-static", "declared_target": target,
              "registers": [], "resolutions": [{"target": target, "rule": "static"}],
              "external_targets": [], "unresolved_reasons": []} for i in range(2)]
    return {"apk_id": "fixture", "label": 0, "metadata": {"synthetic": True},
            "functions": [
                {"function_id": source, "blocks": [[f"invoke-static {{}}, {target}",
                   f"invoke-static {{}}, {target}", "return-void"]], "edges": []},
                {"function_id": target, "blocks": [["return-void"]], "edges": [],
                 "register_aliases": {"p0": "v2"}}],
            "calls": [{"source": source, "target": target, "count": 2}], "call_sites": sites}


def test_callsite_records_roundtrip_cache_and_small_index(tmp_path):
    value = audited_graph()
    source = tmp_path / "source"
    path = source / "graphs" / "graph.json"
    save_graph(graph_from_dict(value, 128), path, 128)
    entries = build_index(source, [path], 128)
    assert "call_sites" not in entries[0]
    assert load_graph(path, 128).call_sites == value["call_sites"]
    cache_tokenized_dataset(source, tmp_path / "cache", 128)
    cached = GraphDataset(tmp_path / "cache", 128)[0]
    assert cached.call_sites == value["call_sites"]
    assert cached.functions[1].register_aliases == {"p0": "v2"}
    save_graph(cached, tmp_path / "restored.json", 128)
    assert load_graph(tmp_path / "restored.json", 128).call_counts.tolist() == [2.0]


def test_two_resolution_rules_do_not_double_count_a_single_site():
    value = audited_graph()
    value["call_sites"][0]["resolutions"].append(
        {"target": value["calls"][0]["target"], "rule": "another-rule"})
    assert graph_from_dict(value).call_counts.tolist() == [2.0]


@pytest.mark.parametrize("mutation", ["lost_site", "count", "position", "duplicate", "opcode", "target"])
def test_invalid_audit_cannot_silently_authenticate_counts(mutation):
    value = audited_graph()
    if mutation == "lost_site":
        value["call_sites"].pop()
    elif mutation == "count":
        value["calls"][0]["count"] = 3
    elif mutation == "position":
        value["call_sites"][0]["instruction_index"] = 200
    elif mutation == "duplicate":
        value["call_sites"].append(copy.deepcopy(value["call_sites"][0]))
    elif mutation == "opcode":
        value["call_sites"][0]["opcode"] = "invoke-virtual"
    else:
        value["call_sites"][0]["resolutions"][0]["target"] = "Lmissing/A;->run()V"
    with pytest.raises(ValueError, match="call_sites"):
        graph_from_dict(value)


def test_legacy_external_graph_without_audit_remains_loadable():
    value = audited_graph()
    del value["call_sites"]
    assert graph_from_dict(value).call_sites is None
    value["call_sites"] = []
    with pytest.raises(ValueError, match="distinct-site counts"):
        graph_from_dict(value)


@pytest.mark.parametrize("aliases", [{"v0": "p1"}, {"p0": "v2", "p1": "v4"}, {"p2": "v1"}])
def test_register_aliases_must_describe_a_consistent_parameter_frame(aliases):
    value = audited_graph()
    value["functions"][1]["register_aliases"] = aliases
    with pytest.raises(ValueError, match="register_aliases"):
        graph_from_dict(value)


@pytest.mark.parametrize("version", [None, "sadg-typed-smali-v1"])
def test_unmarked_or_old_encoded_features_require_regeneration(version):
    value = {"apk_id": "encoded", "label": 0,
             "functions": [{"function_id": "LA;->a()V", "blocks": [[[1, 2]]], "edges": []}],
             "tokenization": {"feature_buckets": 128}}
    if version:
        value["tokenization"]["version"] = version
    with pytest.raises(ValueError, match="tokenization version"):
        graph_from_dict(value, 128)
    value["tokenization"]["version"] = TOKENIZER_VERSION
    assert graph_from_dict(value, 128).functions[0].blocks == [[[1, 2]]]
