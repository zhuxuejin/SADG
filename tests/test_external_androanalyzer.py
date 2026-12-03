"""Static-authored tests; use fake DAD/Doc2Vec inputs, never real APK execution."""
import hashlib
import json
import sys
from collections import namedtuple
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from sadg.external import android_extract as extraction
from sadg.external import androanalyzer as implementation


def dad_ast(name="sample"):
    return {"body": ["BlockStatement", None, [["ReturnStatement", ["Local", name]]]],
            "comments": [], "flags": ["public"], "params": [], "ret": ["TypeName", "void", 0],
            "triple": ["sample/Owner", name, "()V"]}


def node(identity, external=False, word="train-only"):
    ast = dad_ast(word) if not external else None
    return {"id": identity, "external": external, "access_flags": 0x9,
            "has_code": not external, "opcodes": [], "opcodes_values": [],
            "ast": ast, "ast_text": repr(ast) if ast else None}


def record(identity="a" * 64, word="train-only"):
    return {"apk_id": identity,
            "methods": [node("Lapp/A;->run()V", word=word),
                        node("Landroid/Sensitive;->send()V", True),
                        node("Lapp/Irrelevant;->other()V")],
            "calls": [{"source": "Lapp/A;->run()V", "target": "Landroid/Sensitive;->send()V", "count": 3}]}


@pytest.fixture(autouse=True)
def forbid_processes_and_real_android_dependencies(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Tests must not invoke a decoder process or load real Androguard")
    monkeypatch.setattr("subprocess.run", forbidden)
    monkeypatch.setattr(extraction, "_dependencies", forbidden)


def test_sfcg_uses_unbounded_reverse_reachability_and_keeps_external_nodes():
    value = record()
    value["methods"].extend([node("Lapp/Ancestor;->root()V"), node("Lapp/Cycle;->loop()V")])
    value["calls"].extend([
        {"source": "Lapp/Ancestor;->root()V", "target": "Lapp/A;->run()V", "count": 1},
        {"source": "Lapp/Cycle;->loop()V", "target": "Lapp/Ancestor;->root()V", "count": 1},
        {"source": "Lapp/Ancestor;->root()V", "target": "Lapp/Cycle;->loop()V", "count": 1},
        {"source": "Lapp/A;->run()V", "target": "Lapp/Irrelevant;->other()V", "count": 1}])
    methods, edges = implementation.sfcg(value, ["android.Sensitive.send"])
    names = {method["id"] for method in methods}
    assert len(names) == 4 and "Lapp/Irrelevant;->other()V" not in names
    assert "Landroid/Sensitive;->send()V" in names
    assert edges.shape == (2, 4)
    all_methods, _ = implementation.sfcg(value, ["not.present.API"])
    assert len(all_methods) == len(value["methods"])


def test_ast_tokens_require_real_structured_fields_and_preserve_nesting():
    method = node("Lapp/A;->run()V")
    tokens = implementation.ast_tokens(method)
    assert tokens.count("[") == tokens.count("]") > 0
    assert "BlockStatement" in tokens and "ReturnStatement" in tokens
    assert "train-only" in tokens
    with pytest.raises(ValueError, match="six-field"):
        implementation.ast_tokens({"id": "fake", "ast": {"instructions": ["return-void"]},
                                   "ast_text": "['return-void']"})


def test_official_taxonomy_discrepancy_is_explicit_and_no_api_is_invented():
    names, metadata = implementation.load_taxonomy()
    assert len(names) == len(set(names)) == 400
    assert metadata["reserved_unused_slots"] == 1 and metadata["unknown_api_slot"] == 401
    assert metadata["source"]["commit"] == "94b7d74a09919b5fd5d2c44fb0a8f2c4dc2fb7ed"
    with pytest.raises(ValueError, match="401"):
        implementation.load_taxonomy(require_401=True)


def test_explicit_taxonomy_override_keeps_order_and_rejects_duplicates(tmp_path):
    names = [f"android.Example.method{i}" for i in range(401)]
    path = tmp_path / "apis.json"
    path.write_text(json.dumps(names), encoding="utf-8")
    loaded, metadata = implementation.load_taxonomy(path, require_401=True)
    assert loaded == names and metadata["reserved_unused_slots"] == 0
    names[-1] = names[0]
    path.write_text(json.dumps(names), encoding="utf-8")
    with pytest.raises(ValueError):
        implementation.load_taxonomy(path)


def test_feature_layout_separates_ast_api_and_structural_blocks(monkeypatch):
    monkeypatch.setattr(implementation, "structural_features", lambda count, edges, options:
                        (np.full((count, 10), 7., dtype=np.float32), {}))
    doc2vec = SimpleNamespace(random=np.random.RandomState(1),
                             infer_vector=lambda tokens, epochs: np.ones(200, dtype=np.float32))
    features, details = implementation.feature_graph(record(), ["android.Sensitive.send"], doc2vec)
    x = features["x"]
    positions = {identity: i for i, identity in enumerate(details["function_ids"])}
    internal, external = x[positions["Lapp/A;->run()V"]], x[positions["Landroid/Sensitive;->send()V"]]
    assert x.shape == (2, 630)
    assert internal[0] == 0 and external[0] == 1
    assert internal[1] == internal[4] == 1  # public and static
    assert np.all(internal[18:218] == 1) and np.all(internal[218:620] == 0)
    assert np.all(external[1:218] == 0) and external[218] == 1
    assert external[218:620].sum() == 1
    assert np.all(x[:, 618] == 0)  # reserved sensitive slot
    assert np.all(x[:, 620:] == 7)
    unknown, info = implementation.feature_graph(record(), ["absent.Api.call"], doc2vec)
    position = info["function_ids"].index("Landroid/Sensitive;->send()V")
    assert unknown["x"][position, 619] == 1


def test_doc2vec_fitting_cannot_read_held_out_ast_corpus(tmp_path, monkeypatch):
    paths = []
    for role, identity, token in (("train", "a" * 64, "TRAIN_ONLY_TOKEN"),
                                   ("test", "b" * 64, "HELDOUT_SECRET_TOKEN")):
        path = tmp_path / f"{role}.json"
        path.write_text(json.dumps(record(identity, token)), encoding="utf-8")
        paths.append(path)
    module = ModuleType("gensim.models.doc2vec")
    module.TaggedDocument = namedtuple("TaggedDocument", "words tags")

    class FakeDoc2Vec:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.wv = ["known"]

        def build_vocab(self, corpus):
            self.built = list(corpus)
            self.corpus_count = len(self.built)

        def train(self, corpus, **kwargs):
            self.trained = list(corpus)

        def save(self, path):
            self.saved = path

    module.Doc2Vec = FakeDoc2Vec
    monkeypatch.setitem(sys.modules, "gensim", ModuleType("gensim"))
    monkeypatch.setitem(sys.modules, "gensim.models", ModuleType("gensim.models"))
    monkeypatch.setitem(sys.modules, "gensim.models.doc2vec", module)
    monkeypatch.setattr(implementation, "version", lambda _: "mock")
    model, metadata = implementation.fit_ast2vec([paths[0]], ["android.Sensitive.send"],
                                                 tmp_path / "model", options={"min_count": 1})
    words = {token for document in model.built + model.trained for token in document.words}
    assert "TRAIN_ONLY_TOKEN" in words and "HELDOUT_SECRET_TOKEN" not in words
    assert metadata["training_documents"] == 1
    assert model.kwargs["vector_size"] == 200 and model.kwargs["epochs"] == 50


def test_model_has_one_pool_after_three_gcn_layers_and_trainable_logits():
    torch.manual_seed(4)
    model = implementation.AndroAnalyzer(hidden_dim=8, pooling_ratio=.5, dropout=0.)
    examples = [{"x": np.ones((3, 630), dtype=np.float32),
                 "edge_index": np.asarray([[0, 1], [1, 2]], dtype=np.int64)},
                {"x": np.ones((1, 630), dtype=np.float32),
                 "edge_index": np.empty((2, 0), dtype=np.int64)}]
    output = model(examples)["logits"]
    assert output.shape == (2, 2) and torch.isfinite(output).all()
    assert len(model.convolutions) == 3
    assert model.score.weight.in_features == 24
    assert model.classifier[0].in_features == 48
    torch.nn.functional.cross_entropy(output, torch.tensor([0, 1])).backward()
    assert all(layer.weight.weight.grad is not None for layer in model.convolutions)


def test_real_extraction_adapter_uses_dad_and_preserves_opcode_bytes(tmp_path, monkeypatch):
    path = tmp_path / "not-an-executable.apk"
    path.write_bytes(b"mock content; analysed only by injected test objects")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    class Method:
        def __init__(self, owner, name, external=False):
            self.owner, self.name, self.external = owner, name, external
        def get_class_name(self): return self.owner
        def get_name(self): return self.name
        def get_descriptor(self): return "()V"
        def get_access_flags(self): return 1
        def get_code(self): return None if self.external else object()
        def get_instructions(self):
            for name, value in (("nop", 0), ("invoke-static", 113), ("packed-switch-payload", 256), ("return-void", 14)):
                yield SimpleNamespace(get_name=lambda n=name: n, get_op_value=lambda v=value: v)
    internal, external = Method("Lapp/A;", "run"), Method("Landroid/Sensitive;", "send", True)
    inner_analysis = SimpleNamespace(get_method=lambda: internal, is_external=lambda: False)
    outer_analysis = SimpleNamespace(get_method=lambda: external, is_external=lambda: True, get_xref_to=lambda: [])
    inner_analysis.get_xref_to = lambda: [(None, outer_analysis, 4), (None, outer_analysis, 8)]
    analysis = SimpleNamespace(get_methods=lambda: [inner_analysis, outer_analysis])
    dex = SimpleNamespace(get_classes=lambda: [SimpleNamespace(get_methods=lambda: [internal])])
    apk = SimpleNamespace(**{f"get_{kind}": lambda: ["app.A"] for kind in ("activities", "services", "receivers", "providers")})
    dad_calls = []
    class DAD:
        def __init__(self, value):
            assert value is inner_analysis
        def process(self, *, doAST):
            dad_calls.append(doAST)
        def get_ast(self): return dad_ast()
    monkeypatch.setattr(extraction, "_dependencies", lambda: (lambda _: (apk, [dex], analysis), DAD, "4.1.mock"))
    result = extraction.extract_android_apk(path, expected_sha256=digest, include_ast=True,
                                            ast_sensitive_apis=["android.Sensitive.send"])
    assert result["sha256"] == digest and dad_calls == [True]
    assert result["opcode_values"] == [0, 113, 14]
    assert result["opcode_sequence"] == ["nop", "invoke-static", "return-void"]
    assert result["calls"][0]["count"] == 2
    assert result["metadata"]["omitted_instruction_payloads"] == 1
    internal_result = next(method for method in result["methods"] if not method["external"])
    assert internal_result["ast"]["body"][0] == "BlockStatement"
    assert internal_result["opcodes_values"] == [0, 113, 14]
    assert result["component_classes"]["activities"] == ["Lapp/A;"]


def test_extraction_rejects_hash_mismatch_before_loading_android(tmp_path):
    path = tmp_path / "anything.apk"
    path.write_bytes(b"only a fixture")
    with pytest.raises(ValueError, match="SHA-256"):
        extraction.extract_android_apk(path, expected_sha256="a" * 64)


def test_training_defers_test_apk_extraction_until_after_selection(tmp_path, monkeypatch):
    from sadg.external import common
    identities = [letter * 64 for letter in "abc"]
    events = []

    class Context:
        def __init__(self, dataset, split, output, seed, inputs=None):
            self.output = output
            output.mkdir(parents=True, exist_ok=True)
            self.inputs = {}
            self.groups = {"train": [0], "validation": [1], "test": [2]}
            self.dataset = SimpleNamespace(entries=[{"apk_id": identity, "sha256": identity, "label": i % 2}
                                                    for i, identity in enumerate(identities)])
        def load_apk(self, identity):
            events.append(("apk", identity))
            return identity
        def load(self, loader, index, role):
            return loader(index)

    def extract(path, *, expected_sha256, **kwargs):
        value = record(expected_sha256)
        value["metadata"] = {"mock": True}
        return value

    def fit_ast(paths, names, output, **kwargs):
        assert len(paths) == 1
        assert json.loads(paths[0].read_text(encoding="utf-8"))["apk_id"] == identities[0]
        assert events == [("apk", identities[0])]
        return object(), {"settings": {"infer_epochs": 1}}

    def features(value, names, fitted, **kwargs):
        return {"x": np.ones((1, 630), np.float32), "edge_index": np.empty((2, 0), np.int64)}, {
            "nodes": 1, "edges": 0, "function_ids": ["Lapp/A;->run()V"]}

    def fit_classifier(context, model, loader, options, **kwargs):
        assert events == [("apk", identities[0])]
        loader(1)
        assert events == [("apk", identities[0]), ("apk", identities[1])]
        events.append(("selected", None))
        loader(2)
        loader(2)  # the same run's cache does not repeat extraction
        assert events[-2:] == [("selected", None), ("apk", identities[2])]
        return {"mock_metric": 1.}

    monkeypatch.setattr(common, "Experiment", Context)
    monkeypatch.setattr(common, "fit_neural", fit_classifier)
    monkeypatch.setattr(implementation, "load_taxonomy", lambda *args, **kwargs: (["android.Sensitive.send"], {}))
    monkeypatch.setattr(implementation, "extract_android_apk", extract)
    monkeypatch.setattr(implementation, "fit_ast2vec", fit_ast)
    monkeypatch.setattr(implementation, "feature_graph", features)
    monkeypatch.setattr(implementation, "AndroAnalyzer", lambda **kwargs: object())
    monkeypatch.setattr(implementation, "version", lambda _: "mock")
    assert implementation.train("unused", "unused", tmp_path / "output") == {"mock_metric": 1.}
