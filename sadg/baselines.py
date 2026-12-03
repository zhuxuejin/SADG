"""Train-only vocabulary fitting and validation-only selection for feature baselines."""
from pathlib import Path
import re
import numpy as np
from scipy.special import expit, logit
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from .data import GraphDataset
from .io import read_json, write_json, write_rows, provenance
from .metrics import evaluate_predictions, compute_metrics, select_threshold
from .splits import validate_split

API_RE = re.compile(r"L[\w/$-]+;->[\w$<>-]+\([^)]*\)[\w\[/$;]+")


def document(graph, method):
    if method not in {"api-lr", "opcode-xgb"}:
        raise ValueError("Unknown feature baseline")
    sequences = []
    body_functions = {function.function_id for function in graph.functions}
    for function in graph.functions:
        blocks = getattr(function, "raw_blocks", None)
        if blocks is None:
            raise ValueError("Feature baselines require raw Smali instructions, not prehashed-only inputs")
        for block in blocks:
            if method == "opcode-xgb":
                # Newline separators are explicit boundaries in analyzer below.
                sequences.append(" ".join(line.strip().split()[0] for line in block if line.strip()))
            else:
                # Recovered application/third-party bodies are FCG functions,
                # not external API vocabulary. Keep external/bodyless invoke
                # targets, consistent with the graph extraction boundary.
                sequences.extend(m.group(0) for line in block for m in API_RE.finditer(line)
                                 if line.lstrip().startswith("invoke-") and m.group(0) not in body_functions)
    return "\n".join(sequences)


class OpcodeNgrams:
    """Never create n-grams spanning unrelated basic blocks/functions."""
    def __init__(self, n):
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("Maximum opcode n-gram width must be a positive integer")
        self.n = n

    def __call__(self, text):
        output = []
        for block in text.splitlines():
            tokens = block.split()
            for width in range(1, self.n + 1):
                output.extend(" ".join(tokens[i:i + width]) for i in range(len(tokens) - width + 1))
        return output


def api_analyzer(text):
    return text.splitlines()


def canonical_csr(matrix):
    """Canonical CSR ordering at the native model boundary; preserve values."""
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    matrix.data = np.ascontiguousarray(matrix.data, dtype=np.float32)
    return matrix


def _predictions(dataset, indices, probabilities):
    indices = list(indices)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 1 or len(probabilities) != len(indices):
        raise ValueError("One probability is required per APK index")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Baseline probabilities must be finite and lie in [0, 1]")
    eps = np.finfo(np.float64).eps
    logits = logit(np.clip(probabilities, eps, 1 - eps))
    # Use the same float64 logit->probability path during selection and final
    # evaluation. Mixing original float32 scores and reconstructed logits can
    # otherwise move exact-score thresholds across a tied boundary.
    return [{"apk_id": dataset.entries[i]["apk_id"], "label": int(dataset.entries[i]["label"]),
             "probability": float(expit(z)), "logit": float(z),
             "synthetic": bool(dataset.entries[i].get("synthetic", False))}
            for i, z in zip(indices, logits)]


def train_baseline(dataset_path, split_path, output, method="api-lr", seed=42, max_features=50000, trees=200):
    if method not in {"api-lr", "opcode-xgb"}:
        raise ValueError("Unknown feature baseline")
    dataset = GraphDataset(dataset_path)
    split = read_json(split_path) if not isinstance(split_path, dict) else split_path
    validate_split(dataset.entries, split, require_all=False)
    groups = {name: [dataset.id_to_index[apk_id] for apk_id in split[name]]
              for name in ("train", "validation", "test")}
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    # Test data are not read until candidate selection is finished.
    docs = {name: [document(dataset[i], method) for i in groups[name]] for name in ("train", "validation")}
    labels = np.array([dataset.entries[i]["label"] for i in groups["train"]])
    best, trials, chosen = -1., [], None
    for n in ([1] if method == "api-lr" else [1, 2, 3]):
        vectorizer = CountVectorizer(analyzer=api_analyzer if method == "api-lr" else OpcodeNgrams(n),
                                     max_features=max_features, dtype=np.float32)
        x_train = canonical_csr(vectorizer.fit_transform(docs["train"]))
        x_val = canonical_csr(vectorizer.transform(docs["validation"]))
        for parameter in ([.1, 1., 10.] if method == "api-lr" else [3, 6]):
            print(f"baseline={method} ngram={n} parameter={parameter}", flush=True)
            if method == "api-lr":
                estimator = LogisticRegression(C=parameter, class_weight="balanced", max_iter=2000, random_state=seed)
                estimator.fit(x_train, labels)
            else:
                from xgboost import XGBClassifier
                estimator = XGBClassifier(n_estimators=trees, max_depth=parameter, learning_rate=.05,
                                          objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                                          random_state=seed, n_jobs=1, subsample=1., colsample_bytree=1.)
                counts = np.bincount(labels, minlength=2)
                estimator.fit(x_train, labels, sample_weight=len(labels) / (2 * counts[labels]))
            rows = _predictions(dataset, groups["validation"], estimator.predict_proba(x_val)[:, 1])
            val_y = [row["label"] for row in rows]
            val_p = [row["probability"] for row in rows]
            threshold = select_threshold(val_y, val_p)
            score = compute_metrics(val_y, val_p, threshold)["macro_f1"]
            trial = {"ngram_max": n, "parameter": parameter, "validation_macro_f1": score, "threshold": threshold}
            trials.append(trial)
            if score > best + 1e-12:
                best, chosen = score, (vectorizer, estimator, rows, trial)
    vectorizer, estimator, validation, choice = chosen
    test_docs = [document(dataset[i], method) for i in groups["test"]]
    test = _predictions(dataset, groups["test"], estimator.predict_proba(canonical_csr(vectorizer.transform(test_docs)))[:, 1])
    import joblib
    joblib.dump({"vectorizer": vectorizer, "estimator": estimator, "method": method, "selection": choice}, output / "baseline.joblib")
    write_rows(output / "validation_predictions.jsonl", validation)
    write_rows(output / "test_predictions.jsonl", test)
    result = evaluate_predictions(validation, test)
    write_json(output / "metrics.json", result)
    write_json(output / "selection.json", {"trials": trials, "selected": choice, "test_used_for_selection": False})
    write_json(output / "split.json", split)
    write_json(output / "provenance.json", provenance(dataset_path) | {"synthetic": any(e.get("synthetic", False) for e in dataset.entries)})
    return result
