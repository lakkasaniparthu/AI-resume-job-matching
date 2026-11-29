"""Run the fixed RJDB experiment. Commit only aggregate and ID-only outputs."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)

from .matching import (
    ARTIFACT, BATCH_SIZE, CHUNK_TOKENS, CPU_THREADS, METHODS, MODEL_ID, MODEL_REVISION,
    TOKEN_OVERLAP, SemanticMatcher, fit_logistic, fit_tfidf, keyword_scores, tfidf_scores,
)
from .rjdb import ROOT, REVISION, SEED, build_partitions, paired_arrays, read_release


RESULTS = ROOT / "results"
BASELINE = "Random"
BOOTSTRAPS = 2000
TIE_TOLERANCE = 1e-7
METRICS = ("accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc",
           "pair_preference", "ndcg_at_2")


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def tune_threshold(labels, scores):
    """Choose the score cutoff maximizing validation macro F1."""
    false_rate, true_rate, cutoffs = roc_curve(labels, scores, drop_intermediate=False)
    positives = np.sum(labels == 1)
    negatives = len(labels) - positives
    tp, fp = true_rate * positives, false_rate * negatives
    fn, tn = positives - tp, negatives - fp
    macro_scores = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    index = int(np.argmax(macro_scores))  # roc_curve lists the largest cutoffs first.
    cutoff = cutoffs[index]
    return float(cutoff if np.isfinite(cutoff) else np.nextafter(np.max(scores), np.inf))


def pair_credit(scores):
    margins = np.asarray(scores).reshape(-1, 2) @ np.array([1.0, -1.0])
    ties = np.abs(margins) <= TIE_TOLERANCE
    return np.where(ties, 0.5, (margins > 0).astype(float)), ties


def paired_bootstrap_interval(values, groups, seed=SEED):
    _, group_numbers = np.unique(groups, return_inverse=True)
    sizes = np.bincount(group_numbers)
    sums = np.bincount(group_numbers, weights=values)
    indices = np.random.default_rng(seed).integers(0, len(sizes), (BOOTSTRAPS, len(sizes)))
    bootstrap = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return np.quantile(bootstrap, [0.025, 0.975]).tolist()


def calculate_metrics(labels, scores, cutoff, groups):
    predicted = (scores >= cutoff).astype(int)
    credit, ties = pair_credit(scores)
    discount = 1 / np.log2(3)
    low, high = paired_bootstrap_interval(credit, groups)
    return {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "macro_f1": f1_score(labels, predicted, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(labels, scores),
        "pair_preference": float(credit.mean()),
        "ndcg_at_2": float((credit + (1 - credit) * discount).mean()),
        "pair_ci_low": low,
        "pair_ci_high": high,
        "pairs_tied": int(ties.sum()),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def timed(function, *args):
    start = perf_counter()
    value = function(*args)
    return value, perf_counter() - start


def score_three_methods(vectorizer, semantic, resumes, jobs):
    keyword, keyword_time = timed(keyword_scores, resumes, jobs)
    tfidf, tfidf_time = timed(tfidf_scores, vectorizer, resumes, jobs)
    embeddings, semantic_time = timed(semantic.scores, resumes, jobs, True)
    return np.column_stack([keyword, tfidf, embeddings]), (keyword_time, tfidf_time, semantic_time)


def main():
    RESULTS.mkdir(exist_ok=True)
    ARTIFACT.parent.mkdir(exist_ok=True)
    source, release_metadata = read_release()
    (partitions, assignments, audit), group_time = timed(build_partitions, source)
    save_json(RESULTS / "rjdb_dataset.json", {"revision": REVISION, "source_files": release_metadata,
                                             "split_audit": audit})
    pd.DataFrame(({"triplet": row, "split": split, "group": group}
                  for row, (split, group) in assignments.items())).to_csv(
        RESULTS / "rjdb_split_manifest.csv", index=False)
    print(f"Verified and grouped splits: {audit['partitions']}", flush=True)

    arrays = {name: paired_arrays(rows) for name, rows in partitions.items()}
    resumes, jobs, labels_train = arrays["train"]
    vectorizer, tfidf_fit_time = timed(fit_tfidf, resumes + jobs)
    semantic, semantic_load_time = timed(SemanticMatcher)
    matrices = {}
    times = {}
    rng = np.random.default_rng(SEED)
    for name, (resumes, jobs, _) in arrays.items():
        print(f"Scoring {name}: {len(resumes):,} labeled pairs", flush=True)
        matrices[name], times[name] = score_three_methods(vectorizer, semantic, resumes, jobs)
    logistic, logistic_fit_time = timed(fit_logistic, matrices["train"], labels_train)
    predictions = {}
    for name in ("validation", "test"):
        random_scores, baseline_time = timed(rng.random, len(matrices[name]))
        probability, logistic_time = timed(logistic.predict_proba, matrices[name])
        predictions[name] = np.column_stack([matrices[name], probability[:, 1], random_scores])
        if name == "test":
            test_runtime = dict(zip(METHODS[:3], times[name]))
            test_runtime[METHODS[3]] = sum(times[name]) + logistic_time
            test_runtime[BASELINE] = baseline_time
    _, _, validation_labels = arrays["validation"]
    _, _, test_labels = arrays["test"]
    test_rows = partitions["test"]
    test_groups = [assignments[row.identifier][1] for row in test_rows]
    all_metrics = {}
    details = []
    for column, method in enumerate((*METHODS, BASELINE)):
        threshold = 0.5 if method == BASELINE else tune_threshold(validation_labels,
                                                                  predictions["validation"][:, column])
        scores = predictions["test"][:, column]
        summary = calculate_metrics(test_labels, scores, threshold, test_groups)
        summary.update(validation_threshold=threshold, test_score_seconds=test_runtime[method])
        all_metrics[method] = summary
        credits, ties = pair_credit(scores)
        for row, (positive, negative), credit, tie in zip(test_rows, scores.reshape(-1, 2), credits, ties):
            details.append({
                "triplet": row.identifier, "method": method,
                "matched_score": float(positive), "unmatched_score": float(negative),
                "margin": float(positive - negative), "pair_credit": float(credit), "tied": bool(tie),
            })
    details = pd.DataFrame(details)
    details.to_csv(RESULTS / "rjdb_pair_predictions.csv", index=False, float_format="%.9f")
    table = pd.DataFrame.from_dict(all_metrics, orient="index").drop(columns="confusion_matrix")
    table.rename_axis("method").to_csv(RESULTS / "rjdb_model_comparison.csv", float_format="%.9f")

    # Use a synthetic-ID-only table for reproducible examples without copying source text.
    piv = details.pivot(index="triplet", columns="method", values="pair_credit")
    keyword_wins = piv.index[(piv["Keyword"] == 1) & (piv["Sentence-BERT"] == 0)]
    semantic_wins = piv.index[(piv["Sentence-BERT"] == 1) & (piv["Keyword"] == 0)]
    both_wrong = piv.index[(piv["Keyword"] == 0) & (piv["Sentence-BERT"] == 0)]
    both_right = piv.index[(piv["Keyword"] == 1) & (piv["Sentence-BERT"] == 1)]
    cases = [("Keyword correct, semantic incorrect", keyword_wins),
             ("Semantic correct, keyword incorrect", semantic_wins),
             ("Both incorrect", both_wrong), ("Both correct", both_right)]
    examples = [details[details["triplet"] == identifiers[0]].assign(case=label)
                for label, identifiers in cases if len(identifiers)]
    if examples:
        pd.concat(examples).to_csv(RESULTS / "rjdb_prediction_examples.csv", index=False,
                                   float_format="%.9f")

    all_documents = [doc for row in test_rows for doc in row.texts]
    chunks = semantic.chunk_counts(all_documents)
    config = {
        "source_revision": REVISION, "seed": SEED, "bootstrap_draws": BOOTSTRAPS,
        "semantic_model": MODEL_ID, "semantic_revision": MODEL_REVISION,
        "configured_chunk_tokens": CHUNK_TOKENS, "active_chunk_tokens": semantic.window,
        "overlap_tokens": TOKEN_OVERLAP, "batch_size": BATCH_SIZE, "cpu_threads": CPU_THREADS,
        "test_documents_requiring_multiple_chunks": sum(count > 1 for count in chunks),
        "maximum_test_document_chunks": max(chunks),
        "test_pair_counts": {"pairs": len(test_labels), "triplets": len(test_rows)},
        "tuning_objective": "validation macro F1, prefer the largest threshold on a tie",
        "paired_tie_tolerance": TIE_TOLERANCE,
        "test_scoring_seconds_exclude_model_loading_and_fitting": True,
        "prep_seconds": {"split_grouping": group_time, "tfidf_fit": tfidf_fit_time,
                         "semantic_model_load": semantic_load_time, "logistic_fit": logistic_fit_time},
        "error_case_counts": {label: len(identifiers) for label, identifiers in cases},
        "metrics": all_metrics,
    }
    save_json(RESULTS / "rjdb_evaluation.json", config)
    temporary = ARTIFACT.with_suffix(".part")
    joblib.dump({"vectorizer": vectorizer, "logistic": logistic, "source_revision": REVISION},
                temporary)
    temporary.replace(ARTIFACT)
    print(table[[*METRICS, "test_score_seconds"]].round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
