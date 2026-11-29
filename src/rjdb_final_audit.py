"""Audit saved RJDB results and test résumé-length effects on the fixed split."""

from itertools import combinations
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .experiment import (
    BASELINE, calculate_metrics, pair_credit, paired_bootstrap_interval,
    save_json, score_three_methods, tune_threshold,
)
from .matching import ARTIFACT, METHODS, SemanticMatcher, fit_tfidf
from .rjdb import ROOT, build_partitions, paired_arrays, read_release


LENGTH = "Résumé length only"


def lengths(rows):
    return np.array([len(text.split()) for row in rows for text in row.texts[1:]])


def correlations(scores, words):
    paired_scores = scores.reshape(-1, 2)
    paired_words = words.reshape(-1, 2)
    return {
        "matched_score_vs_words": float(spearmanr(paired_scores[:, 0], paired_words[:, 0]).statistic),
        "unmatched_score_vs_words": float(spearmanr(paired_scores[:, 1], paired_words[:, 1]).statistic),
        "score_margin_vs_word_difference": float(
            spearmanr(np.diff(paired_scores, axis=1)[:, 0],
                      np.diff(paired_words, axis=1)[:, 0]).statistic
        ),
    }


def main():
    results = ROOT / "results"
    report = json.loads((results / "rjdb_evaluation.json").read_text(encoding="utf-8"))
    partitions, assignment, split_audit = build_partitions(read_release()[0])
    manifest = pd.read_csv(results / "rjdb_split_manifest.csv").set_index("triplet")
    assert assignment == {key: (row["split"], row["group"]) for key, row in manifest.iterrows()}
    for columns in ((0,), (1, 2), (0, 1, 2)):
        documents = [{row.texts[i].casefold() for row in rows for i in columns}
                     for rows in partitions.values()]
        assert all(not a & b for a, b in combinations(documents, 2))
    assert split_audit["conflicting_exact_pairs"] == 0

    artifacts = joblib.load(ARTIFACT)
    vectorizer = artifacts["vectorizer"]
    logistic = artifacts["logistic"]
    assert logistic.n_features_in_ == 3
    training_resumes, training_jobs, _ = paired_arrays(partitions["train"])
    refitted = fit_tfidf(training_resumes + training_jobs)
    assert refitted.vocabulary_ == vectorizer.vocabulary_
    np.testing.assert_array_equal(refitted.idf_, vectorizer.idf_)

    val_resumes, val_jobs, val_labels = paired_arrays(partitions["validation"])
    val, _ = score_three_methods(vectorizer, SemanticMatcher(), val_resumes, val_jobs)
    val_logistic = logistic.predict_proba(val)[:, 1]
    thresholds = {}
    for method, scores in zip(METHODS, (*val.T, val_logistic)):
        cutoff = tune_threshold(val_labels, scores)
        stored = report["metrics"][method]["validation_threshold"]
        np.testing.assert_allclose(cutoff, stored, rtol=0, atol=2e-6)
        thresholds[method] = cutoff

    test = partitions["test"]
    test_ids = [row.identifier for row in test]
    groups = [assignment[key][1] for key in test_ids]
    _, _, test_labels = paired_arrays(test)
    table = pd.read_csv(results / "rjdb_pair_predictions.csv")
    reconstructed = {}
    for method in (*METHODS, BASELINE):
        part = table.loc[table["method"] == method].set_index("triplet").loc[test_ids]
        scores = part[["matched_score", "unmatched_score"]].to_numpy().ravel()
        stored = report["metrics"][method]
        # Scores in the CSV are rounded to nine decimal places.
        cutoff = round(stored["validation_threshold"], 9)
        actual = calculate_metrics(test_labels, scores, cutoff, groups)
        for key in ("accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc",
                    "pair_preference", "ndcg_at_2"):
            np.testing.assert_allclose(actual[key], stored[key], rtol=0, atol=2e-6)
        assert actual["confusion_matrix"] == stored["confusion_matrix"]
        reconstructed[method] = scores

    length_cutoff = tune_threshold(val_labels, lengths(partitions["validation"]))
    start = perf_counter()
    test_words = lengths(test)
    length_runtime = perf_counter() - start
    length_metrics = calculate_metrics(test_labels, test_words, length_cutoff, groups)
    length_metrics.update(validation_threshold=length_cutoff, test_score_seconds=length_runtime)
    predicted = reconstructed[METHODS[3]]
    diagnostic = pd.DataFrame({
        "matched_minus_weaker_words": test_words[::2] - test_words[1::2],
        "Logistic regression": pair_credit(predicted)[0],
        LENGTH: pair_credit(test_words)[0],
    })
    delta = diagnostic["matched_minus_weaker_words"]
    strata = {"Matched shorter": delta < 0, "Equal length": delta == 0, "Matched longer": delta > 0}
    output = []
    for label, mask in strata.items():
        part = diagnostic.loc[mask]
        output.append({"length_stratum": label, "triplets": len(part),
                       "logistic_paired_preference": part["Logistic regression"].mean(),
                       "length_only_paired_preference": part[LENGTH].mean()})
    pd.DataFrame(output).to_csv(results / "rjdb_length_strata.csv", index=False, float_format="%.9f")

    difference = (diagnostic["Logistic regression"] - diagnostic[LENGTH]).to_numpy()
    payload = {
        "validated_methods": list(METHODS),
        "recomputed_validation_thresholds": thresholds,
        "random_fixed_threshold": 0.5,
        "exact_document_overlap_across_partitions": 0,
        "shared_duplicate_group_membership_across_partitions": 0,
        "target_construction": "Released matched/unmatched role produces y only. Models consume cleaned texts.",
        "logistic_features": list(METHODS[:3]),
        "length_baseline_feature": "Whitespace-delimited résumé token count after identical text cleaning",
        "length_baseline": length_metrics,
        "score_length_spearman": correlations(predicted, test_words),
        "logistic_minus_length_pair_preference": float(difference.mean()),
        "logistic_minus_length_pair_preference_95_percent_ci": paired_bootstrap_interval(difference, groups),
    }
    save_json(results / "rjdb_final_audit.json", payload)
    comparison = {**report["metrics"], LENGTH: length_metrics}
    pd.DataFrame.from_dict(comparison, orient="index").rename_axis("method").drop(
        columns="confusion_matrix").to_csv(results / "rjdb_final_comparison.csv", float_format="%.9f")
    print("Replayed validation thresholds and checked every held-out confusion matrix.")
    print(json.dumps(payload, indent=2))
    print(pd.DataFrame(output).to_string(index=False))


if __name__ == "__main__":
    main()
