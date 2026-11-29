"""Relate held-out ranking errors to observable text differences."""

from collections import Counter
import json

import numpy as np
import pandas as pd

from .experiment import paired_bootstrap_interval
from .matching import terms
from .rjdb import ROOT, read_release


def main():
    source, _ = read_release()
    results = ROOT / "results"
    table = pd.read_csv(results / "rjdb_pair_predictions.csv")
    index = {row.identifier: row for row in source["test"]}
    retained = list(dict.fromkeys(table["triplet"]))
    cases = pd.read_csv(results / "rjdb_prediction_examples.csv")
    selected = []
    for case, frame in cases.groupby("case", sort=False):
        identifier = frame.iloc[0]["triplet"]
        row = index[identifier]
        keywords = set(terms(row.job))
        matched = set(terms(row.matched))
        unmatched = set(terms(row.unmatched))
        selected.append({
            "case": case,
            "triplet": identifier,
            "job_words": len(row.job.split()),
            "matched_words": len(row.matched.split()),
            "unmatched_words": len(row.unmatched.split()),
            "distinct_job_terms_shared_with_matched": len(keywords & matched),
            "distinct_job_terms_shared_with_unmatched": len(keywords & unmatched),
            "present_in_matched_only": len(keywords & (matched - unmatched)),
            "present_in_unmatched_only": len(keywords & (unmatched - matched)),
        })
    pd.DataFrame(selected).to_csv(results / "rjdb_error_examples.csv", index=False)
    lengths = Counter()
    differences = {}
    for identifier in retained:
        row = index[identifier]
        delta = len(row.matched.split()) - len(row.unmatched.split())
        differences[identifier] = delta
        lengths["matched_longer" if delta > 0 else "equal" if delta == 0 else "unmatched_longer"] += 1
    table["matched_minus_unmatched_words"] = table["triplet"].map(differences)

    def median_length_difference(frame, credit):
        values = frame.loc[frame["pair_credit"] == credit, "matched_minus_unmatched_words"]
        return float(values.median()) if len(values) else None

    by_method = {}
    for method, frame in table.groupby("method"):
        by_method[method] = {
            "matched_wins": int((frame["pair_credit"] == 1).sum()),
            "ties": int((frame["pair_credit"] == .5).sum()),
            "unmatched_wins": int((frame["pair_credit"] == 0).sum()),
            "median_word_difference_when_matched_wins": median_length_difference(frame, 1),
            "median_word_difference_when_unmatched_wins": median_length_difference(frame, 0),
        }
    manifest = pd.read_csv(results / "rjdb_split_manifest.csv").set_index("triplet")
    wide = table.pivot(index="triplet", columns="method", values="pair_credit")
    difference = (wide["Logistic regression"] - wide["Keyword"]).to_numpy()
    difference_ci = paired_bootstrap_interval(difference, manifest.loc[wide.index, "group"])
    summary = {
        "test_triplets": len(retained),
        "test_length_order": dict(lengths),
        "test_preference_if_always_choosing_the_longer_resume": float(np.mean(
            [1 if value > 0 else .5 if value == 0 else 0 for value in differences.values()]
        )),
        "logistic_minus_keyword_paired_preference": float(difference.mean()),
        "logistic_minus_keyword_95_percent_group_bootstrap_ci": difference_ci,
        "by_method": by_method,
    }
    (results / "rjdb_error_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")
    print("Saved held-out error analysis and synthetic-ID examples.")


if __name__ == "__main__":
    main()
