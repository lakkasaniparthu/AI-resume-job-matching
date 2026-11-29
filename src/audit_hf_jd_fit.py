"""Measure leakage and split feasibility on the published Hugging Face CSVs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations, pairwise
import json
from pathlib import Path
import random
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction import DictVectorizer


LABELS = ("No Fit", "Potential Fit", "Good Fit")
FIELDS = ("resume_text", "job_description_text", "label")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_pairs(path):
    rows = []
    missing = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if set(reader.fieldnames or ()) != set(FIELDS):
            raise ValueError(f"Unexpected CSV fields in {path.name}: {reader.fieldnames}")
        for row in reader:
            resume, job = (normalize(row[field] or "") for field in FIELDS[:2])
            label = (row["label"] or "").strip()
            if not resume or not job or not label:
                missing += 1
                continue
            if label not in LABELS:
                raise ValueError(f"Unexpected label: {label!r}")
            rows.append((resume, job, label))
    return rows, missing


class Groups:
    """Group documents joined by chains of exact or near-duplicate texts."""

    def __init__(self, size):
        self.parents = list(range(size))

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, first, second):
        self.parents[self.root(second)] = self.root(first)


def shingle_features(text):
    words = re.findall(r"\w+|[+#]+", text)
    return {" ".join(ngram): 1 for ngram in zip(words, words[1:], words[2:])}


def cluster(texts, threshold):
    ordered = sorted(texts)
    counts = DictVectorizer(dtype=np.int32).fit_transform(map(shingle_features, ordered))
    sizes = counts.getnnz(axis=1)
    groups = Groups(len(ordered))
    near_pairs = []
    for start in range(0, len(ordered), 64):
        intersections = (counts[start:start + 64] @ counts.T).tocoo()
        for offset, right, overlap in zip(intersections.row, intersections.col, intersections.data):
            left = start + offset
            if left < right and overlap / (sizes[left] + sizes[right] - overlap) >= threshold:
                groups.join(left, right)
                near_pairs.append((ordered[left], ordered[right]))
    return {text: groups.root(i) for i, text in enumerate(ordered)}, near_pairs


def summarize(rows):
    by_resume = defaultdict(list)
    for resume, _, label in rows:
        by_resume[resume].append(label)
    three_or_more = [labels for labels in by_resume.values() if len(labels) >= 3]
    return {
        "rows": len(rows),
        "labels": {label: sum(labels.count(label) for labels in by_resume.values()) for label in LABELS},
        "unique_resumes": len(by_resume),
        "unique_jobs": len({row[1] for row in rows}),
        "rankable_resumes_min_3_jobs_and_2_grades": sum(
            len(set(labels)) >= 2 and any(label != LABELS[0] for label in labels)
            for labels in three_or_more
        ),
        "rankable_resumes_min_3_jobs_with_good_and_no_fit": sum(
            LABELS[0] in labels and LABELS[2] in labels for labels in three_or_more
        ),
    }


def split_assignment(mapping, generator):
    identifiers = sorted(set(mapping.values()))
    generator.shuffle(identifiers)
    boundary = int(len(identifiers) * 0.60)
    second_boundary = int(len(identifiers) * 0.80)
    return {key: ("train" if i < boundary else "validation" if i < second_boundary else "test")
            for i, key in enumerate(identifiers)}


def split_feasibility(rows, resume_groups, job_groups, seed):
    generator = random.Random(seed)
    resume_split = split_assignment(resume_groups, generator)
    job_split = split_assignment(job_groups, generator)
    partitions = {name: [] for name in ("train", "validation", "test")}
    for resume, job, label in rows:
        split = resume_split[resume_groups[resume]]
        if split == job_split[job_groups[job]]:
            partitions[split].append((resume, job, label))
    for column, mapping in ((0, resume_groups), (1, job_groups)):
        retained_groups = [
            {mapping[row[column]] for row in partition} for partition in partitions.values()
        ]
        if any(first & second for first, second in combinations(retained_groups, 2)):
            raise ValueError("A document group appears in multiple retained partitions.")
    return {
        "seed": seed,
        "requested_group_fractions": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "discarded_cross_partition_rows": len(rows) - sum(map(len, partitions.values())),
        "retained": {name: summarize(pairs) for name, pairs in partitions.items()},
    }


def overlap(original, left, group_mapping, near_pairs):
    a, b = ({row[left] for row in rows} for rows in original)
    cross_similar = sum((x in a and y in b) or (y in a and x in b) for x, y in near_pairs)
    train_groups, test_groups = ({group_mapping[text] for text in texts} for texts in (a, b))
    overlap_groups = train_groups & test_groups
    return {
        "exact_normalized_overlap": len(a & b),
        "near_duplicate_text_pairs_total": len(near_pairs),
        "near_duplicate_pairs_cross_official_split": cross_similar,
        "groups_total": len(set(group_mapping.values())),
        "groups_cross_official_split": len(overlap_groups),
        "official_test_texts_in_shared_groups": sum(group_mapping[text] in overlap_groups for text in b),
        "max_texts_in_a_group": max(Counter(group_mapping.values()).values()),
    }


def audit(directory, seed, threshold):
    files = [directory / name for name in ("train.csv", "test.csv")]
    original, missing = zip(*(read_pairs(path) for path in files))
    pair_labels = defaultdict(set)
    for pairs in original:
        for resume, job, label in pairs:
            pair_labels[(resume, job)].add(label)
    clean = [(resume, job, next(iter(labels))) for (resume, job), labels in pair_labels.items()
             if len(labels) == 1]
    resume_groups, resume_near = cluster({r for r, _ in pair_labels}, threshold)
    job_groups, job_near = cluster({j for _, j in pair_labels}, threshold)
    by_job = defaultdict(Counter)
    for resume, job, label in clean:
        by_job[job][label] += 1
    return {
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "normalization": "NFKC, casefold, collapse whitespace",
        "near_duplicate_word_trigram_jaccard_threshold": threshold,
        "official": {
            path.stem: {
                "missing_rows": blanks,
                "label_transitions_in_source_order": sum(
                    first[2] != second[2] for first, second in pairwise(pairs)
                ),
                **summarize(pairs),
            }
            for path, pairs, blanks in zip(files, original, missing)
        },
        "combined_after_deduplication": summarize(clean),
        "exact_labelled_duplicate_rows": sum(map(len, original)) - sum(map(len, pair_labels.values())),
        "conflicting_exact_pairs_excluded": sum(len(labels) > 1 for labels in pair_labels.values()),
        "exact_pairs_seen_in_both_splits": len({row[:2] for row in original[0]}
                                             & {row[:2] for row in original[1]}),
        "resume_overlap": overlap(original, 0, resume_groups, resume_near),
        "job_overlap": overlap(original, 1, job_groups, job_near),
        "most_common_per_job_label_counts_no_potential_good": dict(Counter(
            "|".join(str(counts[label]) for label in LABELS) for counts in by_job.values()
        ).most_common(10)),
        "split_feasibility": split_feasibility(clean, resume_groups, job_groups, seed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("work/hf-jd-fit-audit"))
    parser.add_argument("--output", type=Path, default=Path("results/hf_jd_fit_audit.json"))
    parser.add_argument("--seed", type=int, default=746)
    parser.add_argument("--near-threshold", type=float, default=0.85)
    options = parser.parse_args()
    summary = audit(options.directory, options.seed, options.near_threshold)
    options.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {options.output}")


if __name__ == "__main__":
    main()
