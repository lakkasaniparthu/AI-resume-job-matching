"""Read the pinned RJDB release and build leakage-aware partitions."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupShuffleSplit

from .audit_hf_jd_fit import Groups


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/rjdb"
REVISION = "5a8e7069f7dfc1f26ded969340ab4a1648fb0c7f"
CHECKSUMS = {
    "dev.jsonl": "5fa1b661f843b7774ee531d1f740273608b17506e22e640fc18bb595f54ad902",
    "test.jsonl": "82a1ca9db0785aff0aaa6990765ba95f83ca43ff91d03c04c97026f28ac0e016",
}
FIELDS = ("Job-Description", "Resume-matched", "Resume-unmatched")
SEED = 746
DUPLICATE_THRESHOLD = 0.8
EMAILS = re.compile(r"\b[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}\b")
LINKS = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_NUMBERS = re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\w)")


@dataclass(frozen=True)
class Triplet:
    identifier: str
    job: str
    matched: str
    unmatched: str

    @property
    def texts(self):
        return self.job, self.matched, self.unmatched


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = LINKS.sub(" ", EMAILS.sub(" ", text))
    return " ".join(PHONE_NUMBERS.sub(" ", text).split())


def read_release(directory=RAW):
    """Verify upstream bytes before deriving any modeling text."""
    rows = {}
    metadata = {}
    for filename, digest in CHECKSUMS.items():
        path = directory / filename
        try:
            source = path.read_bytes()
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Run python -m src.download_rjdb first. Missing {path}") from error
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"{path.name} differs from the pinned RJDB revision.")
        split = path.stem
        rows[split] = []
        missing = Counter({field: 0 for field in FIELDS})
        bad_rows = 0
        for number, line in enumerate(source.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            entry = json.loads(line)
            texts = tuple(clean_text(entry[field]) if isinstance(entry.get(field), str) else ""
                          for field in FIELDS)
            for field, text in zip(FIELDS, texts):
                missing[field] += not text
            if not all(texts):
                bad_rows += 1
                continue
            rows[split].append(Triplet(f"{split}:{number:04d}", *texts))
        metadata[split] = {
            "file_sha256": digest,
            "rows": len(rows[split]) + bad_rows,
            "missing_or_empty_fields": dict(missing),
            "excluded_missing_rows": bad_rows,
            "unique_jobs": len({row.job.casefold() for row in rows[split]}),
            "unique_matched_resumes": len({row.matched.casefold() for row in rows[split]}),
            "unique_unmatched_resumes": len({row.unmatched.casefold() for row in rows[split]}),
            "unique_resumes_either_role": len({text.casefold() for row in rows[split]
                                               for text in row.texts[1:]}),
        }
    return rows, metadata


def shingles(text):
    words = re.findall(r"\w+|[+#]+", text)
    return {" ".join(words[start:start + 5]): 1 for start in range(len(words) - 4)}


def group_texts(documents, groups, threshold):
    """Join triplets sharing exact documents or high five-token shingle Jaccard."""
    owners = defaultdict(list)
    for index, text in documents:
        owners[text.casefold()].append(index)
    for indices in owners.values():
        for index in indices[1:]:
            groups.join(indices[0], index)

    unique = list(owners)
    features = DictVectorizer(dtype=np.int32, sort=False).fit_transform(map(shingles, unique))
    sizes = features.getnnz(axis=1)
    connected = 0
    for start in range(0, len(unique), 48):
        similarity = (features[start:start + 48] @ features.T).tocoo()
        left = start + similarity.row
        right = similarity.col
        unions = sizes[left] + sizes[right] - similarity.data
        qualifies = (left < right) & (similarity.data >= threshold * unions)
        for a, b in zip(left[qualifies], right[qualifies]):
            groups.join(owners[unique[a]][0], owners[unique[b]][0])
            connected += 1
    return {
        "exact_repeated_documents": sum(len(ids) - 1 for ids in owners.values()),
        "near_duplicate_text_pairs": connected,
    }


def build_partitions(source_rows, seed=SEED, threshold=DUPLICATE_THRESHOLD):
    # Test wins exact repeats across the two supplied source files.
    seen_triplets = set()
    inconsistent = 0
    duplicates = 0
    rows = []
    for row in source_rows["test"] + source_rows["dev"]:
        job, matched, unmatched = (text.casefold() for text in row.texts)
        if matched == unmatched:
            inconsistent += 1
        elif (job, matched, unmatched) in seen_triplets:
            duplicates += 1
        else:
            seen_triplets.add((job, matched, unmatched))
            rows.append(row)

    # Drop entire triplets if a shared exact job–résumé pair has opposing labels.
    positive = {(row.job.casefold(), row.matched.casefold()) for row in rows}
    negative = {(row.job.casefold(), row.unmatched.casefold()) for row in rows}
    conflicts = positive & negative
    retained = [row for row in rows if all((row.job.casefold(), text.casefold()) not in conflicts
                                           for text in row.texts[1:])]
    conflict_rows = len(rows) - len(retained)
    rows = retained

    groups = Groups(len(rows))
    jobs = group_texts(((i, row.job) for i, row in enumerate(rows)), groups, threshold)
    resumes = group_texts(((i, text) for i, row in enumerate(rows) for text in row.texts[1:]),
                         groups, threshold)
    group_ids = [groups.root(i) for i in range(len(rows))]
    test = [i for i, row in enumerate(rows) if row.identifier.startswith("test:")]
    test_groups = {group_ids[i] for i in test}
    provisional_dev = [i for i, row in enumerate(rows) if row.identifier.startswith("dev:")]
    development = [i for i in provisional_dev if group_ids[i] not in test_groups]
    # GroupShuffleSplit sorts group IDs. No generation-only field or class order is a feature.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_offset, validation_offset = next(splitter.split(development,
                                                          groups=[group_ids[i] for i in development]))
    indices = {"train": [development[i] for i in train_offset],
               "validation": [development[i] for i in validation_offset], "test": test}
    assignment = {}
    partitions = {}
    for split, members in indices.items():
        partitions[split] = [rows[i] for i in members]
        for i in members:
            assignment[rows[i].identifier] = (split, f"g{group_ids[i]:04d}")
    split_groups = [{group_ids[i] for i in members} for members in indices.values()]
    if len(set.union(*split_groups)) != sum(map(len, split_groups)):
        raise ValueError("Duplicate component spans the experimental partitions.")
    audit = {
        "seed": seed,
        "five_token_shingle_jaccard_threshold": threshold,
        "exact_duplicate_triplets_excluded": duplicates,
        "identical_matched_unmatched_excluded": inconsistent,
        "conflicting_exact_pairs": len(conflicts),
        "conflicting_triplets_excluded": conflict_rows,
        "dev_triplets_removed_for_test_group_overlap": len(provisional_dev) - len(development),
        "job_text_groups_audit": jobs,
        "resume_text_groups_audit": resumes,
        "partitions": {name: {"triplets": len(members), "positive_pairs": len(members),
                               "negative_pairs": len(members),
                               "groups": len({group_ids[i] for i in members})}
                       for name, members in indices.items()},
    }
    return partitions, assignment, audit


def paired_arrays(triplets):
    """Positions are interleaved. A positive and a negative share each job."""
    jobs = [row.job for row in triplets for _ in range(2)]
    resumes = [text for row in triplets for text in (row.matched, row.unmatched)]
    labels = np.tile([1, 0], len(triplets))
    return resumes, jobs, labels
