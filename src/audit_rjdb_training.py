"""Audit the publisher's separate 50,000-triplet training file if downloaded."""

import hashlib
import json

from .rjdb import FIELDS, RAW, ROOT, clean_text, read_release


def fingerprint(text):
    normalized = clean_text(text).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).digest()


def main():
    source, _ = read_release()
    known = {
        split: ({fingerprint(row.job) for row in rows},
                {fingerprint(text) for row in rows for text in row.texts[1:]})
        for split, rows in source.items()
    }
    path = RAW / "train.jsonl"
    digest = hashlib.sha256()
    hashes = [set(), set(), set()]
    missing = dict.fromkeys(FIELDS, 0)
    rows = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            rows += 1
            entry = json.loads(line)
            for i, key in enumerate(FIELDS):
                value = entry.get(key)
                if isinstance(value, str) and value.strip():
                    hashes[i].add(fingerprint(value))
                else:
                    missing[key] += 1
    resume_hashes = hashes[1] | hashes[2]
    summary = {
        "sha256": digest.hexdigest(),
        "bytes": path.stat().st_size,
        "triplets": rows,
        "unique_documents_by_field": dict(zip(FIELDS, map(len, hashes))),
        "missing_or_empty_fields": missing,
        "exact_text_overlap_with_github_releases": {
            split: {"job_texts": len(jobs & hashes[0]), "resume_texts": len(resumes & resume_hashes)}
            for split, (jobs, resumes) in known.items()
        },
        "used_in_experiment": False,
    }
    output = ROOT / "results/rjdb_upstream_training_audit.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {rows:,} triplets from the separate upstream training file.")


if __name__ == "__main__":
    main()
