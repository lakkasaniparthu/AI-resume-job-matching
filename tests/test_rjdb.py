import unittest

import numpy as np

from src.experiment import calculate_metrics, pair_credit, tune_threshold
from src.matching import METHODS, fit_tfidf, rank_jobs, terms, text_chunks
from src.rjdb import Triplet, build_partitions, clean_text, paired_arrays, read_release


class DatasetTests(unittest.TestCase):
    def test_release_has_expected_public_rows(self):
        rows, metadata = read_release()
        self.assertEqual([len(rows["dev"]), len(rows["test"])], [2454, 1000])
        self.assertEqual(metadata["test"]["excluded_missing_rows"], 0)
        resumes, jobs, labels = paired_arrays(rows["test"][:2])
        self.assertEqual(labels.tolist(), [1, 0, 1, 0])
        self.assertEqual(jobs[0], jobs[1])
        self.assertNotEqual(resumes[0], resumes[1])

    def test_test_duplicate_groups_are_excluded_from_development(self):
        def row(split, n, swap=None):
            p = swap or n
            return Triplet(f"{split}:{n}", f"job area {p}", f"matched candidate {p}",
                           f"weaker candidate {p}")

        held_out = row("test", 100)
        development = [row("dev", i) for i in range(20)] + [row("dev", 101, swap=100)]
        partitions, membership, audit = build_partitions({"dev": development, "test": [held_out]})
        self.assertEqual(audit["exact_duplicate_triplets_excluded"], 1)
        self.assertEqual(partitions["test"], [held_out])
        self.assertNotIn("dev:101", membership)
        self.assertTrue(partitions["train"] and partitions["validation"])

    def test_near_duplicate_group_respects_test_boundary(self):
        shared = " ".join(f"token{n}" for n in range(40))
        test = Triplet("test:00", "Distinct test job", shared + " alpha", "Different candidate")
        development = [Triplet(f"dev:{i}", f"job {i}", f"strong {i}", f"weak {i}")
                       for i in range(20)]
        development.append(Triplet("dev:20", "Other job", shared + " beta", "Another candidate"))
        _, membership, audit = build_partitions({"dev": development, "test": [test]})
        self.assertEqual(audit["dev_triplets_removed_for_test_group_overlap"], 1)
        self.assertNotIn("dev:20", membership)


class MatchingTests(unittest.TestCase):
    def test_terms_and_cleanup(self):
        self.assertEqual(clean_text("  Python\n developer me@example.com  "), "Python developer")
        self.assertIn("c++", terms("C++ C# .NET SQL"))
        self.assertIn("c#", terms("C++ C# .NET SQL"))
        self.assertIn(".net", terms("C++ C# .NET SQL"))

    def test_lexical_rankers(self):
        jobs = ["Python and SQL pipelines", "gardening and botanical surveys"]
        vectorizer = fit_tfidf(["Python SQL code", *jobs])
        for method in METHODS[:2]:
            scores = rank_jobs("Python SQL", jobs, method, vectorizer)
            self.assertGreater(scores[0], scores[1])
        with self.assertRaises(ValueError):
            rank_jobs(" ", jobs, METHODS[0])
        with self.assertRaises(ValueError):
            rank_jobs("Python", [], METHODS[0])

    def test_overlapping_chunks_cover_end_of_document(self):
        class Tokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": text.split()}

            def decode(self, ids, **kwargs):
                return " ".join(ids)

        chunks = text_chunks(Tokenizer(), "a b c d e f g h i", 4, 1)
        self.assertEqual(chunks, ["a b c d", "d e f g", "g h i"])

    def test_pair_credit_and_perfect_metrics(self):
        credit, ties = pair_credit([.9, .1, .2, .2, .2, .9])
        np.testing.assert_array_equal(credit, [1, .5, 0])
        np.testing.assert_array_equal(ties, [False, True, False])
        labels, scores = np.array([1, 0, 1, 0]), np.array([.8, .1, .7, .2])
        cutoff = tune_threshold(labels, scores)
        report = calculate_metrics(labels, scores, cutoff, ["x", "y"])
        self.assertEqual(report["macro_f1"], 1.0)
        self.assertEqual(report["ndcg_at_2"], 1.0)
        self.assertEqual(report["confusion_matrix"], [[2, 0], [0, 2]])


if __name__ == "__main__":
    unittest.main()
