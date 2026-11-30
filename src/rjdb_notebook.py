"""Build and execute the end-to-end RJDB notebook."""
import asyncio
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import AsyncKernelManager
from nbclient import NotebookClient

from .rjdb import ROOT


def build_notebook():
    cells = []

    def section(title, explanation, source=None):
        cells.append(nbformat.v4.new_markdown_cell(f"## {title}\n\n{explanation.strip()}"))
        if source:
            cells.append(nbformat.v4.new_code_cell(source.strip()))

    cells.append(nbformat.v4.new_markdown_cell("# CS 746 / PDS — AI Résumé–Job Matching System"))

    section("1. Project introduction and objectives", """
Can NLP and machine learning improve résumé–job matching on the Resume–Job Description Benchmark (RJDB)?
We compare keyword overlap, TF-IDF, Sentence-BERT, and logistic regression against random ranking and résumé length.
We measure binary classification and the ability to prefer the published match within a triplet.
Run the cells in order to rebuild the analysis in memory. The saved results are used later as a reproducibility check.
""")

    section("2. Imports and environment", """
Use the project's Python environment with CPU PyTorch. The seed, model settings, and dataset revision come from the shared source modules.
Run `python -m src.download_rjdb` from the repository root before executing the notebook. The first semantic run downloads the pinned encoder.
""", """
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.metrics import ConfusionMatrixDisplay

root = Path.cwd()
if not (root / "src").is_dir():
    root = root.parent
assert (root / "src" / "experiment.py").is_file(), "Open the notebook from the project."
sys.path.insert(0, str(root))

from src.rjdb import FIELDS, RAW, REVISION, SEED, build_partitions, clean_text, paired_arrays, read_release
from src.matching import (
    BATCH_SIZE, CHUNK_TOKENS, CPU_THREADS, METHODS, MODEL_ID, MODEL_REVISION, TOKEN_OVERLAP,
    SemanticMatcher, fit_logistic, fit_tfidf, keyword_scores, rank_jobs, terms, tfidf_scores,
)
from src.experiment import (
    BASELINE, BOOTSTRAPS, METRICS, TIE_TOLERANCE, calculate_metrics, pair_credit,
    paired_bootstrap_interval, timed, tune_threshold,
)
from src.rjdb_figures import ROLES, SKILLS, describe
from src.rjdb_final_audit import LENGTH, correlations, lengths
import matplotlib.pyplot as plt

def show(figure):
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(figure)
    display(Image(data=buffer.getvalue()))

results = root / "results"
print(f"Python {sys.version.split()[0]} | seed {SEED} | encoder device: CPU")
""")

    section("3. Load the actual dataset", """
The loader checks each upstream file's SHA-256 before parsing. It keeps the source files intact and returns cleaned, complete triplets
alongside counts for the original release.
""", """
source, release_metadata = read_release()
print("Pinned revision:", REVISION)
display(pd.Series({name: len(rows) for name, rows in source.items()}, name="Complete triplets"))
""")

    section("4. Dataset overview and safe sample records", """
Each RJDB row has a job description, a generated matching résumé, and an edited weaker résumé.
These roles supply labels 1 and 0. The samples display row IDs, document lengths, and terms from a fixed skills list.
Résumé and job text stays local.
""", """
display(pd.DataFrame({
    "Field": FIELDS,
    "Meaning": ["Job description", "Generated match (label 1)", "Edited weaker résumé (label 0)"],
    "Type": ["Text"] * 3,
}))
overview = pd.DataFrame.from_dict(release_metadata, orient="index")
display(overview[["rows", "unique_jobs", "unique_matched_resumes",
                  "unique_unmatched_resumes", "unique_resumes_either_role"]])
samples = []
for row in source["dev"][:3]:
    for role, document in zip(ROLES, row.texts):
        word_set = set(terms(document))
        skills = ", ".join(skill for skill in SKILLS if skill in word_set)
        samples.append((row.identifier, role, len(document.split()), skills))
display(pd.DataFrame(samples, columns=["Triplet", "Role", "Words", "Selected skills"]))
""")

    section("5. Missing values and duplicates", """
Missing or blank required fields exclude a triplet. The duplicate audit checks exact repeats, conflicting labels, and highly similar
job or résumé text. Near duplicates are connected using five-token shingles at the configured Jaccard threshold.
""", """
missing = pd.DataFrame({name: info["missing_or_empty_fields"] for name, info in release_metadata.items()}).T
missing["excluded_triplets"] = overview["excluded_missing_rows"]
display(missing)
partitions, assignments, split_audit = build_partitions(source)
display(pd.Series({key: value for key, value in split_audit.items() if key.endswith("excluded")
                   or key in ("conflicting_exact_pairs", "dev_triplets_removed_for_test_group_overlap")},
                  name="Count"))
display(pd.DataFrame({
    "Jobs": split_audit["job_text_groups_audit"],
    "Résumés": split_audit["resume_text_groups_audit"],
}))
""")

    section("6. Exploratory data analysis", """
Compare document lengths and common terms by role. The skill counts use a fixed list. The length comparison motivates a later shortcut check.
These summaries describe the release and do not fit any model.
""", """
eda, document_lengths, skill_counts = describe(source)
display(pd.DataFrame.from_dict(eda["text_length_whitespace_tokens"], orient="index").round(1))
display(pd.DataFrame({role: list(eda["top_content_words"][role])[:6] for role in ROLES}))
skills = pd.DataFrame(skill_counts)
top_skills = skills.sum(axis=1).nlargest(8).index
figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
bins = np.histogram_bin_edges(np.concatenate(document_lengths), bins=30)
for role, values in zip(ROLES, document_lengths):
    axes[0].hist(values, bins=bins, histtype="step", label=role)
axes[0].set(title="Document lengths", xlabel="Words", ylabel="Documents")
axes[0].legend(fontsize=8)
skills.loc[top_skills].iloc[::-1].plot.barh(ax=axes[1], title="Selected skills")
axes[1].set_xlabel("Documents mentioning skill")
axes[1].legend(fontsize=8)
show(figure)
""")

    section("7. Text preprocessing", """
The loader uses `clean_text` to normalize Unicode, remove email addresses, URLs and common phone formats, and collapse spaces.
The lexical models use `terms` to drop English stop words while retaining technical tokens such as C++, C#, and .NET.
This before-and-after example is fictional.
""", """
example = "  Ｐｙｔｈｏｎ and C++/C# with .NET.\\nContact: demo@example.com or https://example.com  "
cleaned = clean_text(example)
print("Before:", repr(example))
print("After: ", cleaned)
print("Lexical terms:", terms(cleaned))
""")

    section("8. Train, validation, and test partitions", """
Duplicate components stay together. The official test stays held out, and the remaining development groups use a seeded 80/20 split.
Validation chooses cutoffs. Train fits TF-IDF and logistic regression.
""", """
display(pd.DataFrame.from_dict(split_audit["partitions"], orient="index"))
manifest = pd.DataFrame([(key, split, group) for key, (split, group) in assignments.items()],
                        columns=["triplet", "split", "group"]).sort_values("triplet").reset_index(drop=True)
assert manifest.groupby("group")["split"].nunique().max() == 1
assert all(row.identifier.startswith("test:") for row in partitions["test"])
pairs = {name: paired_arrays(rows) for name, rows in partitions.items()}
train_resumes, train_jobs, train_labels = pairs["train"]
_, _, validation_labels = pairs["validation"]
_, _, test_labels = pairs["test"]
test_groups = [assignments[row.identifier][1] for row in partitions["test"]]
""")

    section("9. Keyword matching", """
Keyword matching divides the number of shared distinct content terms by the number present in either document (Jaccard similarity).
It has no fitted parameters.
""", """
keyword = {name: timed(keyword_scores, resumes, jobs) for name, (resumes, jobs, _) in pairs.items()}
display(pd.DataFrame({"Release label": test_labels[:6], "Keyword": keyword["test"][0][:6]}).round(4))
""")

    section("10. TF-IDF and cosine similarity", """
The vectorizer learns term weights from training text. It uses one- and two-token features. Scores are dot products between
L2-normalized sparse vectors, which give cosine similarity.
""", """
vectorizer, _ = timed(fit_tfidf, train_resumes + train_jobs)
tfidf = {name: timed(tfidf_scores, vectorizer, resumes, jobs) for name, (resumes, jobs, _) in pairs.items()}
print("Training vocabulary:", len(vectorizer.vocabulary_))
print("Nonzero TF-IDF entries for the first training résumé:", vectorizer.transform(train_resumes[:1]).nnz)
display(pd.Series(tfidf["test"][0][:6], name="TF-IDF test scores").round(4))
""")

    section("11. Sentence-BERT and cosine similarity", """
The frozen MiniLM encoder embeds text chunks on CPU. The matcher averages a document's chunk vectors, normalizes the result,
and computes cosine similarity. Scoring all three partitions takes several minutes.
""", """
semantic = SemanticMatcher()
print(f"{MODEL_ID} @ {MODEL_REVISION}")
print(f"Window: {semantic.window}/{CHUNK_TOKENS} tokens | overlap: {TOKEN_OVERLAP} | "
      f"batch size: {BATCH_SIZE} | CPU threads: {CPU_THREADS}")
semantic_scores = {name: timed(semantic.scores, resumes, jobs) for name, (resumes, jobs, _) in pairs.items()}
chunk_counts = semantic.chunk_counts([text for row in partitions["test"] for text in row.texts])
print("Test documents with multiple chunks:", sum(count > 1 for count in chunk_counts))
display(pd.Series(semantic_scores["test"][0][:6], name="Sentence-BERT test scores").round(4))
""")

    section("12. Logistic regression features and training", """
Each row contains one pair's three similarity scores. The model standardizes these features and fits logistic regression on train.
Validation and test use the fitted pipeline to generate positive-class probabilities.
""", """
features = {name: np.column_stack([keyword[name][0], tfidf[name][0], semantic_scores[name][0]])
            for name in pairs}
display(pd.DataFrame(features["train"][:6], columns=METHODS[:3]).assign(label=train_labels[:6]).round(4))
logistic = fit_logistic(features["train"], train_labels)
rng = np.random.default_rng(SEED)
predictions = {}
for name in ("validation", "test"):
    random_scores, random_seconds = timed(rng.random, len(features[name]))
    probabilities, logistic_seconds = timed(logistic.predict_proba, features[name])
    predictions[name] = np.column_stack([features[name], probabilities[:, 1], random_scores])
scoring_seconds = [keyword["test"][1], tfidf["test"][1], semantic_scores["test"][1]]
scoring_seconds += [sum(scoring_seconds) + logistic_seconds, random_seconds]
""")

    section("13. Evaluation metrics and thresholds", """
Accuracy, precision, recall, and F1 use binary predictions. Macro F1 averages both class F1 scores, and ROC-AUC uses continuous scores.
Each fitted or similarity method selects its cutoff by validation macro F1. Random uses 0.5.
Paired preference gives one point for putting the published match first and half for a tie. nDCG@2 discounts the second position.
Uncertainty uses 2,000 seeded bootstrap draws of duplicate groups.
""", """
method_names = (*METHODS, BASELINE)
thresholds = {
    method: 0.5 if method == BASELINE else tune_threshold(validation_labels, predictions["validation"][:, column])
    for column, method in enumerate(method_names)
}
print(f"Bootstrap draws: {BOOTSTRAPS} | paired tie tolerance: {TIE_TOLERANCE:g}")
scores = dict(zip(method_names, predictions["test"].T))
metrics = {method: calculate_metrics(test_labels, values, thresholds[method], test_groups)
           for method, values in scores.items()}
for method, seconds in zip(method_names, scoring_seconds):
    metrics[method].update(validation_threshold=thresholds[method], test_score_seconds=seconds)
display(pd.Series(thresholds, name="Classification cutoff").round(6))
""")

    section("14. Classification results and model comparison", """
This table comes from the current run. Times measure test scoring. The logistic time includes constructing the three input features.
""", """
comparison = pd.DataFrame.from_dict(metrics, orient="index")
display(comparison[[*METRICS, "pair_ci_low", "pair_ci_high", "test_score_seconds"]].round(4))
figure, axes = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
for axis, measure, label in zip(axes, ("roc_auc", "pair_preference"), ("ROC-AUC", "Paired preference")):
    comparison[measure].iloc[::-1].plot.barh(ax=axis, xlim=(0, 1), color="#285477")
    axis.set_xlabel(label)
show(figure)
""")

    section("15. Confusion matrices", """
Rows are release labels, columns are predicted labels. Here 0 means weaker and 1 means matched.
""", """
figure, axes = plt.subplots(2, 3, figsize=(9, 5.5), layout="constrained")
for axis, (method, summary) in zip(axes.flat, metrics.items()):
    ConfusionMatrixDisplay(np.asarray(summary["confusion_matrix"])).plot(ax=axis, colorbar=False,
                                                                        cmap="Blues")
    axis.set_title(method)
axes.flat[-1].axis("off")
show(figure)
""")

    section("16. Résumé-length baseline and bias analysis", """
Length-only scores use cleaned word counts and a validation-tuned cutoff. Compare the methods when the published match is shorter,
the same length, or longer. Logistic regression omits direct length features, but its similarity scores may still reflect length.
The correlation describes association in this synthetic test.
""", """
validation_lengths = lengths(partitions["validation"])
test_lengths = lengths(partitions["test"])
length_cutoff = tune_threshold(validation_labels, validation_lengths)
length_metrics = calculate_metrics(test_labels, test_lengths, length_cutoff, test_groups)
length_metrics["validation_threshold"] = length_cutoff
logistic_credit = pair_credit(scores["Logistic regression"])[0]
length_credit = pair_credit(test_lengths)[0]
word_difference = test_lengths[::2] - test_lengths[1::2]
strata = pd.DataFrame({"Matched relative length": np.select([word_difference < 0, word_difference > 0],
                                                            ["Shorter", "Longer"], default="Equal"),
                       "Logistic regression": logistic_credit, "Length only": length_credit})
display(pd.Series(length_metrics, name=LENGTH)[[*METRICS, "validation_threshold"]])
display(strata.groupby("Matched relative length").agg(
    triplets=("Length only", "size"), logistic=("Logistic regression", "mean"),
    length_only=("Length only", "mean")).reindex(["Shorter", "Equal", "Longer"]).round(4))
display(pd.Series(correlations(scores["Logistic regression"], test_lengths),
                  name="Spearman correlation").round(4))
difference = logistic_credit - length_credit
print(f"Logistic minus length: {difference.mean():.3f}; group bootstrap 95% CI "
      f"{np.round(paired_bootstrap_interval(difference, test_groups), 4)}")
""")

    section("17. Error analysis and prediction examples", """
Choose the first test triplet in each agreement category. Score margins and distinct shared job-term counts help describe errors.
Only benchmark IDs and numeric summaries are displayed.
""", """
credit = pd.DataFrame({method: pair_credit(values)[0] for method, values in scores.items()})
keyword_correct = credit["Keyword"] == 1
semantic_correct = credit["Sentence-BERT"] == 1
keyword_wrong = credit["Keyword"] == 0
semantic_wrong = credit["Sentence-BERT"] == 0
cases = {
    "Keyword correct, semantic incorrect": keyword_correct & semantic_wrong,
    "Semantic correct, keyword incorrect": semantic_correct & keyword_wrong,
    "Both incorrect": keyword_wrong & semantic_wrong,
    "Both correct": keyword_correct & semantic_correct,
}
display(pd.Series({case: int(mask.sum()) for case, mask in cases.items()}, name="Triplets"))
examples = []
for case, mask in cases.items():
    indices = np.flatnonzero(mask)
    if not len(indices):
        continue
    index = indices[0]
    row = partitions["test"][index]
    job_terms = set(terms(row.job))
    examples.append({
        "Case": case, "Triplet": row.identifier,
        "Matched words": test_lengths[2 * index], "Weaker words": test_lengths[2 * index + 1],
        "Matched shared terms": len(job_terms & set(terms(row.matched))),
        "Weaker shared terms": len(job_terms & set(terms(row.unmatched))),
        **{method: values[2 * index] - values[2 * index + 1] for method, values in scores.items()},
    })
display(pd.DataFrame(examples).round(4))
""")

    section("18. Sample résumé–job matching", """
This fictional example uses the app's ranking function and this notebook's fitted objects.
The experiment evaluates two résumés per job. The demo ranks several jobs for one résumé.
""", """
resume = "Built Python ETL pipelines using SQL, pandas, and automated data quality tests."
jobs = {
    "Data engineer": "Develop Python pipelines, write SQL, and automate data validation.",
    "Pastry chef": "Prepare bread, decorate cakes, and manage baking schedules.",
    "Technical writer": "Document APIs and software workflows for developers.",
}
demo_scores = pd.DataFrame({method: rank_jobs(resume, list(jobs.values()), method,
                                             vectorizer, semantic, logistic)
                            for method in METHODS}, index=pd.Index(jobs, name="Job"))
display(demo_scores.sort_values("Logistic regression", ascending=False).round(4))
""")

    section("19. Reproducibility check and conclusion", """
The saved files supply comparison targets only. Verify the recreated split, fixed cutoffs, held-out metrics, and exact confusion matrices.
The tolerance allows small floating-point differences. Runtime depends on the machine and is excluded from the check.

RJDB's synthetic editing process can make word overlap and length strong cues. Its labels do not measure real hiring decisions or validate
the app's job ranking direction. The benchmark also does not establish generalization or fairness across occupations or groups.
""", """
saved = json.loads((results / "rjdb_evaluation.json").read_text(encoding="utf-8"))
saved_length = json.loads((results / "rjdb_final_audit.json").read_text(encoding="utf-8"))["length_baseline"]
saved_manifest = pd.read_csv(results / "rjdb_split_manifest.csv").sort_values("triplet").reset_index(drop=True)
pd.testing.assert_frame_equal(manifest, saved_manifest)
fields = [*METRICS, "validation_threshold", "pair_ci_low", "pair_ci_high"]
for method, summary in {**metrics, LENGTH: length_metrics}.items():
    expected = saved_length if method == LENGTH else saved["metrics"][method]
    np.testing.assert_allclose([summary[field] for field in fields], [expected[field] for field in fields],
                               rtol=0, atol=2e-6, err_msg=method)
    assert summary["confusion_matrix"] == expected["confusion_matrix"], method
    assert summary["pairs_tied"] == expected["pairs_tied"], method
print(f"Verified the split, metrics, cutoffs, and confusion matrices for {len(metrics) + 1} methods and baselines.")
best = comparison["pair_preference"].idxmax()
standalone = comparison.loc[list(METHODS[:3]), "pair_preference"].idxmax()
print(f"Highest paired preference: {best} ({comparison.at[best, 'pair_preference']:.1%}).")
print(f"Strongest standalone matcher: {standalone} ({comparison.at[standalone, 'pair_preference']:.1%}).")
""")

    section("20. References and project repository", """
- Megagon Labs. (2025). [Resume-Job Description Benchmark, pinned release](https://github.com/megagonlabs/rjdb/tree/5a8e7069f7dfc1f26ded969340ab4a1648fb0c7f).
- Pezeshkpour et al. (2023). [Distilling large language models using skill-occupation graph context for HR-related tasks](https://doi.org/10.48550/arXiv.2311.06383).
- Salton and Buckley (1988). [Term-weighting approaches in automatic text retrieval](https://doi.org/10.1016/0306-4573(88)90021-0).
- Reimers and Gurevych (2019). [Sentence-BERT](https://aclanthology.org/D19-1410/).
- Järvelin and Kekäläinen (2002). [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418).
- [CS 746 GitHub repository](https://github.com/lakkasaniparthu/AI-resume-job-matching) and [report handoff](../report/REPORT_HANDOFF.md).
""")

    return nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })


def mask_warning_paths(notebook):
    """Keep warning messages while removing machine-specific source paths."""
    prefix = re.compile(r"(?im)^(?:[a-z]:[\\/]|/)[^:\n]+(?=:\d+: \w+Warning:)")
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if output.output_type == "stream" and output.name == "stderr":
                output.text = prefix.sub("<local path>", output.text)


def main():
    scratch = ROOT / "work"
    scratch.mkdir(exist_ok=True)
    for name, folder in (("IPYTHONDIR", "ipython"), ("JUPYTER_RUNTIME_DIR", "jupyter-runtime")):
        path = scratch / folder
        path.mkdir(exist_ok=True)
        os.environ.setdefault(name, str(path))
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with TemporaryDirectory(dir=scratch) as directory:
        manager = AsyncKernelManager(kernel_name="python3",
                                     connection_file=str(Path(directory) / "kernel.json"))
        client = NotebookClient(build_notebook(), km=manager, timeout=900,
                                resources={"metadata": {"path": str(ROOT)}})
        with asyncio.Runner(loop_factory=loop_factory) as runner:
            destination = runner.run(client.async_execute(cleanup_kc=True))
    path = ROOT / "notebooks/01_rjdb_experiment.ipynb"
    mask_warning_paths(destination)
    nbformat.write(destination, path)
    print(f"Executed and saved {path}.")


if __name__ == "__main__":
    main()
