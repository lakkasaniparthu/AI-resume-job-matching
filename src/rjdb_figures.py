"""Generate report figures and descriptive statistics from the RJDB run."""

from collections import Counter
import json
import os

import numpy as np
import pandas as pd

from .matching import terms
from .rjdb import ROOT, read_release

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


FIGURES = ROOT / "report/figures"
RESULTS = ROOT / "results"
ROLES = ("Job descriptions", "Matched résumés", "Unmatched résumés")
COLORS = ("#285477", "#117A72", "#BE5C2B")
SKILLS = ("python", "sql", "excel", "project management", "data analysis", "communication",
          "customer service", "leadership", "c++", "c#", ".net", "java", "javascript", "aws",
          "linux", "docker", "budgeting", "quality assurance", "microsoft office", "tableau")


def save(figure, filename):
    figure.savefig(FIGURES / filename, dpi=300, facecolor="white")
    plt.close(figure)


def describe(source):
    triplets = [row for rows in source.values() for row in rows]
    roles = list(zip(*(row.texts for row in triplets)))
    lengths = [np.asarray([len(text.split()) for text in docs]) for docs in roles]
    frequencies = {role: Counter(token for text in docs for token in terms(text))
                   for role, docs in zip(ROLES, roles)}
    skills = {}
    for role, docs in zip(ROLES, roles):
        counts = Counter({skill: 0 for skill in SKILLS})
        for text in docs:
            words = terms(text)
            present = set(words) | {" ".join(pair) for pair in zip(words, words[1:])}
            counts.update(present & set(SKILLS))
        skills[role] = dict(counts)
    matched, unmatched = lengths[1:]
    summary = {
        "release_complete_triplets": len(triplets),
        "text_length_whitespace_tokens": {
            role: {"min": int(values.min()), "median": float(np.median(values)),
                   "mean": float(values.mean()), "max": int(values.max())}
            for role, values in zip(ROLES, lengths)
        },
        "top_content_words": {key: dict(value.most_common(15)) for key, value in frequencies.items()},
        "selected_skill_document_frequency": skills,
        "matched_longer_triplets": int((matched > unmatched).sum()),
        "same_length_triplets": int((matched == unmatched).sum()),
        "unmatched_longer_triplets": int((matched < unmatched).sum()),
    }
    return summary, lengths, skills


def lengths_figure(values):
    figure, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
    bins = np.histogram_bin_edges(np.concatenate(values), bins=30)
    for name, lengths, color in zip(ROLES, values, COLORS):
        axis.hist(lengths, bins=bins, histtype="step", linewidth=2, color=color,
                  label=name, weights=np.full(len(lengths), 100 / len(lengths)))
    axis.set(title="Figure 1. RJDB document lengths", xlabel="Whitespace tokens",
             ylabel="Documents per text role (%)")
    axis.legend(frameon=False)
    save(figure, "figure_01_document_lengths.png")


def skills_figure(skills):
    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    selected = sorted(SKILLS, key=lambda skill: -sum(skills[role][skill] for role in ROLES))[:8]
    y = np.arange(len(selected))
    for offset, name, color in zip((-.22, 0, .22), ROLES, COLORS):
        axis.barh(y + offset, [skills[name][skill] for skill in selected], height=.21,
                  color=color, label=name)
    axis.set_yticks(y, selected)
    axis.invert_yaxis()
    axis.set(title="Figure 2. Selected technical terms in RJDB",
             xlabel="Documents with a literal term")
    axis.legend(frameon=False, fontsize=9)
    save(figure, "figure_02_skill_mentions.png")


def comparison_figure(table):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    y = np.arange(len(table))
    centers = table["pair_preference"].to_numpy()
    low, high = table["pair_ci_low"].to_numpy(), table["pair_ci_high"].to_numpy()
    axes[0].errorbar(centers, y, xerr=[centers - low, high - centers], fmt="o",
                     color=COLORS[0], capsize=4)
    axes[0].axvline(.5, color="#8996A3", linestyle="--")
    axes[0].set(xlim=(0, 1.02), xlabel="Paired preference (95% group bootstrap CI)")
    axes[1].barh(y, table["roc_auc"], color=COLORS[1], height=.5)
    axes[1].set(xlim=(0, 1.02), xlabel="ROC-AUC")
    for axis in axes:
        axis.set_yticks(y, table.index)
        axis.set_ylim(len(table) - 0.5, -0.5)
    figure.suptitle("Figure 3. Held-out RJDB model performance")
    save(figure, "figure_03_model_comparison.png")


def confusion_figure(metrics):
    figure, axes = plt.subplots(2, 3, figsize=(8, 5.5), layout="constrained")
    maximum = max(np.max(summary["confusion_matrix"]) for summary in metrics.values())
    for axis, (method, summary) in zip(axes.flat, metrics.items()):
        matrix = summary["confusion_matrix"]
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for row in range(2):
            for column in range(2):
                count = matrix[row][column]
                axis.text(column, row, str(count), ha="center", va="center",
                          color="white" if count > maximum / 2 else "#16212D")
        axis.set(title=method, xlabel="Predicted", xticks=[0, 1], yticks=[0, 1])
    for axis in axes[:, 0]:
        axis.set_ylabel("Release label")
    for axis in list(axes.flat)[len(metrics):]:
        axis.axis("off")
    figure.suptitle("Figure 4. Held-out confusion matrices")
    save(figure, "figure_04_confusion_matrices.png")


def architecture_figure():
    figure, axis = plt.subplots(figsize=(10, 4.1), layout="constrained")
    axis.set(xlim=(0, 10), ylim=(0, 4.6))
    axis.axis("off")
    boxes = {
        "RJDB triplets\nPinned release": (0.15, 2.95, 1.55, .85),
        "Normalize and group\nPartition by duplicate clusters": (2.0, 2.95, 2.25, .85),
        "Keyword, TF-IDF, Sentence-BERT\nThree pair similarity features": (4.55, 2.95, 2.55, .85),
        "Logistic regression\nTrain on similarities": (7.4, 2.95, 2.4, .85),
        "User résumé and jobs\nStreamlit session": (0.15, 1.0, 1.8, .85),
        "Shared scoring methods\nUse fitted artifacts": (2.65, 1.0, 2.15, .85),
        "Ranked jobs\nLocal recommendations": (5.4, 1.0, 1.75, .85),
        "Validation cutoffs\nHeld-out metrics and figures": (7.75, 1.0, 2.05, .85),
    }
    for title, (x, y, width, height) in boxes.items():
        axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.04",
                                     facecolor="#E7F2F1" if y < 2 and x < 7.5 else "#E8F0F8",
                                     edgecolor="#476581", linewidth=1.0))
        axis.text(x + width / 2, y + height / 2, title, ha="center", va="center", fontsize=9)
    for start, end in [((1.71, 3.37), (1.96, 3.37)), ((4.26, 3.37), (4.51, 3.37)),
                       ((7.11, 3.37), (7.36, 3.37)), ((8.6, 2.9), (8.6, 1.9)),
                       ((5.05, 2.9), (4.32, 1.9)), ((1.98, 1.42), (2.61, 1.42)),
                       ((4.83, 1.42), (5.36, 1.42)), ((7.08, 2.96), (7.8, 1.9))]:
        axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#476581"})
    axis.set_title("Figure 5. RJDB experiment and Streamlit recommendation workflow", loc="left")
    save(figure, "figure_05_architecture.png")


def score_distributions():
    pairs = pd.read_csv(RESULTS / "rjdb_pair_predictions.csv")
    methods = [name for name in pairs["method"].unique() if name != "Random"]
    figure, axes = plt.subplots(2, 2, figsize=(8.5, 6), layout="constrained")
    for axis, method in zip(axes.ravel(), methods):
        rows = pairs[pairs["method"] == method]
        values = [rows["matched_score"], rows["unmatched_score"]]
        bins = np.histogram_bin_edges(np.concatenate(values), bins=25)
        for name, scores, color in zip(("Matched", "Unmatched"), values, COLORS[1:]):
            axis.hist(scores, bins=bins, histtype="step", linewidth=1.8, color=color, label=name)
        axis.set(title=method, xlabel="Score", ylabel="Test pairs")
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle("Figure 6. Match-score distributions on the held-out pairs")
    save(figure, "figure_06_score_distributions.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary, lengths, skills = describe(read_release()[0])
    (RESULTS / "rjdb_eda.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lengths_figure(lengths)
    skills_figure(skills)
    architecture_figure()
    evaluation = RESULTS / "rjdb_evaluation.json"
    if evaluation.exists():
        metrics = json.loads(evaluation.read_text(encoding="utf-8"))["metrics"]
        audit = RESULTS / "rjdb_final_audit.json"
        comparison_file = RESULTS / "rjdb_model_comparison.csv"
        if audit.exists():
            metrics["Résumé length only"] = json.loads(audit.read_text(encoding="utf-8"))["length_baseline"]
            comparison_file = RESULTS / "rjdb_final_comparison.csv"
        comparison_figure(pd.read_csv(comparison_file, index_col="method"))
        confusion_figure(metrics)
        score_distributions()
    print(f"Saved RJDB EDA and figures in {FIGURES}.")


if __name__ == "__main__":
    main()
