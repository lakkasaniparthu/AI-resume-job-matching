"""Build and execute the notebook from the saved experiment and EDA artifacts."""

import asyncio
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import AsyncKernelManager
from nbclient import NotebookClient

from .rjdb import ROOT


def main():
    markdown = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    cells = [
        markdown("""# CS 746 / PDS — RJDB evaluation

The Resume-Job Description Benchmark supplies a job description, a generated matching résumé,
and an edited weaker résumé. The public JSONL files are pinned in the repository downloader.
The numerical outputs in this notebook come from the actual saved CPU experiment.
See [the report handoff](../report/REPORT_HANDOFF.md) for attribution, configuration, and interpretation.
"""),
        code("""import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

root = Path.cwd()
if not (root / "results").is_dir():
    root = root.parent
results = root / "results"
figures = root / "report" / "figures"

def load_json(name):
    return json.loads((results / name).read_text(encoding="utf-8"))
"""),
        markdown("""## Dataset and leakage checks

Two binary pairs come from every complete triplet. The official test file stays held out.
Development triplets were split by connected groups of exact and highly similar texts.
Generation metadata does not enter the scores.
"""),
        code("""audit = load_json("rjdb_dataset.json")
source = pd.DataFrame.from_dict(audit["source_files"], orient="index")
display(source[["rows", "unique_jobs", "unique_resumes_either_role", "excluded_missing_rows"]])
display(pd.DataFrame.from_dict(audit["split_audit"]["partitions"], orient="index"))
display(pd.Series({
    "Exact repeated triplets": audit["split_audit"]["exact_duplicate_triplets_excluded"],
    "Highly similar résumé-text pairs": audit["split_audit"]["resume_text_groups_audit"]["near_duplicate_text_pairs"],
    "Development triplets removed for test-group overlap": audit["split_audit"]["dev_triplets_removed_for_test_group_overlap"],
}, name="Count"))
"""),
        markdown("""## Exploratory data analysis

Word counts are whitespace-delimited. The technical-term counts use a fixed vocabulary and
count the number of documents that contain each selected term.
"""),
        code("""eda = load_json("rjdb_eda.json")
display(pd.DataFrame.from_dict(eda["text_length_whitespace_tokens"], orient="index").round(2))
display(pd.DataFrame(eda["selected_skill_document_frequency"]).loc[
    lambda frame: frame.sum(axis=1).nlargest(8).index
])
display(Image(filename=str(figures / "figure_01_document_lengths.png"), width=780))
"""),
        markdown("""## Held-out results

ROC-AUC uses all labeled test pairs. Paired preference gives one point when a job's matched
candidate outscores its weaker candidate, half a point for a tie, and zero otherwise.
The paired nDCG@2 calculation uses gain 1 for the matched résumé and gain 0 for the weaker one,
with logarithmic rank discount and average credit over tied orders.
Score-based thresholds were selected on validation. Random uses a fixed threshold of 0.5.
The intervals resample test duplicate groups.
"""),
        code("""comparison = pd.read_csv(results / "rjdb_final_comparison.csv", index_col="method")
display(comparison[[
    "accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc", "pair_preference",
    "pair_ci_low", "pair_ci_high", "ndcg_at_2", "test_score_seconds"
]].round(4))
display(Image(filename=str(figures / "figure_03_model_comparison.png"), width=820))
display(Image(filename=str(figures / "figure_04_confusion_matrices.png"), width=820))
"""),
        markdown("""## Résumé length diagnostic

Logistic regression takes the three similarity scores as inputs. The strata show how often
it prefers the published match when it is shorter, equally long, or longer than its counterpart.
The correlations describe association within this synthetic test.
"""),
        code("""final_audit = load_json("rjdb_final_audit.json")
display(pd.Series(final_audit["recomputed_validation_thresholds"], name="Validation cutoff"))
display(pd.read_csv(results / "rjdb_length_strata.csv").round(4))
display(pd.Series(final_audit["score_length_spearman"], name="Spearman rho").round(4))
print("Paired improvement over length alone and 95% interval:",
      final_audit["logistic_minus_length_pair_preference"],
      final_audit["logistic_minus_length_pair_preference_95_percent_ci"])
"""),
        markdown("""## Examples and interpretation

Identifiers are line numbers in the pinned test file, with the source split prefixed.
The experiment compares two résumés for one job. The app demonstrates the reverse direction
on user-entered job descriptions. The synthetic pairing protocol can create lexical and
length shortcuts that affect results.
"""),
        code("""error = load_json("rjdb_error_summary.json")
print("Preference from choosing the longer résumé on held-out triplets:",
      round(error["test_preference_if_always_choosing_the_longer_resume"], 4))
display(pd.read_csv(results / "rjdb_error_examples.csv"))
display(pd.read_csv(results / "rjdb_prediction_examples.csv").pivot(
    index=["case", "triplet"], columns="method", values="margin"
).round(4))
"""),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })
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
        client = NotebookClient(notebook, km=manager, timeout=90,
                                resources={"metadata": {"path": str(ROOT)}})
        with asyncio.Runner(loop_factory=loop_factory) as runner:
            destination = runner.run(client.async_execute(cleanup_kc=True))
    path = ROOT / "notebooks/01_rjdb_experiment.ipynb"
    nbformat.write(destination, path)
    print(f"Executed and saved {path}.")


if __name__ == "__main__":
    main()
