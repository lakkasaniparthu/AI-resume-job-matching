# CS 746 / PDS — AI Resume–Job Matching System

This project compares keyword overlap, TF-IDF cosine, Sentence-BERT cosine, and logistic regression on the synthetic Resume–Job Description Benchmark (RJDB). A local Streamlit app uses the same methods to rank job descriptions entered by a job seeker.

[Project repository](https://github.com/lakkasaniparthu/AI-resume-job-matching)

## Windows setup

Use Git and 64-bit CPython 3.14. The verified interpreter was Python 3.14.4. To clone and set up the project in PowerShell:

~~~powershell
git clone https://github.com/lakkasaniparthu/AI-resume-job-matching.git
Set-Location AI-resume-job-matching
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
~~~

If bare python resolves to a Windows Store alias, use the full path to an installed CPython 3.14 interpreter to create the environment. The requirements target Windows x64 and include the official CPU-only PyTorch wheel. The VS Code workspace points to .venv and recommends Microsoft’s Python and Jupyter extensions.

## Reproduce the experiment

~~~powershell
.\.venv\Scripts\python.exe -m src.download_rjdb
.\.venv\Scripts\python.exe -m src.experiment
.\.venv\Scripts\python.exe -m src.rjdb_error_analysis
.\.venv\Scripts\python.exe -m src.rjdb_final_audit
.\.venv\Scripts\python.exe -m src.rjdb_figures
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
~~~

The downloader checks the two pinned JSONL files against SHA-256. The optional larger training file from the publisher is outside the primary run. The first experiment run downloads the pinned all-MiniLM-L6-v2 model. Scoring all partitions takes several minutes on the tested CPU. Raw files and fitted artifacts remain local.

## Run the analysis notebook

After setup, run the RJDB downloader above. Open [the executed notebook](notebooks/01_rjdb_experiment.ipynb) in VS Code with the Python and Jupyter extensions. Select the project’s `.venv` kernel, then choose **Restart Kernel and Run All Cells**. The notebook loads the checksummed source, runs EDA, recreates the splits, scores all three partitions, and fits logistic regression in memory. The final cell checks the split, metrics, and confusion matrices against the committed results. The first run needs access to the pinned encoder download and may take several minutes on CPU.

To regenerate the executed notebook from the same cell definitions in PowerShell:

~~~powershell
.\.venv\Scripts\python.exe -m src.rjdb_notebook
~~~

The notebook can run directly after the data download. It uses the published result files only to verify its final numbers.

## Launch the app

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
~~~

Paste résumé text or upload a UTF-8 .txt file. Paste job descriptions and put --- on a separate line between jobs. Select a matching method and choose **Rank jobs**. The experiment creates the local artifact used by TF-IDF and logistic regression. The app processes inputs in the current session and saves no uploaded text. It is a job-search assistance tool.

## Dataset, findings, and limitations

The experiment uses GitHub development and official test files from RJDB at revision 5a8e7069f7dfc1f26ded969340ab4a1648fb0c7f. The upstream repository declares CC BY-SA 4.0 and provides separate notices for source components. Each triplet contains one job, a matching generated résumé, and a weaker generated résumé edited from the match. The study holds the official test triplets out and uses grouped subsets of development for training and validation. [Pinned RJDB data](https://github.com/megagonlabs/rjdb/tree/5a8e7069f7dfc1f26ded969340ab4a1648fb0c7f), [benchmark paper](https://arxiv.org/abs/2311.06383)

Download the source texts locally for educational use with the checksummed downloader above. The published project contains evaluation statistics, benchmark IDs, and scores. See the upstream research-use and redistribution notes alongside the license. [Pinned RJDB notices](https://github.com/megagonlabs/rjdb/blob/5a8e7069f7dfc1f26ded969340ab4a1648fb0c7f/README.md), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Results on 2,000 held-out pairs from 1,000 official test triplets:

| Method | Accuracy | Macro F1 | ROC-AUC | Paired preference |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 0.636 | 0.636 | 0.689 | 89.6% |
| TF-IDF | 0.609 | 0.608 | 0.660 | 86.5% |
| Sentence-BERT | 0.596 | 0.591 | 0.648 | 80.4% |
| Logistic regression | 0.655 | 0.654 | 0.721 | 92.2% |
| Random | 0.484 | 0.484 | 0.472 | 46.5% |
| Résumé length only | 0.605 | 0.604 | 0.643 | 85.4% |

Keyword was the strongest standalone matcher and scored the test batch in 0.22 seconds. The logistic model uses only the three similarity scores and preferred the match in 81.0% of the 137 triplets where it was shorter. Its score margin still had a positive association with the word-count difference (Spearman ρ = 0.442). These results describe this synthetic benchmark, which compares two résumés for each job. The app’s one-résumé-to-many-jobs ranking is a demonstration. [Full results](results/rjdb_final_comparison.csv), [confusion matrices](report/figures/figure_04_confusion_matrices.png), [report handoff](report/REPORT_HANDOFF.md)

## Layout

- **src/** contains data loading, scoring, experiments, descriptive analysis, and the notebook builder.
- **data/raw/** holds untouched sources. **data/processed/** is reserved for local transformations.
- **models/** holds fitted artifacts. **work/** holds local caches.
- **results/** contains source and split audits, metrics, and ID-only predictions.
- **report/** contains the report handoff and six numbered 300 dpi figures.
- **notebooks/** contains the executed analysis. **tests/** contains unit and Streamlit tests.
