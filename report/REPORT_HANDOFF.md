# CS 746 / PDS final report handoff

- **Project** — AI Résumé–Job Matching System
- **Repository** — [GitHub project](https://github.com/lakkasaniparthu/AI-resume-job-matching)
- **Benchmark** — Megagon Labs Resume–Job Description Benchmark (RJDB)
- **Research question** — Can NLP and machine learning improve text-based matching against a keyword baseline on RJDB?
- **Experiment** — Windows 11, CPython 3.14.4, AMD Ryzen 7 7445HS, CPU-only PyTorch, seed 746, November 28, 2026.

## Writing the final report

Use Times New Roman 12 pt, 1.5 line spacing, and 1-inch margins. Target 8–12 pages of body text, excluding references and appendices, and export the final submission to PDF. Include a 150–250-word abstract, the eight substantive sections outlined below, and consistently formatted APA references. Number, caption, and cite each numbered table and figure in the body. The present handoff is source material for that report. The student will prepare the accurate AI disclosure separately before submission. The AI usage file is an empty placeholder, with earlier records available in the original local development history.

### Abstract draft

This study evaluated whether text similarity and supervised learning improve résumé–job matching on the Resume–Job Description Benchmark (RJDB). RJDB contains synthetic job descriptions paired with a generated matching résumé and a weaker version produced by removing selected information. A CPU experiment compared keyword Jaccard overlap, TF-IDF cosine similarity, chunked Sentence-BERT cosine similarity, and logistic regression trained on these three scores. The development data supplied grouped training and validation partitions, and the publisher’s 1,000 test triplets remained held out. On 2,000 test pairs, logistic regression achieved the highest ROC-AUC (0.721) and paired preference (92.2%). Keyword overlap was the strongest standalone scorer (ROC-AUC 0.689 and paired preference 89.6%) and scored the test batch in 0.22 seconds. Sentence-BERT scored 80.4% on paired preference and took 83.29 seconds. Choosing the longer résumé alone achieved 85.4% paired preference, showing a substantial cue from the data generation process. The results support a modest improvement from combining similarities on RJDB and show that semantic embeddings alone do not necessarily improve matching. A local Streamlit application reuses the scoring methods to rank user-entered jobs as a job-search aid.

## 1. Introduction

- Job seekers benefit from searching descriptions that express skills in different ways. Compare the benefit and compute cost of increasingly complex scoring methods against a simple overlap baseline.
- Define two measured tasks. Binary pair classification asks whether a résumé is the benchmark’s matched or weaker résumé. Paired discrimination asks which of the two résumés a method prefers for the same vacancy. The Streamlit demo scores several user-entered vacancies for one résumé.
- The original course question is addressed on this synthetic benchmark. RJDB does not furnish alternative jobs with relevance judgments for a given résumé, so the application’s recommendation direction is a demonstration.

## 2. Dataset and EDA

RJDB was published by Megagon Labs and is described by Pezeshkpour et al. The publisher says GPT-4 generated jobs and résumés from skill–occupation context, drawing on a DICE graph, BLS occupations, and Indeed statistical insights. The weaker résumé is produced by filtering selected information from the corresponding matched résumé. The label is the published role in the triplet, with matched = 1 and unmatched = 0. Treat unmatched as the released weaker example. The benchmark does not independently establish real-world rejection. Human annotation agreement is unavailable for this experiment.

The repository declares CC BY-SA 4.0. Its README provides educational-use guidance and separate third-party notices. Cite the pinned source. The original source texts, upstream notices, and model binaries are local and ignored by Git. Report examples use source line identifiers, metrics, and term counts rather than reproducing source texts. [Pinned RJDB release](https://github.com/megagonlabs/rjdb/tree/5a8e7069f7dfc1f26ded969340ab4a1648fb0c7f), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

**Table 1. Public files and experimental groups.**

| Source or split | Triplets | Pair labels 1 / 0 | Role |
| --- | ---: | ---: | --- |
| GitHub development file | 2,454 | 2,454 / 2,454 | Source of the training and validation groups |
| Training groups | 1,963 | 1,963 / 1,963 | Fit the vectorizer and logistic regression |
| Validation groups | 491 | 491 / 491 | Set binary classification cutoffs |
| GitHub official test file | 1,000 | 1,000 / 1,000 | Held-out evaluation |
| Separately hosted upstream training file | 50,000 | 50,000 / 50,000 structurally | Downloaded and audited, outside this experimental run |

The experiment uses only the two small GitHub-hosted files so the inputs can be pinned by Git revision and scored on the laptop in minutes. Of the 3,454 experimental source triplets, all three required text fields are present, with 3,454 distinct normalized job descriptions and 6,908 distinct normalized résumé texts across roles. There are no exact duplicate triplets, identical matched/unmatched texts, or exact pairs with conflicting labels. Ten pairs of distinct résumé texts reached the near-duplicate threshold, all inside their own triplet. No such components spanned the partitions. The separate 50,000-row file has no missing required fields or exact normalized text overlap with the GitHub files. A near-duplicate audit of that file is outside the scope because it is not used in the run.

**Table 2. Description length in the experimental source files.**

| Document type | Minimum | Median | Mean | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Job description | 92 | 175 | 178.13 | 350 |
| Matched résumé | 29 | 94 | 96.91 | 242 |
| Unmatched résumé | 23 | 80 | 83.12 | 271 |

Lengths are whitespace-delimited tokens after normalization. Figure 1 shows the three distributions. Figure 2 uses a fixed vocabulary of 20 terms and displays the eight most frequent by combined document count. Common words include *experience*, *skills*, and *education*. Common content and headings such as *personal*, *information*, and *email* reveal template structure. Counts are literal occurrences, and taxonomy coverage is limited.

## 3. Data preprocessing and feature engineering

1. Verify SHA-256 of the pinned development and test files. Parse only the three modeling text fields. Map the two published résumé roles to binary labels. Omit generation metadata, including the skill/experience lists and filtered-information notes.
2. Apply Unicode NFKC, remove email addresses, HTTP/WWW links and common North American phone patterns, then collapse whitespace. Keep technical punctuation. Lexical features case-fold and tokenize terms including C++, C#, and .NET, and remove English stop words. The pretrained model uses its own tokenizer.
3. Audit missing fields, normalized duplicate triplets, contradictory exact pair labels, and shared normalized documents. Use five-token shingle Jaccard at 0.80 to connect near duplicates between résumé texts or between job texts. Keep each triplet in one component, and reserve the official test file. A development triplet sharing a component with the official test would be removed. The observed count was zero. Shuffle development groups using seed 746 and a 20% validation fraction.
4. Use only training documents for the TF-IDF vocabulary and inverse document frequencies. Learn feature scaling and logistic regression from training pairs. Use validation alone for threshold selection. The fixed pretrained encoder is run on each partition without fitting to benchmark labels. The primary pipeline uses no sample selection based on held-out performance.

## 4. Methodology and system architecture

- **Keyword.** Form a set of content tokens for each text. The Jaccard score is intersection size divided by union size. An empty union yields zero.
- **TF-IDF.** Fit word unigrams and bigrams with sublinear term frequency, smoothed IDF, minimum document frequency 1, and L2-normalized sparse vectors. Their paired dot product equals cosine similarity.
- **Sentence-BERT.** Use the frozen English all-MiniLM-L6-v2 checkpoint at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Encode 220-token windows with 30 tokens of overlap. Average normalized 384-dimensional chunk vectors, L2-normalize each document vector, and use cosine. Infer on CPU with batch size 32 and four PyTorch threads. Deduplicate chunks within each scoring batch. Of 3,000 source documents in the test set, 538 required more than one chunk and the maximum was three.
- **Logistic regression.** Standardize the three trainable input columns using the training pairs. Fit an L2-regularized logistic model with C = 1 and the scikit-learn default L-BFGS solver. Use its positive-class score to rank and its validation cutoff for classification. Features are available from the two texts at inference.
- **Random ranking.** Use uniform pseudorandom scores from NumPy seed 746 and a binary cutoff of 0.5 for the reference run. The expected pair preference under random ordering is 0.5. The reported results are from one deterministic draw.
- **Application.** A local Streamlit form accepts typed or uploaded UTF-8 résumé text and pasted job descriptions. Resumes stay in the session. The application uses the same four scorers and the fitted local artifacts. It displays similarity scores or synthetic-label probabilities and interprets them as suggestions.

Figure 5 shows the experiment and app. Reserve validation cutoffs and held-out evaluation for research reporting. The interface ranks by raw method score.

## 5. Experimental setup and results

Classification metrics are calculated over 2,000 held-out labeled pairs. Precision, recall, and F1 refer to the matched class. Macro F1 averages the two class F1 scores. ROC-AUC uses the continuous scores. Thresholds maximize macro F1 on validation and select the larger cutoff on a tie. Paired preference uses 1 for a correct within-triplet order, 0.5 for a score tie within 10⁻⁷, and 0 for an incorrect order. Paired nDCG@2 assigns the matched résumé gain 1 and the weaker résumé gain 0, discounts the second position by 1/log₂(3), and averages tied orders. The test groups are sampled with replacement for 2,000 draws to obtain 95% percentile intervals for paired preference and the paired improvement.

**Table 3. Actual held-out results.**

| Method | Accuracy | Precision | Recall | F1 | Macro F1 | ROC-AUC | Paired preference (95% CI) | nDCG@2 | Test scoring seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Keyword | 0.6360 | 0.6300 | 0.6590 | 0.6442 | 0.6358 | 0.6887 | 0.8960 (0.8765–0.9150) | 0.9616 | 0.220 |
| TF-IDF | 0.6085 | 0.6090 | 0.6060 | 0.6075 | 0.6085 | 0.6603 | 0.8650 (0.8440–0.8860) | 0.9502 | 0.520 |
| Sentence-BERT | 0.5955 | 0.5793 | 0.6980 | 0.6331 | 0.5912 | 0.6481 | 0.8040 (0.7800–0.8290) | 0.9277 | 83.294 |
| Logistic regression | 0.6545 | 0.6556 | 0.6510 | 0.6533 | 0.6545 | 0.7208 | 0.9220 (0.9050–0.9390) | 0.9712 | 84.034 |
| Random | 0.4840 | 0.4841 | 0.4880 | 0.4861 | 0.4840 | 0.4725 | 0.4650 (0.4350–0.4950) | 0.8025 | <0.001 |
| Résumé length only | 0.6045 | 0.5992 | 0.6310 | 0.6147 | 0.6042 | 0.6429 | 0.8540 (0.8315–0.8750) | 0.9461 | 0.007 |

Test scoring times exclude model loading and fitting. Logistic regression time includes calculating all three features. The run measured 1.216 s for fitting TF-IDF, 11.453 s for loading the local semantic model, and 0.015 s for fitting logistic regression once the training features existed. Timing is a single wall-clock run on this laptop. Figures 3–4 compare performance and confusion matrices. Figure 6 shows overlapping score distributions. The thresholds, exact values, and counts are available in the accompanying tables and JSON.

**Comparative analysis.** Logistic regression gained 2.6 percentage points in paired preference over Keyword (95% paired bootstrap interval 0.85–4.25 points in this test sample). Keyword had the strongest standalone scores and scored the batch about 379 times faster than Sentence-BERT. Standalone semantic scores improved recall to 0.698 with the selected cutoff, but produced 507 false positives, compared with 387 for Keyword and 342 for logistic regression. Discriminating two résumés for one job was easier than applying one common cutoff to pairs from different jobs.

**Validation and leakage audit.** Independent rescoring reproduced the saved validation cutoffs for Keyword (0.179688), TF-IDF (0.296539), Sentence-BERT (0.642194), and logistic regression (0.536103). The length-only diagnostic uses a validation-selected cutoff of 86 cleaned whitespace-delimited tokens. Random uses a fixed cutoff of 0.5. The audit reconstructed the held-out metrics and confusion matrices from the saved scores. It also reproduced the split manifest, found zero exact cleaned text overlap and zero shared duplicate groups across partitions, and recovered the saved TF-IDF vocabulary and IDF weights by fitting on training documents only. The release role supplies the target, and inference consumes document text. The audit found no target leakage through these mechanisms. Synthetic generation cues and potential overlap with the encoder’s pretraining corpus remain limitations.

## 6. Error analysis

**Table 4. Selected observed pair outcomes.** Positive margins prefer the published matched résumé. The CSV contains each actual score and all method margins.

| Triplet | Keyword and Sentence-BERT result | Matched / weaker résumé words | Distinct job terms shared, matched / weaker |
| --- | --- | ---: | ---: |
| test:0001 | Keyword correct, Sentence-BERT incorrect | 88 / 83 | 31 / 28 |
| test:0007 | Sentence-BERT correct, Keyword incorrect | 108 / 98 | 23 / 23 |
| test:0010 | Both incorrect | 146 / 173 | 30 / 36 |
| test:0003 | Both correct | 65 / 84 | 17 / 12 |

Keyword was correct and Sentence-BERT incorrect on 156 triplets. The opposite occurred on 63. Both were correct on 735 and both incorrect on 36. The remaining 10 are Keyword ties. In test:0010 the weaker résumé is longer and shares more distinct job terms, a plausible reason for lexical false preference. In test:0007 the same number of distinct job terms appear in each résumé, and aggregate embedding similarity distinguishes them. This observation does not establish which phrases drove the embedding. In test:0003 both scorers prefer the shorter matched résumé, showing that length cannot explain every success.

**Table 5. Held-out paired preference by résumé length.**

| Length of matched résumé | Triplets | Logistic regression | Length only |
| --- | ---: | ---: | ---: |
| Shorter | 137 | 81.0% | 0.0% |
| Equal | 18 | 77.8% | 50.0% |
| Longer | 845 | 94.3% | 100.0% |

The fitted logistic model has three inputs, one per similarity method. This already provides the requested comparison without explicit length features. Across all test triplets, it improved over length alone by 6.8 percentage points in paired preference (95% paired group bootstrap interval 4.4–9.25 points). The logistic score margin and word-count difference were positively associated (Spearman ρ = 0.442). Within release classes, score and word count were also positively associated (ρ = 0.177 matched and 0.355 weaker). These are descriptive associations. Length can affect the similarity inputs, and the shorter-match subset shows that length alone cannot explain the model’s performance. The equal-length estimate is based on 18 cases.

## 7. Discussion, limitations, and conclusions

- All methods beat the seeded random baseline on the reported test. The combined supervised scorer improved over a simple keyword baseline, and standalone Sentence-BERT did not. The size of the improvement and its compute cost both matter for a local app.
- Synthetic positives share job-generation context. The weaker résumé is derived from the matched résumé, so common wording, length, and templated editing can influence the result. Pair grouping prevents the measured kinds of data overlap, while generator artifacts can still appear in all partitions.
- The source graph and English-language generation limit occupation, language, and demographic coverage. The run lacks independently collected job seeker judgments and a demographic design. Its scores cannot substantiate real-world fairness, probabilities of getting hired, candidate suitability, or rankings against unseen candidate pools drawn from an actual labor market.
- nDCG@2 and paired preference characterize just two aligned résumés per job. They do not independently validate the app’s résumé-to-many-jobs direction. The uncertainty intervals are conditional on this synthetic test and one fixed preprocessing and model configuration.
- Future work could test length-matched negatives, separate occupational groups, or real multi-job relevance data. It could compare score pooling strategies, profile inference latency for a single query, and check performance with a compact domain-appropriate encoder.

## 8. Figures and reproducibility

| Figure | Proposed caption | File |
| --- | --- | --- |
| 1 | Source text lengths after normalization, by role | figures/figure_01_document_lengths.png |
| 2 | Literal document mentions of selected technical terms in RJDB | figures/figure_02_skill_mentions.png |
| 3 | Held-out paired preference with 95% intervals and ROC-AUC | figures/figure_03_model_comparison.png |
| 4 | Binary confusion matrices with validation-selected cutoffs and the fixed random cutoff | figures/figure_04_confusion_matrices.png |
| 5 | Data preparation, scoring, evaluation, and Streamlit flow | figures/figure_05_architecture.png |
| 6 | Distribution of raw scores by binary test label | figures/figure_06_score_distributions.png |

From the repository’s workspace root, install the Windows x64 Python 3.14 requirements. Run:

~~~powershell
.\.venv\Scripts\python.exe -m src.download_rjdb
.\.venv\Scripts\python.exe -m src.experiment
.\.venv\Scripts\python.exe -m src.rjdb_error_analysis
.\.venv\Scripts\python.exe -m src.rjdb_final_audit
.\.venv\Scripts\python.exe -m src.rjdb_figures
.\.venv\Scripts\python.exe -m src.rjdb_notebook
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
~~~

The first experiment run may download the pinned public sentence model. The notebook reads saved experiment artifacts and can re-execute without refitting. Use the model comparison, confusion matrices, and paired predictions for tables and error analysis. The Git-tracked predictions contain triplet identifiers and scores. Model downloads, trained artifacts, and raw data stay in ignored local directories.

The final comparison, three length strata, and machine-readable validation checks are in `results/rjdb_final_comparison.csv`, `results/rjdb_length_strata.csv`, and `results/rjdb_final_audit.json`. In a local browser, empty submission displayed a validation message, and both Keyword and logistic regression ranked a sample Python analyst job ahead of a pastry chef job for a synthetic Python résumé. The formal PDF and final AI declaration remain later submission tasks.

## References

1. Pezeshkpour, P., Iso, H., Lake, T., Bhutani, N., & Hruschka, E. (2023). *Distilling large language models using skill-occupation graph context for HR-related tasks*. arXiv. [DOI](https://doi.org/10.48550/arXiv.2311.06383)
2. Megagon Labs. (2025, January 22). *Resume-Job Description Benchmark* [Data set, commit 5a8e706]. GitHub. [Pinned repository](https://github.com/megagonlabs/rjdb/tree/5a8e7069f7dfc1f26ded969340ab4a1648fb0c7f)
3. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. [DOI](https://doi.org/10.1016/0306-4573(88)90021-0)
4. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of EMNLP-IJCNLP* (pp. 3982–3992). Association for Computational Linguistics. [ACL Anthology](https://aclanthology.org/D19-1410/)
5. Sentence Transformers. (n.d.). *all-MiniLM-L6-v2* [Model card]. Hugging Face. [Model and revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
6. Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems, 20*(4), 422–446. [DOI](https://doi.org/10.1145/582415.582418)
