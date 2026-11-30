# AI Usage Disclosure

**AI Tools Used:** ChatGPT and Codex (OpenAI)

## 1. Debugging the Streamlit Application

**Prompt**

> There are a lot of errors in this code. Can you help me fix it?

**Output**

ChatGPT identified an incorrect pandas import, suggested changing `import pandas as p` to `import pandas as pd`, removed unnecessary semicolons, and suggested improvements to error handling and model loading.

## 2. Debugging Unit Tests

**Prompt**

> There are errors in lines 43 and 26, and there are a lot of bugs in this code. Help me fix it.

**Output**

ChatGPT identified an incorrect confusion matrix assertion and suggested correcting it to `[[2, 0], [0, 2]]`. It also suggested correcting conditional logic in the duplicate detection tests and running the unit tests to check for remaining errors.

## 3. Expanding the reproducible RJDB notebook

**Request**

Expand the results-display notebook into a complete, executable walkthrough of the existing data science pipeline. Keep the RJDB data, seed, partitions, model settings, and evaluation protocol.

**Assistance**

Codex expanded the notebook and its generator to call the existing data loader, preprocessing, matching, training, and evaluation functions. It added plots, safe sample summaries, a fictional ranking demo, and a cell that checks the recomputed results against the saved benchmark. Codex executed the full notebook on CPU and verified that the split, metrics, cutoffs, and confusion matrices matched the saved benchmark. It also updated the README with instructions for rerunning the notebook.

## Declaration

ChatGPT and Codex were used during the project for environment setup, dataset selection, code development, debugging, checking experimental outputs, and preparing project documentation and the final report. The experimental results were obtained by executing the models on the selected dataset.
