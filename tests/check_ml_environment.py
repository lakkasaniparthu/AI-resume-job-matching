"""Exercise the installed CPU ML stack on small inputs unrelated to the benchmark."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
WORK.mkdir(exist_ok=True)
scratch_temp = WORK / "tmp"
scratch_temp.mkdir(exist_ok=True)
# Some libraries create temporary files during import.
os.environ["TEMP"] = str(scratch_temp)
os.environ["TMP"] = str(scratch_temp)
os.environ.setdefault("HF_HOME", str(WORK / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(WORK / "matplotlib"))
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from streamlit.testing.v1 import AppTest
import torch
from sentence_transformers import SentenceTransformer


def main():
    frame = pd.DataFrame({"text": ["python sql", "python programming", "organic chemistry"]})
    tfidf = TfidfVectorizer().fit_transform(frame["text"])
    similarities = cosine_similarity(tfidf[0], tfidf[1:])[0]
    assert similarities[0] > similarities[1]
    assert abs(spearmanr([1, 2, 3], [1, 2, 3]).statistic - 1) < 1e-10
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    figure.savefig(WORK / "library-check.png")
    plt.close(figure)
    app_path = WORK / "library_check_app.py"
    app_path.write_text(
        'import streamlit as st\nst.write(st.text_input("Test input"))\n',
        encoding="utf-8",
    )
    app = AppTest.from_file(str(app_path)).run()
    app.text_input[0].set_value("Streamlit test passed").run()
    assert not app.exception and app.markdown[0].value == "Streamlit test passed"
    assert torch.version.cuda is None
    torch.set_num_threads(2)
    assert torch.tensor([1.0, 2.0]).sum().item() == 3.0
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        device="cpu",
    )
    embeddings = model.encode(["I write software in Python.", "I study soil chemistry."],
                              normalize_embeddings=True, batch_size=2)
    assert str(model.device) == "cpu"
    assert embeddings.shape == (2, 384)
    assert np.isfinite(embeddings).all()
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
    print(f"Dependencies executed successfully, including PyTorch {torch.__version__} "
          "and two 384-dimensional CPU sentence embeddings.")


if __name__ == "__main__":
    main()
