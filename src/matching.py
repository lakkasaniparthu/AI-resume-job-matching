"""Text similarity methods shared by the experiment and the Streamlit app."""

import os
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rjdb import ROOT, SEED, clean_text


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHUNK_TOKENS = 220
TOKEN_OVERLAP = 30
BATCH_SIZE = 32
CPU_THREADS = 4
METHODS = ("Keyword", "TF-IDF", "Sentence-BERT", "Logistic regression")
ARTIFACT = ROOT / "models/rjdb_matchers.joblib"
TOKEN = re.compile(r"(?<!\w)\.[a-z][\w]*|[a-z0-9]+(?:\+\+|#|(?:[.-][a-z0-9]+)*)", re.I)


def tokens(text):
    return TOKEN.findall(text.casefold())


def terms(text):
    # Preserve technical names with punctuation and the single-letter language R.
    return [token for token in tokens(text)
            if token not in ENGLISH_STOP_WORDS and (len(token) > 1 or token in {"r", "c"})]


def keyword_scores(resumes, jobs):
    sets = {text: set(terms(text)) for text in dict.fromkeys([*resumes, *jobs])}
    scores = []
    for resume, job in zip(resumes, jobs, strict=True):
        left, right = sets[resume], sets[job]
        union = left | right
        scores.append(len(left & right) / len(union) if union else 0.0)
    return np.asarray(scores, dtype=float)


def fit_tfidf(documents):
    vectorizer = TfidfVectorizer(
        tokenizer=terms, token_pattern=None, lowercase=False, ngram_range=(1, 2),
        sublinear_tf=True, min_df=1, norm="l2",
    )
    return vectorizer.fit(list(dict.fromkeys(documents)))


def tfidf_scores(vectorizer, resumes, jobs):
    left, right = vectorizer.transform(resumes), vectorizer.transform(jobs)
    return np.asarray(left.multiply(right).sum(axis=1)).ravel()


def text_chunks(tokenizer, text, window=CHUNK_TOKENS, overlap=TOKEN_OVERLAP):
    ids = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    if len(ids) <= window:
        return [text]
    parts = []
    for start in range(0, len(ids), window - overlap):
        end = min(start + window, len(ids))
        parts.append(tokenizer.decode(ids[start:end], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False))
        if end == len(ids):
            break
    return parts


class SemanticMatcher:
    def __init__(self):
        os.environ.setdefault("HF_HOME", str(ROOT / "work/huggingface"))
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(CPU_THREADS)
        self.model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device="cpu")
        self.window = min(CHUNK_TOKENS, self.model.max_seq_length - 16)

    def scores(self, resumes, jobs, show_progress=False):
        documents = list(dict.fromkeys([*resumes, *jobs]))
        owners = {text: i for i, text in enumerate(documents)}
        segments = [text_chunks(self.model.tokenizer, text, self.window) for text in documents]
        distinct = list(dict.fromkeys(chunk for chunks in segments for chunk in chunks))
        encoded = self.model.encode(distinct, batch_size=BATCH_SIZE,
                                    normalize_embeddings=True, show_progress_bar=show_progress)
        segment_ids = {text: i for i, text in enumerate(distinct)}
        vectors = np.vstack([encoded[[segment_ids[part] for part in parts]].mean(axis=0)
                             for parts in segments])
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        left = vectors[[owners[text] for text in resumes]]
        right = vectors[[owners[text] for text in jobs]]
        return np.einsum("ij,ij->i", left, right).clip(-1.0, 1.0)

    def chunk_counts(self, documents):
        tokenizer = self.model.tokenizer
        return [len(text_chunks(tokenizer, doc, self.window)) for doc in documents]


def fit_logistic(features, labels):
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=SEED))
    return estimator.fit(features, labels)


def rank_jobs(resume, jobs, method, vectorizer=None, semantic=None, logistic=None):
    """Score user-entered jobs with the same functions used for RJDB pairs."""
    resume = clean_text(resume)
    cleaned_jobs = [clean_text(text) for text in jobs]
    if not resume or not cleaned_jobs or any(not text for text in cleaned_jobs):
        raise ValueError("Enter a résumé and at least one non-empty job description.")
    resumes = [resume] * len(cleaned_jobs)
    if method == METHODS[0]:
        return keyword_scores(resumes, cleaned_jobs)
    if method == METHODS[1]:
        return tfidf_scores(vectorizer, resumes, cleaned_jobs)
    if method == METHODS[2]:
        return semantic.scores(resumes, cleaned_jobs)
    if method == METHODS[3]:
        features = np.column_stack([keyword_scores(resumes, cleaned_jobs),
                                    tfidf_scores(vectorizer, resumes, cleaned_jobs),
                                    semantic.scores(resumes, cleaned_jobs)])
        return logistic.predict_proba(features)[:, 1]
    raise ValueError(f"Unknown ranking method: {method}")
