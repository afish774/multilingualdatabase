"""Find the most similar training examples for a question (any of the 4 languages)."""
import pandas as pd, numpy as np


class Retriever:
    def __init__(self, csv="zudio_multilingual_text_to_sql_dataset.csv", backend="tfidf", split="train"):
        df = pd.read_csv(csv)
        self.df = df[df.split == split].reset_index(drop=True)
        self.backend = backend
        q = self.df.question.tolist()
        if backend == "e5":  # multilingual embeddings (runs on CPU in ~2s, zero GPU heat)
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
            self.X = self.m.encode(["query: " + x for x in q], normalize_embeddings=True, show_progress_bar=False)
        else:  # offline fallback: character n-grams, works across scripts
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
            self.X = self.v.fit_transform(q)

    def search(self, question, k=6, language=None):
        if k == 0:
            return []
        if self.backend == "e5":
            s = self.X @ self.m.encode(["query: " + question], normalize_embeddings=True, show_progress_bar=False)[0]
        else:
            s = (self.X @ self.v.transform([question]).T).toarray().ravel()
        order = np.argsort(-s)
        out = []
        seen = set()
        for i in order:
            r = self.df.iloc[i]
            if r.intent_id in seen:
                continue  # one example per intent keeps the prompt diverse
            seen.add(r.intent_id)
            out.append((float(s[i]), r.question, r["query"]))
            if len(out) == k:
                break
        return out