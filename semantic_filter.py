"""Embedding-centroid filter for generated Banking77 utterances."""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class CentroidSemanticFilter:
    """
    Keeps a generated sentence only when its embedding is sufficiently close
    to its assigned class centroid and is closer to that centroid than to
    competing selected-class centroids.

    This is a screening heuristic, not a ground-truth label verifier.
    """
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2",
                 min_similarity=0.30, min_margin=0.02, model=None):
        self.model_name = model_name
        self.min_similarity = min_similarity
        self.min_margin = min_margin
        self.model = model
        self.centroids = {}
        self.labels = []

    def fit(self, real_train):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        labels = sorted(real_train.label.astype(str).unique())
        self.labels = labels
        for label in labels:
            texts = real_train.loc[real_train.label.astype(str) == label, "text"].astype(str).tolist()
            vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self.centroids[label] = np.mean(vectors, axis=0)
            self.centroids[label] /= max(np.linalg.norm(self.centroids[label]), 1e-12)
        return self

    def score_one(self, text, assigned_label):
        if assigned_label not in self.centroids:
            return False, 0.0, 0.0, "unknown_label"
        vector = self.model.encode([str(text)], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = {label: float(np.dot(vector, centroid)) for label, centroid in self.centroids.items()}
        assigned = scores[assigned_label]
        alternatives = [v for k, v in scores.items() if k != assigned_label]
        rival = max(alternatives) if alternatives else -1.0
        margin = assigned - rival
        if assigned < self.min_similarity:
            return False, assigned, margin, "below_class_centroid_threshold"
        if margin < self.min_margin:
            return False, assigned, margin, "ambiguous_between_class_centroids"
        return True, assigned, margin, "centroid_screen_passed"

    def filter(self, synthetic_df):
        kept, rejected, rows = [], [], []
        for _, row in synthetic_df.iterrows():
            text, label = str(row["text"]), str(row["label"])
            ok, score, margin, reason = self.score_one(text, label)
            record = {"text": text, "label": label, "source": row.get("source", "synthetic")}
            audit = {**record, "centroid_similarity": round(score, 4),
                     "centroid_margin": round(margin, 4),
                     "status": "accepted" if ok else "rejected", "reason": reason}
            rows.append(audit)
            (kept if ok else rejected).append(record if ok else {**record, "reason": reason})
        return (pd.DataFrame(kept, columns=["text","label","source"]),
                pd.DataFrame(rejected, columns=["text","label","source","reason"]),
                pd.DataFrame(rows))
