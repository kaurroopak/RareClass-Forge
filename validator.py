import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textfilters import norm, leakage_reason


def validate_synthetic(synthetic, train_df, val_df, test_df, similarity_threshold=0.92):
    accepted, rejected, report = [], [], []
    known = set(norm(x) for x in pd.concat([train_df.text, val_df.text, test_df.text]).astype(str))
    candidates = synthetic.copy().fillna("")
    train_texts = train_df["text"].astype(str).tolist()
    vec = None
    if train_texts:
        try:  # fit once instead of once per row
            all_texts = train_texts + candidates["text"].astype(str).tolist()
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(all_texts)
            train_m = vec.transform(train_texts)
        except ValueError:
            vec = None
    acc_texts = []
    for _, row in candidates.iterrows():
        text, label = str(row["text"]).strip(), str(row["label"]).strip()
        reason = ""
        if len(text.split()) < 2:
            reason = "too_short"
        elif not label:
            reason = "missing_label"
        elif norm(text) in known:
            reason = "exact_or_normalized_duplicate"
        elif leakage_reason(text, label) in ("instruction_leakage", "label_leakage", "repetitive", "non_text"):
            reason = leakage_reason(text, label)
        elif vec is not None:
            ref = train_m
            if acc_texts:
                from scipy.sparse import vstack
                ref = vstack([train_m, vec.transform(acc_texts)])
            if float(cosine_similarity(vec.transform([text]), ref).max()) >= similarity_threshold:
                reason = "near_duplicate"
        item = {"text": text, "label": label, "source": "synthetic"}
        if reason:
            rejected.append({**item, "reason": reason})
        else:
            accepted.append(item)
            known.add(norm(text))
            acc_texts.append(text)
        report.append({"text": text, "label": label, "status": "rejected" if reason else "accepted",
                       "reason": reason or "passed_heuristic_checks"})
    return (pd.DataFrame(accepted, columns=["text", "label", "source"]),
            pd.DataFrame(rejected, columns=["text", "label", "source", "reason"]),
            pd.DataFrame(report))
