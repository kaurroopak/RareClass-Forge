import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

def _fit_and_score(train_df, test_df, name):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=30000, min_df=1, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight=None))
    ])
    model.fit(train_df.text.astype(str), train_df.label.astype(str))
    predictions = model.predict(test_df.text.astype(str))
    metrics = {
        "experiment": name,
        "accuracy": round(accuracy_score(test_df.label, predictions), 4),
        "macro_f1": round(f1_score(test_df.label, predictions, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(test_df.label, predictions, average="weighted", zero_division=0), 4)
    }
    details = classification_report(test_df.label, predictions, output_dict=True, zero_division=0)
    return metrics, pd.DataFrame(details).transpose().reset_index(names="class")

def compare_models(original_train, augmented_train, test_df):
    base, base_details = _fit_and_score(original_train, test_df, "Original training data")
    aug, aug_details = _fit_and_score(augmented_train, test_df, "Augmented training data")
    return pd.DataFrame([base, aug]), {"baseline": base_details, "augmented": aug_details}
