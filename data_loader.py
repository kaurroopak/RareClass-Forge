import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_dataset(df, text_col, label_col, random_state=42):
    if text_col == label_col:
        raise ValueError("Text and label columns must be different.")
    if text_col not in df or label_col not in df:
        raise ValueError("Selected columns are not present.")
    data = df[[text_col, label_col]].copy()
    data.columns = ["text", "label"]
    data["text"] = data["text"].fillna("").astype(str).str.strip()
    data["label"] = data["label"].fillna("").astype(str).str.strip()
    data = data[(data.text != "") & (data.label != "")]
    data = data.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    if data["label"].nunique() < 2:
        raise ValueError("At least two distinct labels are required.")
    counts = data["label"].value_counts()
    # Stratification needs at least two examples per class for the first split.
    if counts.min() < 3:
        raise ValueError("Each label needs at least 3 examples for a stratified train/validation/test split. Add examples or merge extremely small classes.")
    train_and_val, test = train_test_split(data, test_size=0.20, random_state=random_state, stratify=data["label"])
    train, val = train_test_split(train_and_val, test_size=0.25, random_state=random_state, stratify=train_and_val["label"])
    train = train.assign(source="original")
    val = val.assign(source="original")
    test = test.assign(source="original")
    return {"train": train.reset_index(drop=True), "validation": val.reset_index(drop=True), "test": test.reset_index(drop=True)}
