import pandas as pd

def class_summary(df):
    counts = df["label"].value_counts().rename_axis("label").reset_index(name="count")
    counts["share_percent"] = (counts["count"] / max(1, len(df)) * 100).round(2)
    counts["imbalance_ratio"] = (counts["count"].max() / counts["count"]).round(2)
    return counts.sort_values("count").reset_index(drop=True)

def identify_rare_classes(df, min_count=20):
    counts = df["label"].value_counts()
    return counts[counts < min_count].index.tolist()
