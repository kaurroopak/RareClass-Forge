import pandas as pd

def build_augmented_training_data(train_df, accepted_synthetic, max_per_label=None):
    original = train_df[["text", "label"]].copy()
    original["source"] = "original"
    synthetic = accepted_synthetic[["text", "label"]].copy() if not accepted_synthetic.empty else pd.DataFrame(columns=["text","label"])
    synthetic["source"] = "synthetic"
    if max_per_label is not None and not synthetic.empty:
        synthetic = synthetic.groupby("label", group_keys=False).head(max_per_label)
    combined = pd.concat([original, synthetic], ignore_index=True)
    return combined.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
