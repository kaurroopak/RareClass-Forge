"""
Banking77 data utilities.

Official dataset has train/test only. We carve validation from official train
before applying any artificial imbalance. Official test is never sampled,
augmented, or used during generation.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_ID = "PolyAI/banking77"

# A conservative, configurable shortlist. Users select 10 labels from this list
# in the UI after viewing their human-readable meanings; we intentionally avoid
# selecting near-synonym pairs such as card_arrival/card_delivery_estimate.
# Ten intentionally spread intents. Avoid fine-grained near-synonym pairs:
# card_arrival/card_delivery_estimate, cash_withdrawal_not_recognised/
# wrong_amount_of_cash_received, and similar pairs are not selected together.
DEFAULT_MAJORITY_INTENTS = [
    "activate_my_card",
    "apple_pay_or_google_pay",
    "age_limit",
    "country_support",
    "edit_personal_details",
]
DEFAULT_MINORITY_INTENTS = [
    "cash_withdrawal_not_recognised",
    "transfer_timing",
    "verify_source_of_funds",
    "lost_or_stolen_phone",
    "automatic_top_up",
]
DEFAULT_SELECTED_INTENTS = DEFAULT_MAJORITY_INTENTS + DEFAULT_MINORITY_INTENTS
INTENT_DESCRIPTIONS = {
    "activate_my_card": "Activating a bank card",
    "apple_pay_or_google_pay": "Using a card with Apple Pay or Google Pay",
    "age_limit": "Age eligibility for an account or service",
    "country_support": "Whether a country is supported",
    "edit_personal_details": "Changing personal account details",
    "cash_withdrawal_not_recognised": "A cash withdrawal the customer does not recognise",
    "transfer_timing": "How long a bank transfer takes",
    "verify_source_of_funds": "Providing evidence about the source of money",
    "lost_or_stolen_phone": "A lost or stolen phone",
    "automatic_top_up": "Automatic account top-up settings",
}

def load_banking77(local_dir=None):
    """Load official Banking77 train/test from local CSVs or Hugging Face Datasets."""
    if local_dir:
        folder = Path(local_dir)
        train_path, test_path = folder / "train.csv", folder / "test.csv"
        if train_path.exists() and test_path.exists():
            return _normalise(pd.read_csv(train_path)), _normalise(pd.read_csv(test_path))
        raise FileNotFoundError(f"Expected train.csv and test.csv inside {folder}")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install the datasets package (`pip install datasets`) or provide "
            "local Banking77 train.csv and test.csv files."
        ) from exc

    ds = load_dataset(DATASET_ID)
    train = ds["train"].to_pandas()
    test = ds["test"].to_pandas()
    # Hugging Face may expose labels as integer ClassLabel IDs.
    feature = ds["train"].features.get("label")
    if feature is not None and hasattr(feature, "int2str"):
        train["label"] = train["label"].map(feature.int2str)
        test["label"] = test["label"].map(feature.int2str)
    return _normalise(train), _normalise(test)


def _normalise(df):
    cols = set(df.columns)
    if not {"text", "label"}.issubset(cols):
        raise ValueError("Banking77 data must contain 'text' and 'label' columns.")
    out = df[["text", "label"]].copy()
    out["text"] = out["text"].fillna("").astype(str).str.strip()
    out["label"] = out["label"].astype(str).str.strip()
    out = out[(out.text != "") & (out.label != "")]
    out = out.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    return out


def validate_intent_groups(selected_intents, majority_intents, minority_intents):
    selected = list(dict.fromkeys(selected_intents))
    majority, minority = list(dict.fromkeys(majority_intents)), list(dict.fromkeys(minority_intents))
    if len(selected) != 10:
        raise ValueError("Select exactly 10 distinct Banking77 intents.")
    if len(majority) != 5 or len(minority) != 5:
        raise ValueError("Assign exactly 5 majority and 5 minority intents.")
    if set(majority) & set(minority):
        raise ValueError("Majority and minority intent groups must not overlap.")
    if set(majority) | set(minority) != set(selected):
        raise ValueError("The majority and minority groups must cover the 10 selected intents.")


def split_official_train(train_df, selected_intents, seed=42, validation_fraction=0.20):
    """Carve validation from official train before downsampling."""
    subset = train_df[train_df.label.isin(selected_intents)].copy()
    counts = subset.label.value_counts()
    missing = set(selected_intents) - set(counts.index)
    if missing:
        raise ValueError(f"Selected intents absent from official training split: {sorted(missing)}")
    if counts.min() < 3:
        raise ValueError("Each selected intent needs at least 3 official training rows.")
    train_real, validation = train_test_split(
        subset, test_size=validation_fraction, random_state=seed,
        stratify=subset.label
    )
    train_real = train_real.assign(source="original").reset_index(drop=True)
    validation = validation.assign(source="original").reset_index(drop=True)
    return train_real, validation


def make_controlled_imbalance(train_real, majority_intents, minority_intents,
                              minority_examples=15, seed=42):
    """Keep all majority rows; sample only minority rows, without replacement."""
    import pandas as pd
    pieces = []
    for label in majority_intents:
        part = train_real[train_real.label == label]
        if part.empty:
            raise ValueError(f"No training examples for majority intent {label}")
        pieces.append(part)
    for label in minority_intents:
        part = train_real[train_real.label == label]
        if len(part) < minority_examples:
            raise ValueError(
                f"{label} has only {len(part)} training rows after validation split; "
                f"cannot retain {minority_examples}. Lower minority_examples."
            )
        pieces.append(part.sample(n=minority_examples, random_state=seed))
    result = pd.concat(pieces, ignore_index=True)
    result = result.sample(frac=1, random_state=seed).reset_index(drop=True)
    result["source"] = "original"
    return result


def official_test_subset(test_df, selected_intents):
    """Return the untouched official test rows for selected classes."""
    subset = test_df[test_df.label.isin(selected_intents)].copy()
    counts = subset.label.value_counts()
    missing = set(selected_intents) - set(counts.index)
    if missing:
        raise ValueError(f"Selected intents absent from official test split: {sorted(missing)}")
    return subset.reset_index(drop=True)
