"""Repeated controlled-imbalance experiments for Banking77."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils import resample

from banking77 import (load_banking77, split_official_train, make_controlled_imbalance,
                       official_test_subset, validate_intent_groups)
from semantic_filter import CentroidSemanticFilter


def make_classifier(class_weight=None, seed=42):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                  max_features=50000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1500, class_weight=class_weight,
                                   random_state=seed))
    ])


def random_oversample(train_df, seed=42):
    """Replicate minority rows to the largest class count; training data only."""
    max_count = int(train_df.label.value_counts().max())
    pieces = []
    for label, group in train_df.groupby("label"):
        if len(group) < max_count:
            group = resample(group, replace=True, n_samples=max_count,
                             random_state=seed)
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True).sample(
        frac=1, random_state=seed
    ).reset_index(drop=True)


def score_model(train_df, test_df, experiment, seed, minority_intents):
    model = make_classifier(seed=seed)
    model.fit(train_df.text.astype(str), train_df.label.astype(str))
    pred = model.predict(test_df.text.astype(str))
    minority = list(minority_intents)
    per_class = classification_report(
        test_df.label.astype(str), pred, output_dict=True, zero_division=0
    )
    minority_f1 = [per_class[label]["f1-score"] for label in minority]
    return {
        "seed": seed, "experiment": experiment,
        "accuracy": accuracy_score(test_df.label, pred),
        "macro_f1": f1_score(test_df.label, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(test_df.label, pred, average="weighted", zero_division=0),
        "minority_macro_f1": float(np.mean(minority_f1)) if minority_f1 else 0.0
    }, per_class


def run_experiments(train_df, test_df, selected_intents, majority_intents,
                    minority_intents, seeds=(17, 42, 73),
                    minority_examples=15, ratios=(0.5, 1.0, 2.0),
                    generator_factory=None, semantic_filter_factory=None,
                    output_dir="outputs/banking77"):
    validate_intent_groups(selected_intents, majority_intents, minority_intents)
    test = official_test_subset(test_df, selected_intents)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows, per_class_rows, review_frames = [], [], []

    for seed in seeds:
        train_real, validation = split_official_train(train_df, selected_intents, seed=seed)
        imbalanced = make_controlled_imbalance(
            train_real, majority_intents, minority_intents,
            minority_examples=minority_examples, seed=seed
        )

        # A: original imbalanced training.
        metrics, details = score_model(imbalanced, test, "A_original_imbalanced", seed, minority_intents)
        all_rows.append(metrics)
        for label, values in details.items():
            if isinstance(values, dict) and "f1-score" in values:
                per_class_rows.append({"seed": seed, "experiment": "A_original_imbalanced",
                                       "label": label, **values})

        # B: class-weighted logistic regression.
        model = make_classifier(class_weight="balanced", seed=seed)
        model.fit(imbalanced.text.astype(str), imbalanced.label.astype(str))
        pred = model.predict(test.text.astype(str))
        details_b = classification_report(test.label, pred, output_dict=True, zero_division=0)
        all_rows.append({
            "seed": seed, "experiment": "B_class_weighted",
            "accuracy": accuracy_score(test.label, pred),
            "macro_f1": f1_score(test.label, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(test.label, pred, average="weighted", zero_division=0),
            "minority_macro_f1": float(np.mean([details_b[x]["f1-score"] for x in minority_intents]))
        })
        for label, values in details_b.items():
            if isinstance(values, dict) and "f1-score" in values:
                per_class_rows.append({"seed": seed, "experiment": "B_class_weighted",
                                       "label": label, **values})

        # C: random oversampling baseline.
        oversampled = random_oversample(imbalanced, seed)
        metrics, details = score_model(oversampled, test, "C_random_oversampling", seed, minority_intents)
        all_rows.append(metrics)
        for label, values in details.items():
            if isinstance(values, dict) and "f1-score" in values:
                per_class_rows.append({"seed": seed, "experiment": "C_random_oversampling",
                                       "label": label, **values})

        # Generate model-only candidates for each requested minority ratio.
        if generator_factory is not None:
            generator = generator_factory(seed)
            if hasattr(generator, "use_fallback"):
                generator.use_fallback = False
            for ratio in ratios:
                synthetic_frames = []
                for label in minority_intents:
                    target = max(1, int(round(minority_examples * ratio)))
                    one = generator.generate_for_classes(
                        imbalanced, [label], target
                    )
                    if not one.empty:
                        one = one[one.source.astype(str) != "template_fallback"]
                    synthetic_frames.append(one)
                synthetic = pd.concat(synthetic_frames, ignore_index=True) if synthetic_frames else pd.DataFrame(columns=["text","label","source"])

                if semantic_filter_factory is not None and not synthetic.empty:
                    semantic_filter = semantic_filter_factory()
                    semantic_filter.fit(imbalanced)
                    accepted, rejected, audit = semantic_filter.filter(synthetic)
                    review_frames.append(audit.assign(seed=seed, ratio=ratio))
                else:
                    accepted = synthetic

                augmented = pd.concat([imbalanced, accepted[["text","label"]]], ignore_index=True)
                augmented["source"] = ["original"] * len(imbalanced) + ["synthetic"] * len(accepted)
                exp_name = f"D_llm_augmentation_{int(ratio*100)}pct"
                metrics, details = score_model(augmented, test, exp_name, seed, minority_intents)
                metrics["requested_synthetic"] = int(round(minority_examples * ratio)) * len(minority_intents)
                metrics["accepted_synthetic"] = len(accepted)
                all_rows.append(metrics)
                for label, values in details.items():
                    if isinstance(values, dict) and "f1-score" in values:
                        per_class_rows.append({"seed": seed, "experiment": exp_name,
                                               "label": label, **values})

        # Keep validation partition available for auditing; not used to fit/test.
        validation.assign(seed=seed).to_csv(out / f"validation_seed_{seed}.csv", index=False)
        imbalanced.assign(seed=seed).to_csv(out / f"imbalanced_train_seed_{seed}.csv", index=False)

    runs = pd.DataFrame(all_rows)
    per_class = pd.DataFrame(per_class_rows)
    runs.to_csv(out / "run_metrics.csv", index=False)
    per_class.to_csv(out / "per_class_metrics.csv", index=False)
    if review_frames:
        review = pd.concat(review_frames, ignore_index=True)
        review.to_csv(out / "synthetic_semantic_audit.csv", index=False)
        # Fixed-size stratified manual-review sample, if enough rows exist.
        sample_n = min(50, len(review))
        review.sample(n=sample_n, random_state=42).to_csv(
            out / "manual_review_sample.csv", index=False
        )

    numeric = [c for c in ["accuracy", "macro_f1", "weighted_f1", "minority_macro_f1",
                           "accepted_synthetic"] if c in runs.columns]
    summary = runs.groupby("experiment")[numeric].agg(["mean", "std"]).round(4)
    summary.to_csv(out / "mean_std_summary.csv")
    return runs, summary, per_class


def run_generation_pilot(train_df, selected_intents, minority_intents,
                         generator, examples_per_class=10,
                         output_path="outputs/banking77/generation_pilot.csv"):
    """Generate model-only samples for two minority intents and export for review."""
    pilot_labels = list(minority_intents[:2])
    frames = []
    for label in pilot_labels:
        generated = generator.generate_for_classes(train_df, [label], examples_per_class)
        if not generated.empty:
            frames.append(generated)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["text","label","source"])
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", default=None, help="Folder containing official train.csv and test.csv")
    parser.add_argument("--pilot", action="store_true", help="Run 20-example generation pilot for first two minority labels")
    parser.add_argument("--minority-examples", type=int, default=15)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    args = parser.parse_args()
    print("Import run_experiments() from this module and pass your chosen 10 intents "
          "and 5+5 group assignment. This CLI intentionally does not guess intent labels.")
