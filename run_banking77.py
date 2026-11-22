"""
Banking77 experiment launcher.

First run: downloads the official dataset and prints split/label information.
Second run: performs the 20-example quality pilot.
After manually reviewing the pilot CSV, set RUN_FULL_EXPERIMENTS=True.
"""
from banking77 import (
    load_banking77, split_official_train, make_controlled_imbalance,
    DEFAULT_SELECTED_INTENTS, DEFAULT_MAJORITY_INTENTS, DEFAULT_MINORITY_INTENTS
)
from experiment_runner import run_generation_pilot, run_experiments
from generator import SyntheticGenerator
from semantic_filter import CentroidSemanticFilter

SELECTED_INTENTS = DEFAULT_SELECTED_INTENTS
MAJORITY_INTENTS = DEFAULT_MAJORITY_INTENTS
MINORITY_INTENTS = DEFAULT_MINORITY_INTENTS
RUN_FULL_EXPERIMENTS = False  # Change to True only after inspecting the pilot.
BANKING77_LOCAL_DIR = None  # Or set to "data/banking77" for local train.csv/test.csv.

if __name__ == "__main__":
    train, test = load_banking77(local_dir=BANKING77_LOCAL_DIR)
    print(f"Loaded Banking77: {len(train)} official train rows, {len(test)} official test rows")
    print(f"Selected 10 intents: {SELECTED_INTENTS}")
    train_real, validation = split_official_train(train, SELECTED_INTENTS, seed=42)
    imbalanced = make_controlled_imbalance(
        train_real, MAJORITY_INTENTS, MINORITY_INTENTS,
        minority_examples=15, seed=42
    )
    print("\\nTrain distribution after validation carve-out and artificial imbalance:")
    print(imbalanced.label.value_counts().to_string())
    print(f"\\nValidation rows (from official train, before imbalance): {len(validation)}")
    print(f"Untouched official test rows for selected intents: {len(test[test.label.isin(SELECTED_INTENTS)])}")

    # Pilot: 10 examples x 2 minority classes = up to 20 model-only samples.
    generator = SyntheticGenerator(use_fallback=False, seed=42)
    pilot = run_generation_pilot(
        imbalanced, SELECTED_INTENTS, MINORITY_INTENTS,
        generator, examples_per_class=10
    )
    print(f"\\nPilot generated {len(pilot)} rows.")
    print("Review outputs/banking77/generation_pilot.csv before continuing.")

    if RUN_FULL_EXPERIMENTS:
        runs, summary, per_class = run_experiments(
            train, test, SELECTED_INTENTS, MAJORITY_INTENTS, MINORITY_INTENTS,
            seeds=[17, 42, 73, 101, 202],
            minority_examples=15,
            ratios=[0.5, 1.0, 2.0],
            generator_factory=lambda seed: SyntheticGenerator(use_fallback=False, seed=seed),
            semantic_filter_factory=lambda: CentroidSemanticFilter()
        )
        print("\\nMean and standard deviation across seeds:")
        print(summary)
        print("\\nOutputs saved under outputs/banking77/")
    else:
        print("\\nFull experiments are paused until the pilot is manually reviewed.")
