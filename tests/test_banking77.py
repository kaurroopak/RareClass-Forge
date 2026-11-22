import pandas as pd
import pytest
from banking77 import split_official_train, make_controlled_imbalance, validate_intent_groups
from experiment_runner import random_oversample

LABELS = [f"intent_{i}" for i in range(10)]
MAJ = LABELS[:5]
MIN = LABELS[5:]

def standin():
    rows = []
    for label in LABELS:
        for i in range(30):
            rows.append({"text": f"Example message {i} for {label}", "label": label})
    return pd.DataFrame(rows)

def test_validation_carved_before_imbalance():
    train_real, val = split_official_train(standin(), LABELS, seed=7)
    assert len(val) > 0
    assert set(train_real.label) == set(val.label) == set(LABELS)
    imbalanced = make_controlled_imbalance(train_real, MAJ, MIN, 10, seed=7)
    counts = imbalanced.label.value_counts()
    assert all(counts[x] == 10 for x in MIN)
    assert all(counts[x] == train_real.label.value_counts()[x] for x in MAJ)

def test_group_validation():
    validate_intent_groups(LABELS, MAJ, MIN)
    with pytest.raises(ValueError):
        validate_intent_groups(LABELS[:9], MAJ, MIN)

def test_random_oversampling_balances():
    train = make_controlled_imbalance(
        split_official_train(standin(), LABELS, seed=4)[0], MAJ, MIN, 5, seed=4
    )
    over = random_oversample(train, seed=4)
    counts = over.label.value_counts()
    assert counts.min() == counts.max()
