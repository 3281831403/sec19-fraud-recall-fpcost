"""Public acceptance tests for sec19-fraud-recall-fpcost.

Every test builds a deterministic transaction stream, fits the risk table,
serializes it, restores it and flags unseen transactions through the restored
copy.  Each test asserts the recall net of false positive cost floor and the
serialized size ceiling together.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fraudscore as mod

QUALITY_MIN = 0.80
SIZE_MAX = 150

WIDTHS = (6, 5, 6, 4, 8)
TRUE = (
    (-1.5, -1.0, -0.5, 0.0, 1.5, 3.5),
    (-1.4, -0.8, 0.0, 2.0, 3.6),
    (-1.6, -0.9, 0.2, 2.2, 3.4, 4.0),
    (-1.2, 0.0, 2.4, 3.8),
    (-1.3, -0.7, 0.0, 1.2, 2.6, 3.2, 4.2, 5.0),
)


def make_workload(seed, rows=600, query=240, flip=0.0, line=8.1):
    rnd = random.Random(seed)

    def make_row():
        return [rnd.randrange(width) for width in WIDTHS]

    def label(row):
        score = sum(TRUE[index][value] for index, value in enumerate(row))
        answer = 1 if score >= line else 0
        if rnd.random() < flip:
            answer = 1 - answer
        return answer

    samples = []
    for _ in range(rows):
        row = make_row()
        samples.append({"features": row, "label": label(row)})
    queries = []
    truth = []
    for _ in range(query):
        row = make_row()
        queries.append(row)
        truth.append(label(row))
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    tp = fp = tn = fn = 0
    for guess, wanted in zip(preds, truth):
        if wanted and guess:
            tp += 1
        elif wanted:
            fn += 1
        elif guess:
            fp += 1
        else:
            tn += 1
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return max(0.0, min(1.0, recall - 0.5 * fpr))


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every transaction"
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"recall net of false positive cost {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_fraud_scorer():
    assert_balanced(6301)


def test_second_seed():
    assert_balanced(6305)


def test_third_seed():
    assert_balanced(6310)


def test_deterministic_roundtrip():
    workload = make_workload(6312)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored scorer must decide identically"
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"recall net of false positive cost {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_fourth_seed():
    assert_balanced(6313)