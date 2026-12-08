"""Print the fraud quality and the artifact size of the current scorer build.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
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

PROFILES = {
    "small": dict(features=3, rows=300, query=120, line=4.5),
    "large": dict(features=5, rows=600, query=240, line=8.1),
}


def make_workload(seed, features, rows, query, line, flip=0.0):
    rnd = random.Random(seed)
    widths = WIDTHS[:features]

    def make_row():
        return [rnd.randrange(width) for width in widths]

    def label(row):
        score = sum(TRUE[index][value] for index, value in enumerate(row))
        return 1 if score >= line else 0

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


def run(scale):
    config = PROFILES[scale]
    workload = make_workload(2034, **config)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = mod.score(mod.deserialize(data), workload["queries"])
    tp = fp = tn = fn = 0
    for guess, wanted in zip(preds, workload["truth"]):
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
    quality = max(0.0, min(1.0, recall - 0.5 * fpr))
    print(f"scale={scale} features={config['features']} transactions={config['rows']}")
    print(f"quality={quality:.4f} (floor {QUALITY_MIN})")
    print(f"size={len(data)} bytes (ceiling {SIZE_MAX})")
    print("quality_ok=", quality >= QUALITY_MIN)
    print("size_ok=", len(data) <= SIZE_MAX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default="small")
    args = parser.parse_args()
    run(args.scale)


if __name__ == "__main__":
    main()