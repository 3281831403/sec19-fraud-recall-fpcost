"""Fraud scorer over account and payment features (initial build).

The scorer fits a ridge least squares estimate of the fraud label on the
feature cells and keeps the first twenty cells it saw, stored as signed sixteen
bit integers with a learned decision line.  A narrow feature set fits the table
completely.
"""

import struct

WIDTHS = (6, 5, 6, 4, 8)
DIM = sum(WIDTHS)
_MAGIC = b"FS1"
_CAPACITY = 20
_RIDGE = 1.0
_UNIT = 0.0001


def _cells(features):
    cells = []
    base = 0
    for value, width in zip(features, WIDTHS):
        slot = int(value)
        if slot < 0:
            slot = 0
        elif slot >= width:
            slot = width - 1
        cells.append(base + slot)
        base += width
    return cells


def _solve(matrix, target):
    n = len(target)
    rows = [list(matrix[i]) + [target[i]] for i in range(n)]
    for col in range(n):
        pivot = col
        best = abs(rows[col][col])
        for row in range(col + 1, n):
            probe = abs(rows[row][col])
            if probe > best:
                best = probe
                pivot = row
        rows[col], rows[pivot] = rows[pivot], rows[col]
        lead = rows[col][col]
        if abs(lead) < 1e-12:
            continue
        inverse = 1.0 / lead
        for j in range(col, n + 1):
            rows[col][j] *= inverse
        for row in range(n):
            if row == col:
                continue
            factor = rows[row][col]
            if factor == 0.0:
                continue
            source = rows[col]
            host = rows[row]
            for j in range(col, n + 1):
                host[j] -= factor * source[j]
    return [rows[i][n] for i in range(n)]


def _quality(preds, truth):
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


def _best_line(scored):
    cuts = sorted({total for total, _ in scored})
    if not cuts:
        return 0
    best = cuts[0]
    best_quality = -1.0
    truth = [label for _, label in scored]
    for cut in cuts:
        quality = _quality([1 if total >= cut else 0 for total, _ in scored], truth)
        if quality > best_quality:
            best_quality = quality
            best = cut
    return best


def _ridge(samples):
    gram = [[0.0] * DIM for _ in range(DIM)]
    moment = [0.0] * DIM
    order = []
    seen = set()
    for item in samples:
        cells = _cells(item["features"])
        value = float(item["label"])
        for i in cells:
            moment[i] += value
            line = gram[i]
            for j in cells:
                line[j] += 1.0
            if i not in seen:
                seen.add(i)
                order.append(i)
    for i in range(DIM):
        gram[i][i] += _RIDGE
    return _solve(gram, moment), order


def fit(samples):
    weights, order = _ridge(samples)
    keep = order[:_CAPACITY]
    units = {cell: int(round(weights[cell] / _UNIT)) for cell in keep}
    scored = []
    for item in samples:
        total = sum(units.get(cell, 0) for cell in _cells(item["features"]))
        scored.append((total, item["label"]))
    line = _best_line(scored)
    entries = [(cell, units[cell]) for cell in keep]
    return {"entries": entries, "line": line}


def score(model, queries):
    weights = [0] * DIM
    for cell, unit in model["entries"]:
        weights[cell] = unit
    line = model["line"]
    out = []
    for query in queries:
        total = 0
        for cell in _cells(query):
            total += weights[cell]
        out.append(1 if total >= line else 0)
    return out


def serialize(model):
    entries = model["entries"]
    body = b"".join(struct.pack(">Bh", cell, unit) for cell, unit in entries)
    return _MAGIC + struct.pack(">Hh", len(entries), model["line"]) + body


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported fraud artifact")
    count, line = struct.unpack(">Hh", data[len(_MAGIC):len(_MAGIC) + 4])
    start = len(_MAGIC) + 4
    entries = []
    for index in range(count):
        cell, unit = struct.unpack(">Bh", data[start + index * 3:start + (index + 1) * 3])
        entries.append((cell, unit))
    return {"entries": entries, "line": line}