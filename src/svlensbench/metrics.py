"""Small dependency-free metrics with explicit denominators."""

from collections import Counter, defaultdict
from itertools import groupby
from math import isfinite
from statistics import mean

GENOTYPES = ("0/0", "0/1", "1/1")
BINARY = ("review", "fusion", "expression", "cnv", "repeat")
TASKS = BINARY + ("genotype", "presence", "insertion")


def ratio(a, b):
    return a / b if b else None


def hard_label(task, value):
    if task == "genotype":
        value = value.replace("|", "/")
        return {"1/0": "0/1", "./.": "."}.get(value, value)
    return value


def classification(counts, classes):
    """Rows index the truth, columns the prediction. A dot means no call."""
    if not classes or "." in classes or len(set(classes)) != len(classes):
        raise ValueError("expected distinct class names, excluding '.'")
    if any(a not in classes or (b != "." and b not in classes)
           or not isinstance(n, int) or n < 0 for (a, b), n in counts.items()):
        raise ValueError("invalid label or count")
    n = sum(counts.values())
    if not n:
        raise ValueError("empty confusion matrix")
    tp = {c: counts.get((c, c), 0) for c in classes}
    support = {c: sum(v for (a, _), v in counts.items() if a == c) for c in classes}
    called = {c: sum(v for (_, b), v in counts.items() if b == c) for c in classes}
    no_call = n - sum(called.values())
    complete = all(support.values())
    results = {
        "accuracy": sum(tp.values()) / n,
        "no_call_rate": no_call / n,
        "macro_f1": mean(2 * tp[c] / (support[c] + called[c])
                         for c in classes) if complete else None,
        "balanced_accuracy": mean(tp[c] / support[c] for c in classes)
        if complete else None,
    }
    if tuple(classes) == GENOTYPES:
        ref = support["0/0"]
        false_alt = sum(counts.get(("0/0", c), 0) for c in GENOTYPES[1:])
        results.update(het_recall=ratio(tp["0/1"], support["0/1"]),
                       false_alt_at_ref=ratio(false_alt, ref),
                       ref_failure=ratio(ref - tp["0/0"], ref))
    return {"n": n, "support": support, "no_calls": no_call, "metrics": results}


def counts_example(rows):
    """Recalculate readout metrics from aggregate genotype counts."""
    by_method = defaultdict(Counter)
    seen = set()
    for row in rows:
        method, label = row["method"], row["truth"]
        if not method or (method, label) in seen or label not in GENOTYPES:
            raise ValueError("duplicate or invalid method/truth row")
        seen.add((method, label))
        for key, pred in zip(("call00", "call01", "call11", "no_call"), (*GENOTYPES, ".")):
            by_method[method][label, pred] = int(row[key])
    scores = {m: classification(c, GENOTYPES) for m, c in by_method.items()}
    if len({tuple(s["support"].values()) for s in scores.values()}) != 1:
        raise ValueError("methods must share truth counts")
    return scores


def numeric(value):
    x = float(value)
    if not isfinite(x):
        raise ValueError("expected a finite score")
    return x


def ranking(y, scores):
    """Larger scores favor class 1. Integrate precision at grouped thresholds."""
    if len(y) != len(scores) or not y or set(y) - {0, 1}:
        raise ValueError("ranking needs an aligned binary truth vector")
    positive = sum(y)
    negative = len(y) - positive
    if not positive or not negative:
        return {"auroc": None, "average_precision": None}
    ranked = sorted(zip(map(numeric, scores), y), reverse=True)
    total = hits = after = pairs = 0
    ap = 0.0
    for _, block in groupby(ranked, key=lambda p: p[0]):
        group = list(block)
        p = sum(v for _, v in group)
        q = len(group) - p
        total += len(group)
        hits += p
        after += q
        pairs += p * (negative - after + q * 0.5)
        ap += p / positive * hits / total
    return {"auroc": pairs / (positive * negative), "average_precision": ap}


def pairing(records, method):
    groups = defaultdict(list)
    for row in records:
        if not row["quartet"]:
            raise ValueError("missing quartet identifier")
        groups[row["quartet"]].append(row)
    credits = []
    for group in groups.values():
        if sorted(r["truth"] for r in group) != ["0", "0", "1", "1"]:
            raise ValueError("each quartet requires two reported and two crossed pairs")
        contrast = sum((1 if r["truth"] == "1" else -1) * numeric(r[method]) for r in group)
        credits.append(0.5 if abs(contrast) <= 1e-8 else float(contrast > 0))
    return mean(credits)

