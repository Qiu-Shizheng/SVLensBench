"""Matched rows, paired summary estimates and donor resampling."""

import random
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from .metrics import GENOTYPES, TASKS, classification, hard_label, numeric, pairing, ranking
from .review import cluster, evidence, overlap, select


def _classes(task, records, labels):
    if task == "genotype":
        return GENOTYPES
    if task == "presence":
        return ("0", "1")
    if task == "insertion":
        return tuple(labels or sorted({r["truth"] for r in records}))
    return ()


def _score(records, task, method, classes, options, loci):
    if classes:
        counts = Counter((hard_label(task, r["truth"]), hard_label(task, r[method]))
                         for r in records)
        return classification(counts, classes), []
    if any(r["truth"] not in {"0", "1"} for r in records):
        raise ValueError("binary labels must be 0 or 1")
    y = [int(r["truth"]) for r in records]
    s = [numeric(r[method]) for r in records]
    metrics = ranking(y, s)
    stats = {"n": len(records), "metrics": metrics}
    chosen = []
    if task == "review":
        chosen, detail, rates = select(records, method, loci=loci, **options)
        stats.update(detail)
        metrics.update(rates)
    elif task == "fusion" and "quartet" in records[0]:
        metrics["pairing_accuracy"] = pairing(records, method)
    return stats, chosen


def _summarize(values, draws, seed):
    if any(v is None for v in values):
        return {"mean": None, "ci95": None}
    result = {"mean": mean(values), "ci95": None}
    if len(values) > 1 and draws:
        rng = random.Random(seed)
        boots = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
        result["ci95"] = [boots[round(p * (draws - 1))] for p in (0.025, 0.975)]
    return result


def evaluate(rows, task, methods, *, unit="record", fraction="0.05", slots=None,
             gap=500, labels=None, draws=0, seed=17):
    """Evaluate one input panel. Use one column per method on identical records."""
    if task not in TASKS or not methods or len(set(methods)) != len(methods):
        raise ValueError("choose a task and distinct method names")
    fields = {"sample", "record", "truth", "chrom", "left0", "quartet", "assembly", "ont"}
    if set(methods) & fields or draws < 0:
        raise ValueError("reserved method name or negative draws")
    records = list(rows)
    if not records:
        raise ValueError("empty panel")
    required = {"sample", "record", "truth", *methods}
    if task == "review":
        required.update(["chrom", "left0"])
    groups = defaultdict(list)
    seen = set()
    for r in records:
        if set(r) != set(records[0]) or any(not str(r.get(k, "")).strip() for k in required):
            raise ValueError("inconsistent fields or blank required value")
        key = r["sample"], r["record"]
        if key in seen:
            raise ValueError("duplicate sample/record pair")
        groups[key[0]].append(r)
        seen.add(key)
    classes = _classes(task, records, labels)
    if task == "insertion" and len(classes) < 2:
        raise ValueError("specify all insertion classes with --labels")
    options = dict(unit=unit, fraction=fraction, gap=gap, slots=slots)
    output = {"task": task, "records": len(records), "draws": draws, "seed": seed,
              "samples": {}, "equal_sample": {}, "contrasts": []}
    if task == "review":
        evidence(records)
        output["review"] = options.copy()
    options.pop("gap")
    for sample, subset in sorted(groups.items()):
        loci = cluster(subset, gap) if task == "review" else {}
        scores = {}
        choices = {}
        for method in methods:
            scores[method], choices[method] = _score(subset, task, method, classes, options, loci)
        out = {"scores": scores}
        if task == "review":
            out["overlap"] = [
                dict(left=a, right=b, **overlap(choices[a], choices[b], loci))
                for a, b in combinations(methods, 2)]
        output["samples"][sample] = out

    samples = list(output["samples"].values())
    metrics = samples[0]["scores"][methods[0]]["metrics"]
    for m in methods:
        output["equal_sample"][m] = {
            key: _summarize([s["scores"][m]["metrics"][key] for s in samples], draws, seed)
            for key in metrics
        }
    for a, b in combinations(methods, 2):
        delta = {}
        for key in metrics:
            pairs = [(s["scores"][a]["metrics"][key], s["scores"][b]["metrics"][key])
                     for s in samples]
            differences = [None if x is None or y is None else x - y for x, y in pairs]
            delta[key] = _summarize(differences, draws, seed)
        output["contrasts"].append({"left": a, "right": b, "left_minus_right": delta})
    return output

