"""Freeze locus membership on the complete, unranked candidate table."""

from fractions import Fraction
from hashlib import sha256

from .metrics import numeric


def cluster(records, gap=500):
    """Connected components of adjacent left breakpoints for one donor."""
    if gap < 0:
        raise ValueError("gap must be nonnegative")
    if len({row["sample"] for row in records}) != 1:
        raise ValueError("cluster one sample at a time")
    points = []
    for row in records:
        pos = int(row["left0"])
        if pos < 0 or not row["chrom"]:
            raise ValueError("set a contig and a nonnegative left breakpoint")
        points.append((row["chrom"], pos, row["record"]))
    result = {}
    previous = None
    locus = 0
    for chrom, pos, key in sorted(points):
        if key in result:
            raise ValueError("duplicate record")
        if previous != chrom or pos - last > gap:
            locus += 1
        result[key] = locus
        previous, last = chrom, pos
    return result


def evidence(rows):
    """Counts on exact submitted proposals, including unresolved evidence."""
    out = {"n": len(rows)}
    for col, allowed in [("assembly", ("C", "S", "U")),
                         ("ont", ("REF", "ALT", "U", "NA"))]:
        if not rows or col not in rows[0]:
            continue
        if any(row[col] not in allowed for row in rows):
            raise ValueError(f"{col} values must be one of {allowed}")
        out[col] = {v: sum(row[col] == v for row in rows) for v in allowed}
    if "assembly" in out and "ont" in out:
        out["conflict_with_ref_reads"] = sum(
            row["assembly"] == "C" and row["ont"] == "REF" for row in rows)
    return out


def priority(row, method):
    digest = sha256(("blindtie/" + row["record"]).encode("utf-8")).digest()[:10]
    return numeric(row[method]), digest


def select(records, method, fraction, slots, unit, loci):
    """Select the lowest agreement scores. Keep the leading record in a locus."""
    ordered = sorted(records, key=lambda r: priority(r, method))
    if unit == "locus":
        by_locus = {}
        for row in ordered:
            by_locus.setdefault(loci[row["record"]], row)
        ordered = list(by_locus.values())
    elif unit != "record":
        raise ValueError("unit must be record or locus")
    n = len(ordered)
    if slots is None:
        fraction = Fraction(str(fraction))
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        slots = int(n * fraction)
    if not (1 <= slots <= n):
        raise ValueError(f"review budget must select between 1 and {n} {unit}s")

    chosen = ordered[:slots]
    cutoff = numeric(chosen[-1][method])
    better = [r for r in chosen if numeric(r[method]) < cutoff]
    tied = [r for r in ordered if numeric(r[method]) == cutoff]
    confirmed = sum(r["truth"] == "0" for r in better)
    expected = confirmed + sum(r["truth"] == "0" for r in tied) * (slots - len(better)) / len(tied)
    stats = {
        "eligible_units": n,
        "slots": slots,
        "boundary_ties_split": len(better) + len(tied) > slots,
        "reviewed": evidence(chosen),
        "selected_ids": [r["record"] for r in chosen],
    }
    rates = {
        "discordance_per100": 100 * sum(r["truth"] == "0" for r in chosen) / slots,
        "boundary_expected_discordance_per100": 100 * expected / slots,
    }
    if "assembly" in chosen[0]:
        for metric, require_reads in [("conflict_loci_per100", False),
                                      ("joint_conflict_loci_per100", True)]:
            if require_reads and "ont" not in chosen[0]:
                continue
            ids = {loci[r["record"]] for r in chosen
                   if r["assembly"] == "C" and (not require_reads or r["ont"] == "REF")}
            rates[metric] = len(ids) * 100 / slots
    return chosen, stats, rates


def overlap(left, right, loci):
    """Record-level partitions and outcomes at loci on both lists."""
    x = {r["record"]: r for r in left}
    y = {r["record"]: r for r in right}
    result = {}
    for name, keys, source in (("shared", x.keys() & y.keys(), x),
                               ("left_only", x.keys() - y.keys(), x),
                               ("right_only", y.keys() - x.keys(), y)):
        result[name] = evidence([source[k] for k in keys])
    a, b = set(loci[k] for k in x), set(loci[k] for k in y)
    common = a & b
    result["loci"] = {"shared": len(common), "left_only": len(a - b), "right_only": len(b - a)}
    for side, mapping in (("left", x), ("right", y)):
        result[f"{side}_records_in_shared_loci"] = evidence(
            [r for k, r in mapping.items() if loci[k] in common])
        result[f"{side}_records_in_unique_loci"] = evidence(
            [r for k, r in mapping.items() if loci[k] not in common])
    return result

