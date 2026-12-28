"""Command-line entry points."""

import argparse
import csv
import json
import sys

from .benchmark import evaluate
from .metrics import TASKS, counts_example


def read_tsv(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        header = reader.fieldnames
        if not header or len(set(header)) != len(header) or "" in header:
            raise ValueError("expected a header with unique nonempty column names")
        for i, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"wrong number of columns on line {i}")
            yield row


def main():
    cli = argparse.ArgumentParser(prog="svlensbench")
    commands = cli.add_subparsers(dest="command", required=True)
    counts = commands.add_parser("counts", help="replay genotype confusion counts")
    counts.add_argument("panel")
    score = commands.add_parser("score", help="evaluate matched predictions")
    score.add_argument("task", choices=TASKS)
    score.add_argument("panel")
    score.add_argument("--methods", nargs="+", required=True)
    score.add_argument("--labels", nargs="+", help="complete set of insertion classes")
    score.add_argument("--unit", choices=("record", "locus"))
    score.add_argument("--gap", type=int)
    score.add_argument("--draws", type=int, default=0)
    score.add_argument("--seed", type=int, default=17)
    size = score.add_mutually_exclusive_group()
    size.add_argument("--fraction")
    size.add_argument("--slots", type=int)
    train = commands.add_parser("fit", help="train a classifier on frozen features")
    train.add_argument("task", choices=TASKS)
    train.add_argument("features")
    train.add_argument("model")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--seed", type=int, default=1205)
    train.add_argument("--remove-quality", action="store_true")
    infer = commands.add_parser("predict", help="score frozen features")
    infer.add_argument("model")
    infer.add_argument("features")
    infer.add_argument("--replace-quality", action="store_true")
    a = cli.parse_args()
    try:
        if a.command == "counts":
            result = counts_example(read_tsv(a.panel))
        elif a.command == "score":
            if a.task != "review" and any(v is not None for v in
                                           [a.gap, a.unit, a.fraction, a.slots]):
                raise ValueError("review options require task review")
            if a.labels and a.task != "insertion":
                raise ValueError("--labels requires task insertion")
            result = evaluate(read_tsv(a.panel), a.task, a.methods, labels=a.labels,
                              unit=a.unit or "record", fraction=a.fraction or "0.05",
                              slots=a.slots, gap=500 if a.gap is None else a.gap,
                              draws=a.draws, seed=a.seed)
        elif a.command == "fit":
            from .model import fit
            result = fit(a.task, a.features, a.model, epochs=a.epochs, seed=a.seed,
                         remove_quality=a.remove_quality)
        else:
            from .model import predict
            rows = predict(a.model, a.features, replace_quality=a.replace_quality)
            writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
            writer.writerow(["sample", "record", "prediction"])
            writer.writerows(rows)
            return
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, ValueError, OSError, ImportError, ZeroDivisionError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

