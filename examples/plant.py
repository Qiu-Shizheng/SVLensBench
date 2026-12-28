"""Convert two public Arabidopsis deletion callsets to a concordance panel."""

import argparse
import csv
import gzip
import hashlib
import sys


def deletions(path):
    with gzip.open(path, mode="rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            row = line.rstrip().split("\t")
            if row[6] != "PASS":
                continue
            info = dict(value.split("=", 1) for value in row[7].split(";") if "=" in value)
            if info.get("SVTYPE") != "DEL" or "END" not in info:
                continue
            pos, end = int(row[1]), int(info["END"])
            if end - pos >= 50:
                yield row[0], pos, end, row[5]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manta")
    cli.add_argument("delly")
    args = cli.parse_args()
    other = list(deletions(args.delly))
    output = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    output.writerow(["sample", "record", "chrom", "left0", "truth", "quality", "shorter"])
    for i, (chrom, start, end, quality) in enumerate(deletions(args.manta)):
        if quality == ".":
            continue
        overlap = any(c == chrom and abs(a - start) <= 100 and abs(b - end) <= 100
                      for c, a, b, _ in other)
        # A VCF anchor at position p precedes the deleted bases starting at p (zero based).
        output.writerow(["plant", f"del{i}", chrom, start, int(overlap), quality, start - end])
    for path in (args.manta, args.delly):
        with open(path, "rb") as stream:
            print(hashlib.sha256(stream.read()).hexdigest(), file=sys.stderr)


if __name__ == "__main__":
    main()

