"""Write two synthetic NPZ archives for a local head-training smoke test."""

import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
args = parser.parse_args()
args.directory.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(17)


def features(n, prefix):
    labels = np.arange(n) % 3
    ref = rng.normal(size=(n, 8))
    alt = rng.normal(size=(n, 8))
    reads = rng.normal(size=(n, 35))
    reads[:, 4:9] += labels[:, None] * 2.5
    return dict(sample=np.array([prefix] * n), record=np.array([f"r{i}" for i in range(n)]),
                embedding=np.column_stack([ref, alt, alt - ref]), reads=reads)


train = features(300, "dev")
train.update(group=train["record"], split=np.array(["train"] * 240 + ["validation"] * 60),
             truth=np.array(["0/0", "0/1", "1/1"] * 100))
for name, data in [("fit", train), ("apply", features(12, "test"))]:
    with (args.directory / (name + ".npz")).open("xb") as f:
        np.savez(f, **data)

