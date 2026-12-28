"""Portable task heads for precomputed, frozen representations."""

from collections import Counter
from copy import deepcopy
import json

import numpy as np
import torch
from torch import nn

from .metrics import BINARY, GENOTYPES, TASKS, classification, ranking

QUALITY = [1, 11, 21]


class Head(nn.Module):
    """Project each data source independently, then score their concatenation."""

    def __init__(self, widths, outputs):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 32), nn.GELU()) for d in widths
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * len(widths), 32), nn.GELU(), nn.Linear(32, outputs)
        )

    def forward(self, *views):
        z = [project(x) for project, x in zip(self.projections, views)]
        return self.classifier(torch.cat(z, dim=1))


def _strings(data, key, n):
    a = data[key]
    if a.dtype.kind != "U" or a.shape != (n,) or any(
        not x.strip() or set(x) & {"\t", "\r", "\n"} for x in a
    ):
        raise ValueError(f"{key} needs one nonempty Unicode string per row")
    return a.tolist()


def _views(data, task):
    n = len(data["record"])
    s = _strings(data, "sample", n)
    r = _strings(data, "record", n)
    if not n or len(set(zip(s, r))) != n:
        raise ValueError("supply unique sample/record pairs")
    out = {}
    if "embedding" in data:
        x = data["embedding"].astype(np.float32)
        if x.ndim != 2 or x.shape[0] != n or x.shape[1] == 0:
            raise ValueError("embedding must be an n by d matrix")
        out["embedding"] = x
    if "reads" in data:
        x = data["reads"].astype(np.float32)
        if x.shape != (n, 35) or task not in {"genotype", "review", "presence"}:
            raise ValueError("35 aligned-read features require genotype, presence or review")
        out["reads"] = x
    if not out or not all(np.isfinite(x).all() for x in out.values()):
        raise ValueError("provide finite features")
    return list(zip(s, r)), out


def _transform(views, stats, mask):
    if mask and "reads" not in views:
        raise ValueError("quality masking requires read summaries")
    result = []
    for name, values in views.items():
        x = (values - stats[name + "_mean"]) / stats[name + "_sd"]
        if name == "reads" and mask:
            x[:, QUALITY] = 0.0
        if not np.isfinite(x).all():
            raise ValueError("non-finite standardized features")
        result.append(torch.from_numpy(x))
    return result


def fit(task, data_file, model_file, *, epochs=20, seed=1205, remove_quality=False):
    """Train on train rows, select one epoch on validation, cache numeric arrays."""
    if task not in TASKS or epochs < 1:
        raise ValueError("invalid task or epoch count")
    with np.load(data_file, allow_pickle=False) as data:
        keys, views = _views(data, task)
        split = _strings(data, "split", len(keys))
        groups = _strings(data, "group", len(keys))
        truth = _strings(data, "truth", len(keys))
    if set(split) != {"train", "validation"}:
        raise ValueError("provide train and validation rows only")
    train = np.array(split) == "train"
    if set(np.array(groups)[train]) & set(np.array(groups)[~train]):
        raise ValueError("train and validation share a group")
    labels = (list(GENOTYPES) if task == "genotype" else
              sorted(set(np.array(truth)[train])) if task == "insertion" else ["0", "1"])
    for part in [train, ~train]:
        if set(np.array(truth)[part]) != set(labels) or "." in labels or len(labels) < 2:
            raise ValueError("both splits need every class and known truth")
    y = torch.tensor([labels.index(t) for t in truth], dtype=torch.long)
    stats = {}
    for k, x in views.items():
        stats[k + "_mean"] = x[train].mean(axis=0)
        sd = x[train].std(axis=0)
        stats[k + "_sd"] = np.where(sd > 1e-6, sd, 1.0)

    inputs = _transform(views, stats, remove_quality)
    widths = [x.shape[1] for x in inputs]
    torch.manual_seed(seed)
    model = Head(widths, len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    weights = torch.bincount(y[train]).float().reciprocal()
    loss_fn = nn.CrossEntropyLoss(weight=weights / weights.mean())
    idx = torch.from_numpy(np.flatnonzero(train))
    best = -1.0
    metric = ("average_precision" if task == "expression" else
              "auroc" if task in BINARY else
              "balanced_accuracy" if task == "presence" else "macro_f1")
    for epoch in range(1, epochs + 1):
        model.train()
        for subset in idx[torch.randperm(len(idx))].split(128):
            optimizer.zero_grad()
            loss = loss_fn(model(*[u[subset] for u in inputs]), y[subset])
            if not torch.isfinite(loss):
                raise ValueError("training diverged")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(*[x[~train] for x in inputs])
        true = y[~train].tolist()
        if task in BINARY:
            score = ranking(true, (logits[:, 1] - logits[:, 0]).tolist())[metric]
        else:
            counts = Counter((labels[t], labels[p]) for t, p in zip(true, logits.argmax(1).tolist()))
            score = classification(counts, labels)["metrics"][metric]
        if score > best:
            best = score
            best_epoch = epoch
            chosen = deepcopy(model.state_dict())
    info = dict(task=task, labels=labels, sources=list(views), widths=widths,
                mask_quality=remove_quality, seed=seed, epoch=best_epoch,
                validation_metric=metric, validation_score=best)
    params = {"weight_" + k: t.numpy() for k, t in chosen.items()}
    with open(model_file, "xb") as f:
        np.savez_compressed(f, meta=json.dumps(info), **stats, **params)
    return info


def predict(model_file, features_file, *, replace_quality=False):
    """Return calls or logit contrasts suitable for the wide panel evaluator."""
    with np.load(model_file, allow_pickle=False) as weights:
        info = json.loads(weights["meta"].item())
        task = info["task"]
        with np.load(features_file, allow_pickle=False) as data:
            keys, views = _views(data, task)
        if list(views) != info["sources"] or [x.shape[1] for x in views.values()] != info["widths"]:
            raise ValueError("feature views or widths differ from the fitted head")
        x = _transform(views, weights, info["mask_quality"] or replace_quality)
        model = Head(info["widths"], len(info["labels"]))
        model.load_state_dict({k: torch.from_numpy(weights["weight_" + k])
                               for k in model.state_dict()})
    model.eval()
    with torch.no_grad():
        logits = model(*x)
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite predictions")
        values = ((logits[:, 1] - logits[:, 0]).tolist() if task in BINARY else
                  [info["labels"][i] for i in logits.argmax(1).tolist()])
    return [(s, r, score) for (s, r), score in zip(keys, values)]

