"""Fit on synthetic training candidates and select the threshold on validation negatives only."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


def read_split(directory, name):
    path = directory / (name + "_features.jsonl")
    data = (
        path.read_bytes()
        if path.exists()
        else gzip.decompress(path.with_suffix(".jsonl.gz").read_bytes())
    )
    return [json.loads(line) for line in data.splitlines()], hashlib.sha256(
        data
    ).hexdigest()


def fit(directory):
    training, train_hash = read_split(directory, "train")
    validation, val_hash = read_split(directory, "validation")
    samples = [
        (r["label"], c["feat"])
        for r in training
        for c in r["candidates"]
        if not r["label"] or len(r["candidates"]) == 1
    ]
    labels, features = zip(*samples)
    features = np.array(features)
    mean, scale = features.mean(0), features.std(0)
    scale[scale < 1e-8] = 1
    estimator = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=0
    )
    estimator.fit((features - mean) / scale, labels)
    coef, intercept = estimator.coef_[0], float(estimator.intercept_[0])
    weights = dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        coef=coef.tolist(),
        intercept=intercept,
        training_rows=len(labels),
        training_positive=sum(labels),
    )

    def probability(values):
        logit = np.dot((np.asarray(values) - mean) / scale, coef) + intercept
        return float(1 / (1 + np.exp(-np.clip(logit, -70, 70))))

    negatives = [
        probability(c["feat"])
        for r in validation
        if not r["label"]
        for c in r["candidates"]
    ]
    weights.update(
        threshold=max(0.5, float(np.nextafter(max(negatives, default=0.0), 1.0))),
        validation_neg_candidates=len(negatives),
        rule="baseline exact match OR probability >= threshold",
        train_sha256=train_hash,
        validation_sha256=val_hash,
    )
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # Archive was trained on Windows; retain its byte representation on every platform.
    args.out.write_bytes(
        json.dumps(fit(args.features), indent=2).replace("\n", "\r\n").encode()
    )
    print(hashlib.sha256(args.out.read_bytes()).hexdigest())
