"""Grouped cross-validation for character and BGE Weibo classifiers."""
import argparse
import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from compare_routing import ACCEPT, DELETE, METHODS, choose_threshold, labeled_rows, summarize, use_encoder

HERE = Path(__file__).resolve().parent
POLICIES = ("fixed_0_5", "nested_threshold")


def group_key(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def fit(method, features, target, indices):
    classifier = LogisticRegression(C=6, class_weight="balanced", max_iter=1000)
    if method == "character":
        classifier = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True),
            classifier,
        )
    return classifier.fit(features[indices], target[indices])


def run(rows, n_splits):
    bodies = np.array([row["微博正文"] for row in rows], dtype=object)
    groups = [group_key(body) for body in bodies]
    subtypes = [row["观测类别"] + "/" + row["日期状态"] for row in rows]
    targets = np.array([row["target"] for row in rows])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=426)
    outer_folds = list(splitter.split(bodies, subtypes, groups))
    per_row_fold = np.zeros(len(rows), dtype=int)
    inner_folds = []
    for number, (train, test) in enumerate(outer_folds, 1):
        assert not set(np.array(groups)[train]) & set(np.array(groups)[test])
        assert not np.any(per_row_fold[test])
        per_row_fold[test] = number
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=426+number)
        inner_folds.append(list(inner.split(bodies[train], np.array(subtypes)[train], np.array(groups)[train])))
    assert np.all(per_row_fold)

    results = {}
    predictions = {}
    feature_dim = {}
    for method in METHODS:
        # The pretrained encoder is frozen, so it has no fold-specific fit.
        features = bodies if method == "character" else use_encoder(bodies.tolist())
        feature_dim[method] = None if method == "character" else features.shape[1]
        scores = np.full(len(rows), np.nan)
        thresholds = np.full(len(rows), np.nan)
        reports = []
        for number, (train, test) in enumerate(outer_folds, 1):
            calibration = np.full(len(train), np.nan)
            for inner_train, inner_test in inner_folds[number-1]:
                model = fit(method, features, targets, train[inner_train])
                calibration[inner_test] = model.predict_proba(features[train[inner_test]])[:, 1]
            assert np.isfinite(calibration).all()
            threshold = choose_threshold(targets[train], calibration)
            model = fit(method, features, targets, train)
            scores[test] = model.predict_proba(features[test])[:, 1]
            thresholds[test] = threshold
            fold_rows = [rows[i] for i in test]
            reports.append({
                "fold": number, "threshold": threshold, "train_rows": len(train),
                "fixed_0_5": summarize(fold_rows, scores[test], 0.5),
                "nested_threshold": summarize(fold_rows, scores[test], threshold),
            })
            print(method, "fold", number, "rows", len(test),
                  "fixed correct", reports[-1]["fixed_0_5"]["correct"], flush=True)
        assert np.isfinite(scores).all() and np.isfinite(thresholds).all()
        aggregate = {}
        for policy in POLICIES:
            decision_scores = scores if policy == "fixed_0_5" else scores-thresholds+0.5
            pooled = summarize(rows, decision_scores, 0.5)
            # Rank discrimination is summarized by fold. Calibrated
            # decisions and unshifted scores serve different purposes.
            pooled.pop("roc_auc")
            fold_metrics = [fold[policy] for fold in reports]
            pooled["accuracy"] = pooled["correct"] / len(rows)
            pooled["fold_accuracy_mean"] = float(np.mean([f["correct"]/f["count"] for f in fold_metrics]))
            pooled["fold_accuracy_sd"] = float(np.std([f["correct"]/f["count"] for f in fold_metrics], ddof=1))
            pooled["fold_balanced_accuracy_mean"] = float(np.mean([f["balanced_accuracy"] for f in fold_metrics]))
            pooled["fold_roc_auc_mean"] = float(np.mean([f["roc_auc"] for f in fold_metrics]))
            aggregate[policy] = pooled
        results[method] = {"folds": reports, "pooled": aggregate}
        predictions[method] = scores, thresholds

    paired = {}
    for policy in POLICIES:
        correct = []
        for method in METHODS:
            scores, cutoffs = predictions[method]
            predicted = scores >= (0.5 if policy == "fixed_0_5" else cutoffs)
            correct.append(predicted == targets)
        paired[policy] = {
            "character_only_correct": int((correct[0] & ~correct[1]).sum()),
            "sentence_only_correct": int((correct[1] & ~correct[0]).sum()),
            "both_correct": int((correct[0] & correct[1]).sum()),
            "both_wrong": int((~correct[0] & ~correct[1]).sum()),
        }
    return {
        "n_folds": n_splits, "group_count": len(set(groups)), "label_counts": dict(Counter(subtypes)),
        "feature_dimension": feature_dim, "methods": results, "paired": paired,
    }, per_row_fold, predictions


def write_predictions(output, rows, folds, predictions):
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        fields = ["源文件", "原记录序号", "微博正文", "观测类别", "日期状态"]
        writer.writerow([*fields, "真实去向", "测试折", *[
            method + "_" + label
            for method in METHODS for label in ("删除分数", "0.5阈值预测", "内层选定阈值", "内层阈值预测")
        ]])
        for i, row in enumerate(rows):
            data = [row[k] for k in fields] + [DELETE if row["target"] else ACCEPT, folds[i]]
            for method in METHODS:
                scores, cutoffs = predictions[method]
                p,t = scores[i],cutoffs[i]
                data.extend((f"{p:.9f}", DELETE if p >= 0.5 else ACCEPT, f"{t:.9f}", DELETE if p >= t else ACCEPT))
            writer.writerow(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=HERE/"runs/cross_validation")
    args = parser.parse_args()
    rows = labeled_rows(args.labels)
    report, folds, predictions = run(rows, args.folds)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"metrics.json").write_text(
        json.dumps({"source": args.labels.name, **report}, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    write_predictions(args.output/"out_of_fold_predictions.csv", rows, folds, predictions)


if __name__ == "__main__":
    main()
