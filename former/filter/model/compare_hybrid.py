"""Evaluate a joint TF-IDF and BGE classifier on the existing routing folds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from compare_routing import labeled_rows, summarize, truth_of, use_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = labeled_rows(args.labels)
    with args.baseline.open(encoding="utf-8-sig", newline="") as stream:
        baseline = list(csv.DictReader(stream, strict=True))
    keys = ("源文件", "原记录序号", "微博正文", "观测类别", "日期状态")
    for row, prior in zip(rows, baseline, strict=True):
        if any(row[key] != prior[key] for key in keys):
            raise ValueError("标注与已有折外预测不一致")
    bodies = np.array([row["微博正文"] for row in rows], dtype=object)
    folds = np.array([int(row["测试折"]) for row in baseline])
    truth = truth_of(rows)
    vectors = csr_matrix(use_encoder(bodies.tolist()))
    joint = np.full(len(rows), np.nan)
    for fold in sorted(set(folds)):
        train, test = folds != fold, folds == fold
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
        x_train = hstack([tfidf.fit_transform(bodies[train]), vectors[train]], format="csr")
        x_test = hstack([tfidf.transform(bodies[test]), vectors[test]], format="csr")
        estimator = LogisticRegression(C=6, class_weight="balanced", max_iter=1000)
        estimator.fit(x_train, truth[train])
        joint[test] = estimator.predict_proba(x_test)[:, 1]
        print("hybrid fold", fold, flush=True)
    assert np.isfinite(joint).all()
    scores = {m: np.array([float(r[m+"_删除分数"]) for r in baseline])
              for m in ("character", "sentence")}
    scores["hybrid"] = joint
    results = {str(t): {m: summarize(rows, score, t) for m, score in scores.items()}
               for t in (0.5, 0.3)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n",
                                             encoding="utf-8")
    with (args.output/"out_of_fold_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*baseline[0], "hybrid_删除分数"])
        writer.writeheader()
        for row, score in zip(baseline, joint, strict=True):
            writer.writerow({**row, "hybrid_删除分数": repr(float(score))})


if __name__ == "__main__":
    main()
