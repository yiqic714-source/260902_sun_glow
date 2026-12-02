"""Compare sliding character features and local Chinese sentence vectors."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from sentence_vectors import get_encoder
from weibo_model import (
    DIRECT_REPORT, EXCLUDED, FIRST_YEAR_GLOW, OBSERVED, clean_for_vectorizer,
    exclusion_rule, load_labels, observation_decision, observation_score, train_text,
)

HERE = Path(__file__).resolve().parent


def get_bodies(rows):
    return [row["微博正文"] for row in rows]


def get_truth(rows):
    return np.array([row["观测类别"] == EXCLUDED for row in rows])


def fit_classifier(backend, rows):
    if backend == "character":
        return train_text(rows, structured=True)
    vectors = get_encoder().encode([clean_for_vectorizer(body) for body in get_bodies(rows)])
    return LogisticRegression(C=6, class_weight="balanced", max_iter=500).fit(
        vectors, [row["观测类别"] for row in rows]
    )


def choose_policy(validation, scores):
    truth = get_truth(validation)
    bodies = get_bodies(validation)
    rule_excluded = np.array([exclusion_rule(body) for body in bodies])
    rule_observed = np.array([bool(FIRST_YEAR_GLOW.search(body)) for body in bodies])
    direct = np.array([bool(DIRECT_REPORT.search(body)) for body in bodies])
    allowed = ~rule_excluded & ~rule_observed
    policy = None
    for delete_at in sorted(set([0.5, 1.001, *(float(p) for p in scores if p >= 0.5)])):
        delete = rule_excluded | (allowed & ~direct & (scores >= delete_at))
        # Treat 25% of validation rows as the review target. A protected direct
        # report can require review independently of its score.
        for review_at in sorted(set([0.0, 0.5, *(float(p) for p in scores if p < 0.5)])):
            review = allowed & (((scores >= review_at) & (scores < delete_at)) | (direct & (scores >= 0.5)))
            reviewed = int(review.sum())
            budget = round(0.25 * len(truth))
            objective = (
                int((delete & ~truth).sum()),
                max(0, reviewed-budget),
                -int((delete & truth).sum()),
                abs(reviewed-budget),
                delete_at,
            )
            if policy is None or objective < policy[0]:
                policy = objective, delete_at, review_at
    return {"exclude_threshold": 0.5, "automatic_exclude_threshold": policy[1],
            "observation_review_low": policy[2]}


def score_rows(rows, scores, model):
    truth = get_truth(rows)
    raw = scores >= 0.5
    decisions = [observation_decision(row["微博正文"], float(p), model) for row,p in zip(rows,scores)]
    rule_labels = np.array([label == EXCLUDED for label,_,_ in decisions])
    review = np.array([flag for _,flag,_ in decisions])
    deleted = np.array([flag for _,_,flag in decisions])
    result = {
        "rows": len(rows), "observed": int((~truth).sum()), "excluded": int(truth.sum()),
        "raw_correct": int((raw == truth).sum()),
        "raw_false_excluded": int((raw & ~truth).sum()),
        "raw_correct_excluded": int((raw & truth).sum()),
        "roc_auc": float(roc_auc_score(truth,scores)),
        "pr_auc_average_precision": float(average_precision_score(truth,scores)),
        "raw_balanced_accuracy": float(balanced_accuracy_score(truth,raw)),
        "with_rules_correct": int((rule_labels == truth).sum()),
        "with_rules_false_excluded": int((rule_labels & ~truth).sum()),
        "with_rules_correct_excluded": int((rule_labels & truth).sum()),
        "auto_false_excluded": int((deleted & ~truth).sum()),
        "auto_correct_excluded": int((deleted & truth).sum()),
        "review_rows": int(review.sum()),
    }
    return result, decisions


def write_predictions(path, rows, results):
    fields = ["样本ID","标注观测类别","源文件","原记录序号","微博正文"]
    for method in results:
        fields.extend(method + suffix for suffix in ("分数","类别","需复核","可自动删除"))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i,row in enumerate(rows):
            cells = [row["样本ID"],row["观测类别"],row["源文件"],row["原记录序号"],row["微博正文"]]
            for scores, decisions in results.values():
                cells.extend((round(float(scores[i]),6),*decisions[i]))
            writer.writerow(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--date-model", type=Path, default=HERE.parents[1]/"post_to_record/date_model.joblib")
    parser.add_argument("--output", type=Path, default=HERE/"runs/observation_comparison")
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--benchmark-rows", type=int, default=512)
    args = parser.parse_args()
    rows = load_labels(args.labels)
    folds = {name:[r for r in rows if r["数据划分"] == name] for name in ("train","validation","test")}
    if any(not subset for subset in folds.values()):
        parser.error("缺少训练、验证或测试样本")
    args.output.mkdir(parents=True, exist_ok=True)
    date_components = joblib.load(args.date_model)
    if args.benchmark:
        from itertools import islice

        with args.benchmark.open(encoding="utf-8-sig", newline="") as stream:
            benchmark_bodies = get_bodies(list(islice(csv.DictReader(stream),args.benchmark_rows)))
    else:
        benchmark_bodies = get_bodies(folds["test"])
    report = {"splits": {name: len(subset) for name,subset in folds.items()},
              "validation_review_target": 0.25, "benchmark_rows": len(benchmark_bodies)}
    test_records = {}
    for backend in ("character","sentence"):
        start = perf_counter()
        observation = fit_classifier(backend,folds["train"])
        train_seconds = perf_counter()-start
        model = {**date_components, "observation": observation,
                 "observation_backend": backend, "structured": True}
        val_scores = observation_score(get_bodies(folds["validation"]),model)
        model.update(choose_policy(folds["validation"],val_scores))
        validation, _ = score_rows(folds["validation"],val_scores,model)
        test_scores = observation_score(get_bodies(folds["test"]),model)
        test, decisions = score_rows(folds["test"],test_scores,model)
        test_records[backend] = test_scores, decisions
        start = perf_counter()
        for i in range(0,len(benchmark_bodies),128):
            observation_score(benchmark_bodies[i:i+128],model)
        report[backend] = {
            "train_seconds_including_encoding": round(train_seconds,3),
            "benchmark_seconds_warm": round(perf_counter()-start,3),
            "policy": {k:model[k] for k in ("exclude_threshold","automatic_exclude_threshold","observation_review_low")},
            "validation": validation, "test": test,
        }
        joblib.dump(model,args.output/(backend+".joblib"),compress=3)
        print(backend,json.dumps(report[backend],ensure_ascii=False),flush=True)
    write_predictions(args.output/"test_predictions.csv",folds["test"],test_records)
    (args.output/"comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
