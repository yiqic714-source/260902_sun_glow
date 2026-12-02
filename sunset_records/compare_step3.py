"""Compare character, sentence, and agreement models on the step-3 teacher labels."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from prepare_step3 import text_key
from identify_dates import open_csv

sys.path.insert(0, str(Path(__file__).resolve().parent / "model"))
from sentence_vectors import get_encoder

BASE_METHODS = ("character", "sentence")
METHODS = (*BASE_METHODS, "hybrid")
THRESHOLD = 0.5
LABEL = "是否描述今天"
METHOD_NAMES = {"character": "字符滑窗", "sentence": "BGE 句向量", "hybrid": "混合模型"}


def classifier():
    return LogisticRegression(C=6, class_weight="balanced", max_iter=1000, solver="liblinear")


def vectorizer():
    return TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True)


def agreement_score(character, sentence):
    """The minimum score passes the threshold exactly when both models pass."""
    return np.minimum(character, sentence)


def metrics(truth, scores):
    predicted = scores >= THRESHOLD
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[False, True]).ravel()
    return {
        "accuracy": accuracy_score(truth, predicted),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, average="macro"),
        "yes_recall": tp / (tp + fn),
        "no_recall": tn / (tn + fp),
        "roc_auc": roc_auc_score(truth, scores),
        "true_yes": int(tp), "true_no": int(tn), "false_yes": int(fp), "false_no": int(fn),
    }


def write_disagreements(path, rows, test_folds, predictions, threshold):
    fields = (
        "样本编号", "测试折", "教师标注", *[f"{METHOD_NAMES[method]}判断" for method in METHODS],
        "与教师标注不一致的模型", *[f"{METHOD_NAMES[method]}是分数" for method in METHODS],
        "发布时间", "微博正文", "输入文件", "步骤1记录序号",
    )
    with open_csv(path, "w") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for index, row in enumerate(rows):
            scores = [predictions[method][index] for method in METHODS]
            decisions = ["是" if score >= threshold else "否" for score in scores]
            mismatches = [METHOD_NAMES[method] for method, decision in zip(METHODS, decisions, strict=True)
                          if decision != row[LABEL]]
            if not mismatches:
                continue
            writer.writerow([
                row["样本编号"], test_folds[index], row[LABEL], *decisions, "、".join(mismatches),
                *[f"{score:.9f}" for score in scores], row["发布时间"], row["微博正文"],
                row["输入文件"], row["步骤1记录序号"],
            ])


def compare(labels, output, folds, seed):
    if output.exists():
        raise FileExistsError(output)
    with open_csv(labels, "r") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    texts = [row["微博正文"] for row in rows]
    label_counts = Counter(row[LABEL] for row in rows)
    if set(label_counts) != {"是", "否"} or min(label_counts.values()) < folds:
        raise ValueError("两类都需要至少与折数相等的标注条数，且标签仅可为「是」或「否」")
    if len({text_key(body) for body in texts}) != len(rows):
        raise ValueError("教师样本有重复的规范正文")
    truth = np.array([row[LABEL] == "是" for row in rows])
    print(f"编码 {len(rows)} 条正文，标签数 {dict(label_counts)}", flush=True)
    vectors = get_encoder().encode(texts)
    predictions = {method: np.full(len(rows), np.nan) for method in METHODS}
    test_folds = np.zeros(len(rows), dtype=int)
    per_fold = {method: [] for method in METHODS}
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for number, (train, test) in enumerate(splitter.split(texts, truth), 1):
        tfidf = vectorizer()
        train_x = (tfidf.fit_transform(texts[i] for i in train), vectors[train])
        test_x = (tfidf.transform(texts[i] for i in test), vectors[test])
        for method, x_train, x_test in zip(BASE_METHODS, train_x, test_x, strict=True):
            fitted = classifier().fit(x_train, truth[train])
            predictions[method][test] = fitted.predict_proba(x_test)[:, 1]
        predictions["hybrid"][test] = agreement_score(predictions["character"][test], predictions["sentence"][test])
        for method in METHODS:
            per_fold[method].append({"fold": number, **metrics(truth[test], predictions[method][test])})
        test_folds[test] = number
        print(f"第 {number} 折完成", flush=True)
    summary = {method: metrics(truth, predictions[method]) for method in METHODS}
    best = max(METHODS, key=lambda name: (summary[name]["macro_f1"], summary[name]["balanced_accuracy"]))
    report = {
        "rows": len(rows), "class_counts": dict(label_counts), "folds": folds, "seed": seed,
        "threshold": THRESHOLD, "hybrid_rule": "both_yes", "selection_metric": "macro_f1", "best": best, "pooled": summary, "per_fold": per_fold,
        "label_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".step3-model-", dir=output.parent) as directory:
        stage = Path(directory) / "export"
        stage.mkdir()
        (stage / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with open_csv(stage / "out_of_fold_predictions.csv", "w") as stream:
            fields = ("样本编号", "测试折", LABEL, *[f"{m}_是分数" for m in METHODS])
            writer = csv.writer(stream)
            writer.writerow(fields)
            for i, row in enumerate(rows):
                writer.writerow([row["样本编号"], test_folds[i], row[LABEL], *[repr(float(predictions[m][i])) for m in METHODS]])
        write_disagreements(stage / "model_disagreements.csv", rows, test_folds, predictions, report["threshold"])
        tfidf = vectorizer()
        full_x = (tfidf.fit_transform(texts), vectors)
        bundle = {"encoder": "BAAI/bge-small-zh-v1.5", "tfidf": tfidf, "best": best, "threshold": THRESHOLD,
                  "hybrid_rule": "both_yes",
                  "models": {method: classifier().fit(features, truth)
                             for method, features in zip(BASE_METHODS, full_x, strict=True)}}
        joblib.dump(bundle, stage / "models.joblib", compress=3)
        stage.rename(output)
    print(json.dumps({"best": best, "scores": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds 至少为 2")
    compare(args.labels, args.output, args.folds, args.seed)
