"""Train or apply one of the two Weibo date-routing classifiers."""
import argparse
import csv
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
ACCEPT, DELETE = "进入日期识别", "进入删除行"
METHODS = ("character", "sentence")
LABEL_MAPPING = {
    ("实际观测", "无日期线索"): ACCEPT,
    ("实际观测", "有明确日期表达"): ACCEPT,
    ("实际观测", "日期不可确定"): DELETE,
    ("无具体观测", "不适用"): DELETE,
}


def labeled_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    for row in rows:
        key = row["观测类别"], row["日期状态"]
        if key not in LABEL_MAPPING:
            raise ValueError(f"未定义的标签组合 {key}，位于 {row['源文件']} 第 {row['原记录序号']} 条")
        row["target"] = LABEL_MAPPING[key] == DELETE
    return rows


def bodies_of(rows):
    return [row["微博正文"] for row in rows]


def use_encoder(bodies):
    from sentence_vectors import get_encoder

    return get_encoder().encode(bodies)


def truth_of(rows):
    return np.array([row["target"] for row in rows], dtype=bool)


def choose_threshold(truth, scores):
    # Maximize balanced accuracy on validation. Prefer fewer false deletions
    # if operating points have the same balanced accuracy.
    def objective(threshold):
        delete = scores >= threshold
        balanced = balanced_accuracy_score(truth, delete)
        return (round(balanced, 12), -int((delete & ~truth).sum()), -abs(threshold - 0.5))

    sorted_scores = np.sort(scores)
    between = (sorted_scores[1:] + sorted_scores[:-1]) / 2
    return float(max([0.0, 0.5, 1.0, *between.tolist()], key=objective))


def summarize(rows, scores, threshold):
    truth = truth_of(rows)
    predicted = scores >= threshold
    subtypes = {}
    for key, label in LABEL_MAPPING.items():
        mask = np.array([(r["观测类别"], r["日期状态"]) == key for r in rows])
        subtypes["／".join(key)] = {"true_label": label, "rows": int(mask.sum()),
                                   "predicted_delete": int((mask & predicted).sum())}
    return {
        "count": len(rows),
        "correct": int((predicted == truth).sum()),
        "correct_to_date": int((~predicted & ~truth).sum()),
        "correct_to_delete": int((predicted & truth).sum()),
        "false_delete": int((predicted & ~truth).sum()),
        "false_to_date": int((~predicted & truth).sum()),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "by_original_label": subtypes,
    }


def write_predictions(path, rows, artifacts):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["源文件", "原记录序号", "微博正文", "观测类别", "日期状态", "真实去向",
                         "字符滑窗预测", "字符滑窗删除分数", "句向量预测", "句向量删除分数"])
        for i, row in enumerate(rows):
            cells = [row[k] for k in ("源文件", "原记录序号", "微博正文", "观测类别", "日期状态")]
            cells.append(DELETE if row["target"] else ACCEPT)
            for method in METHODS:
                scores, threshold = artifacts[method]
                cells.extend((DELETE if scores[i] >= threshold else ACCEPT, f"{scores[i]:.8f}"))
            writer.writerow(cells)


def train_comparison(path, output):
    rows = labeled_rows(path)
    folds = {name: [r for r in rows if r["数据划分"] == name]
             for name in ("train", "validation", "test")}
    if sum(map(len, folds.values())) != len(rows) or any(len(set(truth_of(r))) != 2 for r in folds.values()):
        raise ValueError("数据划分须为 train、validation、test，且各组均包含两种目标")
    output.mkdir(parents=True, exist_ok=True)
    report = {"source": path.name, "splits": {name: dict(Counter(
        DELETE if r["target"] else ACCEPT for r in subset)) for name, subset in folds.items()}}
    predictions = {}
    for method in METHODS:
        start = perf_counter()
        inputs = bodies_of(rows)
        if method == "sentence":
            inputs = use_encoder(inputs)
        by_fold = {}
        for i, row in enumerate(rows):
            by_fold.setdefault(row["数据划分"], []).append(i)
        inputs = {name: [inputs[i] for i in indices] if method == "character" else inputs[indices]
                  for name, indices in by_fold.items()}
        classifier = LogisticRegression(C=6, class_weight="balanced", max_iter=1000)
        if method == "character":
            classifier = make_pipeline(
                TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True),
                classifier,
            )
        classifier.fit(inputs["train"], truth_of(folds["train"]))
        validation = classifier.predict_proba(inputs["validation"])[:, 1]
        threshold = choose_threshold(truth_of(folds["validation"]), validation)
        test_scores = classifier.predict_proba(inputs["test"])[:, 1]
        report[method] = {
            "threshold": threshold,
            "seconds_including_encoding": round(perf_counter() - start, 3),
            "validation": summarize(folds["validation"], validation, threshold),
            "test": summarize(folds["test"], test_scores, threshold),
            "test_at_0_5": summarize(folds["test"], test_scores, 0.5),
        }
        predictions[method] = test_scores, threshold
        joblib.dump({"classifier": classifier, "method": method, "threshold": threshold},
                    output/f"{method}.joblib", compress=3)
        print(method, json.dumps(report[method]["test"], ensure_ascii=False), flush=True)
    write_predictions(output/"test_predictions.csv", folds["test"], predictions)
    (output/"comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def predict(bodies, model):
    matrix = use_encoder(bodies) if model["method"] == "sentence" else bodies
    scores = model["classifier"].predict_proba(matrix)[:, 1]
    return [(DELETE if p >= model["threshold"] else ACCEPT, float(p)) for p in scores]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("labels", type=Path)
    train.add_argument("--output", type=Path, default=HERE/"runs/holdout_routing")
    run = commands.add_parser("predict")
    run.add_argument("--model", type=Path, required=True)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--csv", type=Path)
    run.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train_comparison(args.labels, args.output)
        return
    model = joblib.load(args.model)
    if args.text is not None:
        label, score = predict([args.text], model)[0]
        print(json.dumps({"预测去向": label, "删除分数": score}, ensure_ascii=False))
        return
    if not args.output or args.output.resolve() == args.csv.resolve():
        parser.error("--csv 需要指定不同于输入的 --output")
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        fields = rows.fieldnames or []
        added = ["预测去向", "删除分数"]
        if "微博正文" not in fields or any(field in fields for field in added):
            parser.error("输入须包含微博正文，预测列不能与原列重名")
        with args.output.open("w", encoding="utf-8-sig", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=[*fields, *added])
            writer.writeheader()
            for batch in iter(lambda: list(islice(rows, 128)), []):
                for row, (label, score) in zip(batch, predict(bodies_of(batch), model)):
                    writer.writerow({**row, "预测去向": label, "删除分数": f"{score:.8f}"})


if __name__ == "__main__":
    main()
