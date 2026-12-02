"""Apply the step 3 hybrid classifier and export monthly research records."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import date, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from compare_step3 import LABEL, get_encoder
from identify_dates import DATE_FIELD, beijing_timestamp, open_csv
from prepare_step3 import AFTER_SUNSET, BEFORE_SUNSET, CANDIDATE, KEY, REASON, read_teacher_labels

TEXT = "微博正文"
PUBLISHED = "发布时间"
DECISION = "是否保留"
SOURCE = "判断来源"
CHARACTER = "字符滑窗是分数"
SENTENCE = "BGE 句向量是分数"
TEACHER = "教师标注"
MODEL = "混合模型"
COUNTS = (
    "步骤1保留", "步骤2已定日", "步骤2其他未定日", "步骤3输入", "窗口外删除",
    "窗口内候选", "教师是", "教师否", "模型是", "模型否", "步骤3保留", "步骤3删除", "最终输出",
)


def record_key(row):
    return tuple(row[field] for field in KEY)


def reader(stream):
    return csv.DictReader(stream, strict=True)


def read_table(path):
    with open_csv(path, "r") as stream:
        return list(reader(stream))


def sentence_scores(batch, model):
    encoded = get_encoder().encode(batch, batch_size=32)
    return model.predict_proba(encoded)[:, 1].tolist()


def infer_scores(bodies, bundle, workers):
    texts = sorted(bodies, key=lambda text: (-min(len(text), 480), text))
    threshold = bundle["threshold"]
    models = bundle["models"]
    scores = {}
    passed = []
    for start in range(0, len(texts), 2048):
        batch = texts[start:start + 2048]
        matrix = bundle["tfidf"].transform(batch)
        for text, score in zip(batch, models["character"].predict_proba(matrix)[:, 1], strict=True):
            scores[text] = (float(score), None)
            if score >= threshold:
                passed.append(text)

    print(f"待推断的独立正文 {len(texts):,} 条，其中 {len(passed):,} 条通过字符滑窗，进入 BGE", flush=True)
    batches = [passed[start:start + 256] for start in range(0, len(passed), 256)]
    predict = partial(sentence_scores, model=models["sentence"])

    def collect(results):
        completed = 0
        for index, (batch, probabilities) in enumerate(zip(batches, results, strict=True), 1):
            for text, score in zip(batch, probabilities, strict=True):
                scores[text] = (scores[text][0], score)
            completed += len(batch)
            if index % 8 == 0 or completed == len(passed):
                print(f"BGE 已完成 {completed:,}/{len(passed):,} 条不同正文", flush=True)

    if not batches:
        return scores
    if workers == 1:
        collect(map(predict, batches))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(predict, batches))
    return scores


def window_rows(step3, month):
    return read_table(step3 / month["窗口内文件"])


def collect_bodies(step3, months, teacher):
    bodies = set()
    unmatched = set(teacher)
    for month in months:
        rows = window_rows(step3, month)
        if len(rows) != int(month["窗口内保留"]):
            raise ValueError(f"时间窗候选数不一致：{month['输入文件']}")
        for row in rows:
            key = record_key(row)
            annotation = teacher.get(key)
            if annotation is None:
                bodies.add(row[TEXT])
            else:
                unmatched.remove(key)
                if any(row[field] != annotation[field] for field in (TEXT, PUBLISHED)):
                    raise ValueError(f"教师标注的正文或发布时间与候选不一致：{key}")
    if unmatched:
        raise ValueError(f"有 {len(unmatched)} 条教师标注不在步骤 3 时间窗候选中")
    return bodies


def validated_candidate(row, original, filename):
    day, setting = row[CANDIDATE[0]], datetime.fromisoformat(row[CANDIDATE[1]])
    published = beijing_timestamp(original[PUBLISHED])
    if setting.date().isoformat() != day or not setting - BEFORE_SUNSET <= published <= setting + AFTER_SUNSET:
        raise ValueError(f"候选日落与发帖时间不一致：{filename} 第 {row[KEY[1]]} 条")
    if any(row[field] != value for field, value in original.items()):
        raise ValueError(f"候选微博与步骤 1 原记录不一致：{filename} 第 {row[KEY[1]]} 条")
    return day


def export(prepared, step2, step3, output, workers):
    prepared, step2, step3, output = (path.resolve() for path in (prepared, step2, step3, output))
    if output.exists():
        raise FileExistsError(output)
    teacher_path = step3 / "teacher_labels.csv"
    label_digest = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    teacher, _ = read_teacher_labels(teacher_path)
    metrics = json.loads((step3 / "evaluation/metrics.json").read_text(encoding="utf-8"))
    bundle_path = step3 / "evaluation/models.joblib"
    bundle_digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    bundle = joblib.load(bundle_path)
    threshold = bundle["threshold"]
    if (label_digest != metrics["label_sha256"] or len(teacher) != metrics["rows"]
            or bundle["hybrid_rule"] != "both_yes" or threshold != metrics["threshold"]
            or bundle["encoder"] != "BAAI/bge-small-zh-v1.5"):
        raise ValueError("教师标注与评估或模型配置不一致，请先使用同一版标注训练模型")

    months = [row for row in read_table(step3 / "monthly_counts.csv") if row[KEY[0]] != "合计"]
    dates = {row[KEY[0]]: row for row in read_table(step2 / "monthly_counts.csv") if row[KEY[0]] != "合计"}
    if set(dates) != {month[KEY[0]] for month in months}:
        raise ValueError("步骤 2 和步骤 3 的月份清单不一致")
    scores = infer_scores(collect_bodies(step3, months, teacher), bundle, workers)

    output.parent.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    with TemporaryDirectory(prefix=".step3-inference-", dir=output.parent) as temporary:
        stage = Path(temporary) / "export"
        stage.mkdir()
        with ExitStack() as stack:
            evidence = reader(stack.enter_context(open_csv(step2 / "date_evidence.csv", "r")))
            predictions = csv.writer(stack.enter_context(open_csv(stage / "predictions.csv", "w")))
            counts = csv.writer(stack.enter_context(open_csv(stage / "monthly_counts.csv", "w")))
            predictions.writerow([*KEY, *CANDIDATE, PUBLISHED, TEXT, DECISION, SOURCE, CHARACTER, SENTENCE])
            counts.writerow([KEY[0], "输出文件", *COUNTS])
            for month in months:
                filename = month[KEY[0]]
                relative = Path(filename)
                path = Path("records") / relative.with_stem(relative.stem.removesuffix("_prepared") + "_time_lat_lon")
                (stage / path).parent.mkdir(parents=True, exist_ok=True)
                rows = window_rows(step3, month)
                candidates = {row[KEY[1]]: row for row in rows if row[KEY[0]] == filename}
                if len(candidates) != len(rows):
                    raise ValueError(f"候选来源重复或与月份不一致：{filename}")
                tally = Counter()
                with open_csv(prepared / relative, "r") as source, open_csv(stage / path, "w") as dest:
                    original = reader(source)
                    selected = csv.DictWriter(dest, [DATE_FIELD, *original.fieldnames])
                    selected.writeheader()
                    for sequence, row in enumerate(original, 1):
                        key = filename, str(sequence)
                        audit = next(evidence, None)
                        if audit is None or record_key(audit) != key:
                            raise ValueError(f"步骤 2 日期明细与步骤 1 不一致：{key}")
                        tally["步骤1保留"] += 1
                        day = audit[DATE_FIELD]
                        candidate = candidates.pop(key[1], None)
                        if day:
                            tally["步骤2已定日"] += 1
                        elif audit["结果"] != REASON:
                            tally["步骤2其他未定日"] += 1
                        else:
                            tally["步骤3输入"] += 1
                            if candidate is None:
                                tally["窗口外删除"] += 1
                        if candidate is not None:
                            if day or audit["结果"] != REASON:
                                raise ValueError(f"时间窗候选不属于无有效日期关键词：{key}")
                            tally["窗口内候选"] += 1
                            candidate_day = validated_candidate(candidate, row, filename)
                            annotation = teacher.get(key)
                            if annotation is not None:
                                decision, source_name = annotation[LABEL], TEACHER
                                char, sentence = None, None
                            else:
                                char, sentence = scores[row[TEXT]]
                                decision = "是" if char >= threshold and sentence is not None and sentence >= threshold else "否"
                                source_name = MODEL
                            tally[("教师" if annotation is not None else "模型") + decision] += 1
                            predictions.writerow([*key, candidate_day, candidate[CANDIDATE[1]], row[PUBLISHED],
                                                  row[TEXT], decision, source_name, char, sentence])
                            if decision == "是":
                                day = candidate_day
                                tally["步骤3保留"] += 1
                            else:
                                tally["步骤3删除"] += 1
                        if day:
                            if date.fromisoformat(day).isoformat() != day:
                                raise ValueError(f"落日日期格式异常：{key}")
                            selected.writerow({DATE_FIELD: day, **row})
                            tally["最终输出"] += 1
                if (candidates or tally["窗口内候选"] != len(rows)
                        or tally["步骤3输入"] != int(month[REASON])
                        or tally["窗口外删除"] != int(month["窗口外删除"])
                        or tally["步骤1保留"] != int(dates[filename]["输入行数"])
                        or tally["步骤2已定日"] != int(dates[filename]["正文日期"]) + int(dates[filename]["日落窗口"])):
                    raise ValueError(f"月份统计与步骤 2 或步骤 3 不一致：{filename}")
                counts.writerow([filename, path.as_posix(), *(tally[field] for field in COUNTS)])
                totals.update(tally)
            if next(evidence, None) is not None:
                raise ValueError("步骤 2 日期明细还有未匹配的记录")
            counts.writerow(["合计", "", *(totals[field] for field in COUNTS)])

        if hashlib.sha256(teacher_path.read_bytes()).hexdigest() != label_digest:
            raise ValueError("推断期间教师标注有变动")
        if hashlib.sha256(bundle_path.read_bytes()).hexdigest() != bundle_digest:
            raise ValueError("推断期间模型文件有变动")
        (stage / "summary.json").write_text(json.dumps({
            "threshold": threshold, "hybrid_rule": "both_yes", "teacher_precedence": True,
            "label_sha256": label_digest, "model_sha256": bundle_digest, "months": len(months),
            "counts": {name: totals[name] for name in COUNTS},
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(dict(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("step2", type=Path)
    parser.add_argument("step3", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="BGE 并行进程数")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 至少为 1")
    export(args.prepared, args.step2, args.step3, args.output, args.workers)
