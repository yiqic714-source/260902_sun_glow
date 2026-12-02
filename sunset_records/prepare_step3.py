"""Filter undated posts by the sunset window and draw an annotation sample."""
import argparse
import csv
import random
import unicodedata
from collections import Counter
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from date_rules import local_sunset
from identify_dates import beijing_timestamp, open_csv

REASON = "无有效日期关键词"
KEY = ("输入文件", "步骤1记录序号")
CANDIDATE = ("候选落日日期", "当地日落（北京时间）")
BEFORE_SUNSET = timedelta(hours=1)
AFTER_SUNSET = timedelta(hours=2)
TRAINING_FIELDS = ("样本编号", *KEY, "发布时间", "微博正文", "是否描述今天")


def text_key(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def step3_window(published, latitude, longitude):
    """Match the current or preceding local sunset in Beijing time."""
    day = published.date()
    setting = local_sunset(latitude, longitude, day)
    if setting - BEFORE_SUNSET <= published <= setting + AFTER_SUNSET:
        return day, setting
    if published < setting - BEFORE_SUNSET:
        previous_day = day - timedelta(days=1)
        previous = local_sunset(latitude, longitude, previous_day)
        if previous - BEFORE_SUNSET <= published <= previous + AFTER_SUNSET:
            return previous_day, previous
        if published - previous < setting - published:
            return None, previous
    return None, setting


def read_teacher_labels(path):
    with open_csv(path, "r") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not set(TRAINING_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("教师标注缺少必需列")
        rows = list(reader)
        fields = reader.fieldnames
    keys = {tuple(row[field] for field in KEY): row for row in rows}
    if (not rows or len(keys) != len(rows) or len({row["样本编号"] for row in rows}) != len(rows)
            or any(row["是否描述今天"] not in {"是", "否"} for row in rows)):
        raise ValueError("教师标注须有唯一的来源和样本编号，且每行已填是或否")
    return keys, fields


def export(prepared, step2, output, sample_size, seed, teacher_path=None):
    prepared, step2, output = (p.resolve() for p in (prepared, step2, output))
    if output.exists() or any(root in output.parents for root in (prepared, step2)):
        raise ValueError("输出应为输入目录之外尚不存在的目录")
    teacher, teacher_fields = read_teacher_labels(teacher_path) if teacher_path else ({}, [])
    teacher_outcomes = {}
    rng = random.Random(seed)
    sample, seen = [], set()
    eligible = 0
    totals = Counter()
    files_seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".step3-", dir=output.parent) as directory, ExitStack() as stack:
        stage = Path(directory) / "export"
        stage.mkdir()

        def writer(path, fields):
            result = csv.writer(stack.enter_context(open_csv(stage / path, "w")))
            result.writerow(fields)
            return result

        audit = csv.DictReader(stack.enter_context(open_csv(step2 / "date_evidence.csv", "r")), strict=True)
        counts = writer("monthly_counts.csv", ("输入文件", "窗口内文件", "无有效日期关键词", "窗口外删除", "窗口内保留"))
        removed = writer("window_removed.csv", (*KEY, "发布时间", *CANDIDATE))
        linked = next(audit, None)
        while linked is not None:
            filename = linked["输入文件"]
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts or filename in files_seen:
                raise ValueError(f"步骤 2 判定明细文件名异常：{filename}")
            files_seen.add(filename)
            path = Path("candidates") / relative.with_stem(relative.stem.removesuffix("_prepared") + "_window")
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            month = Counter()
            with open_csv(prepared / relative, "r") as source, open_csv(stage / path, "w") as destination:
                original = csv.DictReader(source, strict=True)
                results = csv.DictWriter(destination, fieldnames=[*KEY, *CANDIDATE, *original.fieldnames])
                results.writeheader()
                for seq, row in enumerate(original, 1):
                    if linked is None or (linked["输入文件"], linked["步骤1记录序号"]) != (filename, str(seq)):
                        raise ValueError(f"步骤 1 数据与步骤 2 判定明细不一致：{filename} 第 {seq} 条")
                    reason = linked["结果"]
                    linked = next(audit, None)
                    key = filename, str(seq)
                    annotation = teacher.get(key)
                    if annotation and any(annotation[k] != row[k] for k in ("发布时间", "微博正文")):
                        raise ValueError(f"教师标注与来源正文或发布时间不一致：{filename} 第 {seq} 条")
                    if reason != REASON:
                        if annotation:
                            teacher_outcomes[key] = ("步骤2分类已变更", "", "")
                        continue
                    month["source"] += 1
                    posted = beijing_timestamp(row["发布时间"])
                    day, setting = step3_window(posted, float(row["纬度"]), float(row["经度"]))
                    formatted = setting.isoformat()
                    if annotation:
                        teacher_outcomes[key] = ("" if day else "窗口外", setting.date().isoformat(), formatted)
                    if day is None:
                        month["removed"] += 1
                        removed.writerow([filename, seq, row["发布时间"], setting.date().isoformat(), formatted])
                        continue
                    month["kept"] += 1
                    results.writerow({**row, "输入文件": filename, "步骤1记录序号": seq,
                                      CANDIDATE[0]: day.isoformat(), CANDIDATE[1]: formatted})
                    if teacher_path:
                        continue
                    key = text_key(row["微博正文"])
                    if key in seen:
                        continue
                    seen.add(key)
                    eligible += 1
                    index = len(sample) if len(sample) < sample_size else rng.randrange(eligible)
                    if index < sample_size:
                        item = (filename, seq, row["发布时间"], row["微博正文"])
                        if len(sample) < sample_size:
                            sample.append(item)
                        else:
                            sample[index] = item
            counts.writerow([filename, path.as_posix(), month["source"], month["removed"], month["kept"]])
            totals.update(month)
        counts.writerow(["合计", "", totals["source"], totals["removed"], totals["kept"]])
        labels = writer("annotation_sample.csv", TRAINING_FIELDS)
        if teacher_path:
            if teacher.keys() != teacher_outcomes.keys():
                raise ValueError("存在无法与步骤1和步骤2明细对齐的教师标注")
            retained = writer("teacher_labels.csv", teacher_fields)
            excluded = writer("teacher_labels_excluded.csv", (*teacher_fields, "排除原因", *CANDIDATE))
            for key, row in teacher.items():
                reason, day, setting = teacher_outcomes[key]
                if reason:
                    excluded.writerow([*(row[field] for field in teacher_fields), reason, day, setting])
                else:
                    retained.writerow([row[field] for field in teacher_fields])
                    labels.writerow([*(row[field] for field in TRAINING_FIELDS[:-1]), ""])
                    sample.append(row)
        else:
            if len(sample) != sample_size:
                raise ValueError(f"可标注的独立正文不足 {sample_size} 条")
            rng.shuffle(sample)
            for i, item in enumerate(sample, start=1):
                labels.writerow([i, *item, ""])
        stack.close()
        stage.rename(output)
    selection = {"标注输入": len(teacher), "标注保留": len(sample)} if teacher_path else {
        "独立正文": eligible, "抽样": len(sample), "随机种子": seed}
    print({"月度文件": len(files_seen), "窗口筛选": dict(totals), **selection})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("step2", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", type=Path, help="只保留已有标签中仍在新窗口内的样本")
    parser.add_argument("--size", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size 需为正整数")
    export(args.prepared, args.step2, args.output, args.size, args.seed, args.labels)
