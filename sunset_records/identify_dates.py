"""Split step-1 Weibo CSVs by whether rules can resolve a sunset date."""
import argparse
import csv
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from date_rules import BEIJING, decide

DATE_FIELD = "晚霞出现日期"
TOTAL_FIELDS = ("输入行数", "正文日期", "日落窗口", "待步骤3")


def open_csv(path, mode):
    return path.open(mode, encoding="utf-8-sig", newline="")


def beijing_timestamp(text):
    value = datetime.fromisoformat(text)
    return value.astimezone(BEIJING) if value.tzinfo else value.replace(tzinfo=BEIJING)


def export(source, output, months):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents or output.exists():
        raise ValueError("请使用输入目录之外且尚不存在的输出目录")
    paths = sorted(source.rglob("*_prepared.csv"))
    if months:
        paths = [p for p in paths if any(p.name.startswith(f"weibo_results_{month}_") for month in months)]
    if not paths:
        raise FileNotFoundError(f"没有找到第一步处理的 CSV：{source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    pending_reasons = Counter()
    with TemporaryDirectory(prefix=".step2-", dir=output.parent) as temporary:
        export_dir = Path(temporary) / "export"
        export_dir.mkdir()

        def report(stack, filename, fields):
            writer = csv.writer(stack.enter_context(open_csv(export_dir / filename, "w")))
            writer.writerow(fields)
            return writer

        with ExitStack() as stack:
            stats = report(stack, "monthly_counts.csv", ("输入文件", "已定日期文件", "待步骤3文件", *TOTAL_FIELDS))
            audit = report(stack, "date_evidence.csv",
                           ("输入文件", "步骤1记录序号", "结果", DATE_FIELD, "关键词", "当地日落（北京时间）"))
            for path in paths:
                relative = path.relative_to(source)
                dated = Path("dated") / relative.with_stem(relative.stem.removesuffix("_prepared") + "_dated")
                remaining = Path("undetermined") / relative.with_stem(relative.stem.removesuffix("_prepared") + "_undetermined")
                for name in (dated, remaining):
                    (export_dir / name).parent.mkdir(parents=True, exist_ok=True)
                counts = Counter()
                with open_csv(path, "r") as original, open_csv(export_dir / dated, "w") as known, open_csv(export_dir / remaining, "w") as pending:
                    reader = csv.DictReader(original, strict=True)
                    required = {"经度", "纬度", "微博正文", "发布时间"}
                    if not required.issubset(reader.fieldnames or ()) or DATE_FIELD in reader.fieldnames:
                        raise ValueError(f"{relative} 不符合第一步 CSV 格式")
                    known_writer = csv.DictWriter(known, [DATE_FIELD, *reader.fieldnames])
                    pending_writer = csv.DictWriter(pending, reader.fieldnames)
                    known_writer.writeheader()
                    pending_writer.writeheader()
                    for number, row in enumerate(reader, 1):
                        if None in row or any(value is None for value in row.values()):
                            raise ValueError(f"{relative} 第 {number} 条字段数异常")
                        try:
                            published = beijing_timestamp(row["发布时间"])
                            latitude, longitude = float(row["纬度"]), float(row["经度"])
                        except ValueError as error:
                            raise ValueError(f"{relative} 第 {number} 条经纬度或发布时间异常") from error
                        result = decide(row["微博正文"], published, latitude, longitude)
                        counts["输入行数"] += 1
                        day = result.day.isoformat() if result.day else ""
                        if day:
                            counts[result.status] += 1
                            known_writer.writerow({DATE_FIELD: day, **row})
                        else:
                            counts["待步骤3"] += 1
                            pending_reasons[result.status] += 1
                            pending_writer.writerow(row)
                        audit.writerow([relative.as_posix(), number, result.status, day, result.evidence,
                                        result.setting.isoformat(timespec="seconds") if result.setting else ""])
                assert counts["输入行数"] == sum(counts[field] for field in TOTAL_FIELDS[1:])
                stats.writerow([relative.as_posix(), dated.as_posix(), remaining.as_posix(), *[counts[field] for field in TOTAL_FIELDS]])
                totals.update(counts)
            stats.writerow(["合计", "", "", *[totals[field] for field in TOTAL_FIELDS]])
            reasons = report(stack, "undetermined_counts.csv", ("原因", "行数"))
            reasons.writerows(pending_reasons.most_common())
        export_dir.rename(output)
    print({"月度 CSV": len(paths), **{field: totals[field] for field in TOTAL_FIELDS}}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="第一步月度 CSV 目录")
    parser.add_argument("output", type=Path, help="尚不存在的输出目录")
    parser.add_argument("--months", nargs="+", help="用 YYYYMM 指定试跑月份")
    args = parser.parse_args()
    export(args.source, args.output, args.months)
