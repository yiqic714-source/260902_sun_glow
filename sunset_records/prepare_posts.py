"""Prepare monthly Weibo posts for sunset-date identification."""
import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parent.parent
BEIJING = ZoneInfo("Asia/Shanghai")
FOOTER_ADORNMENT = re.compile(r"\s*(?:\(商圈\))?\s*(?:收起\s*d)?\s*$")
COORDINATES = ("经度", "纬度")
REASONS = ("重复删除", "国外地点删除", "地点无法确定删除", "观测地与发布地不符删除", "地址尾巴含晚霞删除")


def load_place_tools(project):
    sys.path[:0] = [str(project / part) for part in ("sunset_records/preprocess", "post_to_record")]
    bundled = project / "post_to_record/.deps"
    if bundled.is_dir():
        sys.path.append(str(bundled))
    from observation_places import build_place_checker, strip_posting_address
    from places import PlaceIndex
    from preprocess_weibo import make_classifier
    return PlaceIndex, make_classifier, build_place_checker, strip_posting_address


def split_footer(body, location, strip_address, locator, known_locations):
    prefix = strip_address(body, location)
    if prefix == body:
        return body, ""
    tail = body[len(prefix):].strip()
    address = unicodedata.normalize("NFKC", tail.removeprefix("2").lstrip())
    address = FOOTER_ADORNMENT.sub("", address).strip()
    published = unicodedata.normalize("NFKC", location).strip()
    if address == published:
        return prefix, tail
    actual_parts = locator.parts(address)
    known_parts = locator.parts(published)
    if len(actual_parts) < 2 or len(known_parts) < 2:
        return body, ""
    if tuple(actual_parts) in known_locations or actual_parts[1:] == known_parts[1:]:
        return prefix, tail
    point, precision = locator.resolve(address)
    if point and precision == "地名精确匹配":
        return prefix, tail
    return body, ""


def open_csv(path, mode):
    return path.open(mode, encoding="utf-8-sig", newline="")


def source_rows(path):
    with open_csv(path, "r") as stream:
        reader = csv.DictReader(stream, strict=True)
        required = {"发布时间", "用户昵称", "微博正文", "发布位置"}
        if not required.issubset(reader.fieldnames or ()) or set(COORDINATES).intersection(reader.fieldnames):
            raise ValueError(f"{path} 缺少必需列或已含经纬度列")
        for number, row in enumerate(reader, 1):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path} 第 {number} 条记录字段数量异常")
            yield number, row


def export(source, output, gazetteers, project=PROJECT):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents or output.exists():
        raise ValueError("请使用输入目录之外且尚不存在的输出目录")
    files = sorted(source.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"没有找到原始 CSV：{source}")
    for code in ("CN", "HK", "MO", "TW"):
        if not (gazetteers / f"{code}.zip").is_file():
            raise FileNotFoundError(f"缺少 GeoNames 数据：{gazetteers / (code + '.zip')}")

    place_index, make_classifier, build_place_checker, strip_address = load_place_tools(project)
    classify = make_classifier()
    check_place = build_place_checker()
    locations = {row["发布位置"] for path in files for _, row in source_rows(path)}
    locator = place_index(gazetteers, locations)
    known_locations = {tuple(locator.parts(location)) for location in locations}
    print(f"已索引 {len(locations):,} 个发布位置，开始处理 {len(files)} 份 CSV", flush=True)

    totals = Counter()
    seen = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage1-", dir=output.parent) as temporary:
        staged = Path(temporary) / "export"
        staged.mkdir()
        with ExitStack() as stack:
            def report(filename, fields):
                writer = csv.writer(stack.enter_context(open_csv(staged / filename, "w")))
                writer.writerow(fields)
                return writer

            header = ("输入行数", *REASONS, "最终输出行数")
            counts = report("monthly_counts.csv", ("源文件", "输出文件", *header))
            removed = report("removed_rows.csv", ("源文件", "原记录序号", "删除原因", "发布时间", "发布位置", "依据"))
            coordinates = report("place_coordinates.csv", ("发布位置", "GeoNames ID", "匹配地名", *COORDINATES, "坐标精度", "保留行数"))
            mapped = Counter()

            for path in files:
                relative = path.relative_to(source)
                target = relative.with_stem(relative.stem + "_prepared")
                destination = staged / target
                destination.parent.mkdir(parents=True, exist_ok=True)
                count = Counter()
                with open_csv(path, "r") as src, open_csv(destination, "w") as dst:
                    original_columns = csv.DictReader(src, strict=True).fieldnames
                    writer = csv.DictWriter(dst, fieldnames=[*COORDINATES, *original_columns])
                    writer.writeheader()
                    for number, row in source_rows(path):
                        count["输入行数"] += 1
                        published = row["发布时间"]
                        location = row["发布位置"]
                        body = row["微博正文"]
                        try:
                            timestamp = datetime.fromisoformat(published)
                            local = timestamp.astimezone(BEIJING) if timestamp.tzinfo else timestamp.replace(tzinfo=BEIJING)
                        except ValueError as error:
                            raise ValueError(f"{relative} 第 {number} 条发布时间无法解析：{published}") from error

                        key = local.date(), row["用户昵称"], body
                        if key in seen:
                            saved_file, saved_number = seen[key]
                            reason, detail = "重复删除", f"首条为 {saved_file} 第 {saved_number} 条"
                        else:
                            seen[key] = relative.as_posix(), number
                            status, country, hint = classify(location)
                            if status == "国外":
                                reason, detail = "国外地点删除", f"{country}｜{hint}"
                            else:
                                point, precision = locator.resolve(location)
                                if point is None or (status == "待复核" and country):
                                    reason, detail = "地点无法确定删除", hint if status == "待复核" else "地名表无可靠坐标"
                                else:
                                    cleaned, tail = split_footer(body, location, strip_address, locator, known_locations)
                                    conflict = check_place(cleaned, location)
                                    if conflict:
                                        reason, detail = "观测地与发布地不符删除", "｜".join(conflict)
                                    elif "晚霞" in tail:
                                        reason, detail = "地址尾巴含晚霞删除", tail.strip()
                                    else:
                                        writer.writerow({**row, "微博正文": cleaned, "经度": point.lon, "纬度": point.lat})
                                        mapped[location, point, precision] += 1
                                        count["最终输出行数"] += 1
                                        continue
                        removed.writerow([relative.as_posix(), number, reason, published, location, detail])
                        count[reason] += 1
                assert count["输入行数"] == sum(count[k] for k in (*REASONS, "最终输出行数"))
                counts.writerow([relative.as_posix(), target.as_posix(), *[count[k] for k in header]])
                totals.update(count)
            counts.writerow(["合计", "", *[totals[k] for k in header]])
            for (location, point, precision), number in mapped.most_common():
                coordinates.writerow([location, point.id, point.name, point.lon, point.lat, precision, number])
        staged.rename(output)
    print({"月度 CSV": len(files), **{k: totals[k] for k in header}}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="原始月度 CSV 目录")
    parser.add_argument("output", type=Path, help="尚不存在的输出目录")
    parser.add_argument("--gazetteers", type=Path, default=PROJECT / "post_to_record/data")
    args = parser.parse_args()
    export(args.source, args.output, args.gazetteers)
